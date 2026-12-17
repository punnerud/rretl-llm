"""E2: ontologi av ordbruk. Hvert ord/begrep får mange kontekstvektorer fra ekte bruk, komprimert til betydninger
(vekt, fagområde, eksempler). Ved oppslag velges betydning fra ordene rundt (hår + hund -> hundehår), og en liten
projeksjon setter betydningen inn i modellens inndata som ett token. Modellen selv er fryst.

  modal run ontology.py

Oppdeling (camel-ai/physics, sortert, stokket med Random(5) som i lexicon.py):
  [0:500]      måling (holdt ute, samme 500 som A–E1)
  [500:5500]   korpus for ontologien (spørsmål + løsning)
  [5500:7500]  trening av projeksjonen
"""
import json
import os
import random
import time

import modal

from sft import SYSTEM_SUFFIX, chatml, eval_image, load_math_tasks, vol

app = modal.App("ontology")
img = (eval_image.pip_install("nltk")
       .run_commands("python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4")
       .add_local_python_source("sft", "lexicon"))
LAYER = 14
PRE = "<|im_start|>user\n"
WATCH = ["critical", "field", "charge", "current", "potential", "wave", "spin", "state", "energy", "mass", "power",
         "light", "order", "frequency", "resistance", "phase", "cell", "plate", "string", "bond"]


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=98304, timeout=7200)
def run(evalset, corpus, trainset, common, model_path="/cache/ckpt/sft9_plan", max_use=500, n_mmlu=200,
        max_ans=384, epochs=2, lr=3e-4, win=8, tag="E2"):
    import collections
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lexicon import Lexicon
    t0 = time.time()
    lex = Lexicon(common)
    stop = {w.lower() for w in common[:100]}
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    E = model.get_input_embeddings()
    _st = {}

    def static(s):
        """Eall-vektoren: snitt av tokenvektorene, med vanlig norm."""
        if s not in _st:
            x = E(torch.tensor(tok(s, add_special_tokens=False).input_ids, device="cuda")).float()
            m = x.mean(0); _st[s] = m / m.norm() * x.norm(dim=-1).mean()
        return _st[s]

    def ctx_vec(segs, i):
        ks = [segs[j][3] for j in range(max(0, i - win), min(len(segs), i + win + 1)) if j != i and segs[j][3] not in stop]
        if not ks:
            return None
        return F.normalize(torch.stack([F.normalize(static(" " + k), dim=0) for k in ks]).mean(0), dim=0)

    def hidden_at(texts_segs):
        """Kontekstvektor (lag LAYER) ved siste token i hvert begrep. texts_segs: [(tekst, segs)]"""
        out = []
        for b in range(0, len(texts_segs), 8):
            batch = texts_segs[b:b + 8]
            enc = tok([PRE + t for t, _ in batch], return_tensors="pt", padding=True, truncation=True, max_length=1024,
                      return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")
            with torch.no_grad():
                H = model(**{k: v.cuda() for k, v in enc.items()}, output_hidden_states=True).hidden_states[LAYER]
            for i, (t, segs) in enumerate(batch):
                idx = enc["attention_mask"][i].bool().nonzero().flatten().tolist()   # tåler venstre- og høyrepadding
                starts = [int(offs[i][q, 0]) for q in idx]; ends = [int(offs[i][q, 1]) for q in idx]
                n = len(idx)
                row = {}
                j = 0
                for si, (s, e, kind, key) in enumerate(segs):
                    c = len(PRE) + e - 1
                    while j < n and not (starts[j] <= c < max(ends[j], starts[j] + 1)):
                        j += 1
                    if j >= n:
                        break
                    row[si] = H[i, idx[j]]
                out.append(row)
        return out

    CK = f"/cache/ontology/{tag}"
    os.makedirs(CK, exist_ok=True)
    vol.reload()
    if os.path.exists(f"{CK}/stage2.pt"):
        S2 = torch.load(f"{CK}/stage2.pt")
        med, iqr = S2["med"].cuda(), S2["iqr"].cuda()
        onto = {k: [{"c": s["c"].float().cuda(), "key": s["key"].float().cuda(), "w": s["w"], "topics": s["topics"],
                     "ex": s["ex"]} for s in v] for k, v in S2["onto"].items()}
        n_use, n_keys, t_collect = S2["n_use"], S2["n_keys"], 0
        print("trinn 1-2 lastet fra lagring", flush=True)
    else:
        onto = None
    # ---------------------------------------------------------------- 1. samle bruk
    if onto is None:
        use = collections.defaultdict(list)          # key -> [(hidden fp16, ctx fp16, topic, snippet)]
        docs = []
        for it in corpus:
            t = it["q"] + "\n\n" + it["a"][:2500]
            docs.append((t, lex.segment(t), it["topic"]))
        for b in range(0, len(docs), 64):
            chunk = docs[b:b + 64]
            hs = hidden_at([(t, s) for t, s, _ in chunk])
            for (t, segs, topic), row in zip(chunk, hs):
                for si, h in row.items():
                    key = segs[si][3]
                    if key in stop or len(use[key]) >= max_use:
                        continue
                    c = ctx_vec(segs, si)
                    if c is None:
                        continue
                    s, e = segs[si][0], segs[si][1]
                    use[key].append((h.half(), c.half(), topic, t[max(0, s - 50):e + 30].replace("\n", " ")))
        t_collect = time.time() - t0
        n_use = sum(len(v) for v in use.values())

        # robust normalisering av kontekstvektorene (fjerner dominansen fra de massive dimensjonene)
        samp = torch.stack([u[0] for v in list(use.values())[:4000] for u in v[:5]]).float().sort(0).values
        q = lambda f: samp[int(f * (len(samp) - 1))]
        med = q(0.5); iqr = (q(0.75) - q(0.25)) / 1.35 + 1e-3
        norm = lambda h: F.normalize(((h.float() - med) / iqr).clamp(-5, 5), dim=-1)

        # ---------------------------------------------------------------- 2. komprimer til betydninger
        onto = {}
        for key, us in use.items():
            if len(us) < 10:
                continue
            X = norm(torch.stack([u[0] for u in us]))
            Cx = torch.stack([u[1] for u in us]).float()
            k = min(8, max(1, len(us) // 40))
            g = torch.Generator(device="cpu").manual_seed(0)
            C = X[torch.randperm(len(X), generator=g)[:k].cuda()].clone()
            for _ in range(15):
                a = (X @ C.T).argmax(1)
                for j in range(k):
                    m = a == j
                    if m.any():
                        C[j] = F.normalize(X[m].mean(0), dim=0)
            a = (X @ C.T).argmax(1)
            senses = []
            for j in range(k):
                m = (a == j).nonzero().flatten().tolist()
                if len(m) < 3:
                    continue
                tc = collections.Counter(us[i][2] for i in m)
                senses.append({"c": C[j], "key": F.normalize(Cx[m].mean(0), dim=0), "w": len(m),
                               "topics": tc.most_common(3), "ex": [us[i][3] for i in m[:3]]})
            if senses:
                onto[key] = senses
        n_keys = len(use)
        torch.save({"med": med.cpu(), "iqr": iqr.cpu(), "n_use": n_use, "n_keys": n_keys,
                    "onto": {k: [{"c": x["c"].half().cpu(), "key": x["key"].half().cpu(), "w": x["w"], "topics": x["topics"],
                                  "ex": x["ex"]} for x in v] for k, v in onto.items()}}, f"{CK}/stage2.pt")
        vol.commit(); print(f"trinn 2 lagret: {len(onto)} ord, {time.time() - t0:.0f}s", flush=True)
    n_senses = sum(len(v) for v in onto.values())

    def choose(key, segs, si, oracle_h=None, doc_topics=None, lam=0.1):
        """Velg betydning. Nabo-ordenes vektorer (ctx) + vekt; med doc_topics også fagområdene hele teksten peker
        mot (felles valg: alle ordene påvirker hverandre via ontologien)."""
        ss = onto.get(key)
        if not ss:
            return None
        if oracle_h is not None:
            z = norm(oracle_h[None])[0]
            return max(ss, key=lambda s: float(z @ s["c"]))["c"]
        c = ctx_vec(segs, si)
        if (c is None and not doc_topics) or len(ss) == 1:
            return max(ss, key=lambda s: s["w"])["c"]
        tot = sum(s["w"] for s in ss)

        def score(s):
            sc = (float(c @ s["key"]) if c is not None else 0.0) + 0.02 * np.log(s["w"] / tot)
            if doc_topics:
                sc += lam * sum(n / s["w"] * doc_topics.get(t, 0.0) for t, n in s["topics"])
            return sc
        return max(ss, key=score)["c"]

    def doc_topics_of(segs):
        """Runde 1: velg betydning for hvert ord fra konteksten, og summer fagområdene til de valgte betydningene."""
        acc = collections.Counter()
        for si, (s, e, kind, key) in enumerate(segs):
            ss = onto.get(key)
            if not ss or key in stop:
                continue
            c = choose(key, segs, si)
            best = next(x for x in ss if x["c"] is c)
            for t, n in best["topics"]:
                acc[t] += n / best["w"]
        z = sum(acc.values()) or 1.0
        return {t: v / z for t, v in acc.items()}

    def mean_sense(key):
        ss = onto.get(key)
        if not ss:
            return None
        return F.normalize(sum(s["w"] * s["c"] for s in ss), dim=0)

    # ---------------------------------------------------------------- 3. projeksjon (fryst modell)
    P = torch.nn.Linear(2048, 2048).cuda()
    torch.nn.init.zeros_(P.weight); torch.nn.init.zeros_(P.bias)
    opt = torch.optim.AdamW(P.parameters(), lr=lr, weight_decay=0.0)

    def emb(s):
        return E(torch.tensor(tok(s, add_special_tokens=False).input_ids, device="cuda"))

    def build(body, mode, oracle=None):
        """mode: A | Eall | ctx | mean | oracle. Returnerer (liste av inndata-vektorer, antall posisjoner)."""
        if mode == "A":
            x = emb(body); return [x], len(x)
        segs = lex.segment(body)
        dt = doc_topics_of(segs) if mode == "joint" else None
        vs, pos, n = [], 0, 0
        for si, (s, e, kind, key) in enumerate(segs):
            pre = body[pos:s]; lead = ""
            if pre.endswith(" "):
                pre, lead = pre[:-1], " "
            if pre:
                x = emb(pre); vs.append(x); n += len(x)
            v = static(lead + body[s:e])
            if mode != "Eall" and key not in stop:
                if mode == "mean":
                    c = mean_sense(key)
                elif mode == "oracle":
                    c = choose(key, segs, si, oracle.get(si) if oracle else None)
                elif mode in ("ctx", "joint"):
                    c = choose(key, segs, si, doc_topics=dt)
                else:
                    c = None
                if c is not None:
                    v = v + P(c.float())
            vs.append(v.to(torch.bfloat16)[None]); n += 1
            pos = e
        if body[pos:]:
            x = emb(body[pos:]); vs.append(x); n += len(x)
        return vs, n

    def seq(body, tail, mode, ans=None, oracle=None):
        vs, n = build(body, mode, oracle)
        X = torch.cat([emb(PRE)] + vs + [emb(tail)] + ([E(ans)] if ans is not None else []))
        return X, n

    suffix = SYSTEM_SUFFIX + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    losses = []
    model.train(False)
    t_tr0 = time.time()
    if os.path.exists(f"{CK}/stage3.pt"):
        S3 = torch.load(f"{CK}/stage3.pt"); P.load_state_dict(S3["P"]); losses = S3["losses"]
        print("projeksjon lastet fra lagring", flush=True)
    for ep in (range(epochs) if not losses else []):
        order = list(range(len(trainset))); random.Random(ep).shuffle(order)
        for step, i in enumerate(order):
            it = trainset[i]
            A = torch.tensor(tok(it["a"], add_special_tokens=False).input_ids[:256], device="cuda")
            X, _ = seq(it["q"], suffix, "ctx", A)
            lg = model(inputs_embeds=X[None]).logits[0, -len(A) - 1:-1].float()
            loss = F.cross_entropy(lg, A) / 8
            loss.backward()
            if (step + 1) % 8 == 0:
                opt.step(); opt.zero_grad()
            losses.append(float(loss) * 8)
    if not os.path.exists(f"{CK}/stage3.pt"):
        torch.save({"P": P.state_dict(), "losses": losses}, f"{CK}/stage3.pt"); vol.commit()
        print(f"trinn 3 lagret, {time.time() - t0:.0f}s", flush=True)
    t_train = time.time() - t_tr0

    # ---------------------------------------------------------------- 4. måling
    mm = [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"][:n_mmlu]
    letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]
    modes = ["A", "Eall", "mean", "ctx", "joint", "oracle"]
    res = {}
    with torch.no_grad():
        for kind, items in (("camel", evalset), ("mmlu", mm)):
            if os.path.exists(f"{CK}/stage4_{kind}.json"):
                res[kind] = json.load(open(f"{CK}/stage4_{kind}.json")); continue
            for it in items:
                if kind == "camel":
                    body, tail = it["q"], suffix
                    ans = torch.tensor(tok(it["a"], add_special_tokens=False).input_ids[:max_ans], device="cuda")
                else:
                    body, rest = it["q"].split("\n\nAnswer with the letter")
                    tail = "\n\nAnswer with the letter" + rest + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is ("
                    ans = None
                segs = lex.segment(body)
                oracle = hidden_at([(body, segs)])[0]
                for mode in modes:
                    X, n = seq(body, tail, mode, ans, oracle)
                    r = res.setdefault(kind, {}).setdefault(mode, {"nll": [], "len": [], "ok": []})
                    r["len"].append(n)
                    if kind == "camel":
                        lg = model(inputs_embeds=X[None]).logits[0, -len(ans) - 1:-1].float()
                        r["nll"].append(float(F.cross_entropy(lg, ans)))
                    else:
                        ll = torch.log_softmax(model(inputs_embeds=X[None]).logits[0, -1].float()[letters], -1)
                        gi = "ABCDEFGHIJ".index(it["gold"])
                        r["nll"].append(float(-ll[gi])); r["ok"].append(int(ll.argmax()) == gi)
            json.dump(res[kind], open(f"{CK}/stage4_{kind}.json", "w")); vol.commit()
            print(f"måling {kind} lagret, {time.time() - t0:.0f}s", flush=True)
    names = {"A": "A: original", "Eall": "Eall: én vektor per ord", "mean": "Eall + P(snitt av betydninger)",
             "ctx": "Eall + P(betydning valgt fra kontekst)", "joint": "Eall + P(felles valg: kontekst + fagområder fra ontologien)", "oracle": "Eall + P(betydning valgt fra modellens egen lesning)"}
    out = {}
    for kind, d in res.items():
        out[kind] = {}
        for mode, r in d.items():
            o = {"NLL": round(float(np.mean(r["nll"])), 4), "inndata-lengde": round(float(np.mean(r["len"])), 1)}
            if r["ok"]:
                o["riktig"] = f"{100 * np.mean(r['ok']):.1f} %"
            out[kind][names[mode]] = o
    # parvis: hvor ofte er ctx bedre enn Eall på samme oppgave (camel)
    a, b = np.array(res["camel"]["ctx"]["nll"]), np.array(res["camel"]["Eall"]["nll"])
    out["camel"]["ctx bedre enn Eall (andel oppgaver)"] = f"{100 * np.mean(a < b):.1f} %"
    show = {}
    for w in WATCH:
        if w in onto:
            show[w] = [{"vekt": s["w"], "områder": s["topics"], "eksempler": s["ex"][:2]} for s in onto[w]]
    os.makedirs("/cache/ontology", exist_ok=True)
    torch.save({"P": P.state_dict(), "med": med.cpu(), "iqr": iqr.cpu(), "layer": LAYER,
                "onto": {k: [{"c": s["c"].half().cpu(), "key": s["key"].half().cpu(), "w": s["w"], "topics": s["topics"]}
                             for s in v] for k, v in onto.items()}}, f"{CK}/onto_v1.pt")
    vol.commit()
    return {"res": out, "ontologi": show,
            "stats": {"bruk": n_use, "ord/begreper med bruk": n_keys, "i ontologien (>=10 bruk)": len(onto),
                      "betydninger": n_senses, "projeksjon: loss start/slutt": [round(float(np.mean(losses[:200])), 4),
                                                                              round(float(np.mean(losses[-200:])), 4)],
                      "sek innsamling": round(t_collect), "sek trening": round(t_train), "sek totalt": round(time.time() - t0)}}



@app.local_entrypoint()
def main(n_corpus: int = 5000, n_train: int = 2000, epochs: int = 2, n_eval: int = 500, n_mmlu: int = 200, tag: str = "E2"):
    import glob
    from sft import RESULTS_DIR
    D = "/mnt/HC_Volume_106406885/modell2/data"
    common = [w.strip() for w in open(f"{D}/vocab/google10k.txt") if w.strip()][:1000]
    fs = sorted(glob.glob(f"{D}/camel_physics/raw/*.json")); random.Random(5).shuffle(fs)

    def load(ff):
        out = []
        for f in ff:
            d = json.load(open(f)); out.append({"q": d["message_1"], "a": d["message_2"], "topic": d["topic;"]})
        return out
    ev = load(fs[:n_eval]); corp = load(fs[500:500 + n_corpus]); tr = load(fs[5500:5500 + n_train])
    R = run.remote(ev, corp, tr, common, epochs=epochs, n_mmlu=n_mmlu, tag=tag)
    print(json.dumps(R["stats"], indent=1, ensure_ascii=False))
    print(json.dumps(R["res"], indent=1, ensure_ascii=False))
    for w, ss in R["ontologi"].items():
        print(f"\n== {w}")
        for s in ss:
            print(f"  vekt {s['vekt']:4d}  {s['områder']}\n      {s['eksempler'][0][:110]}")
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ontology_{tag}.json", "w"), indent=1, ensure_ascii=False)
