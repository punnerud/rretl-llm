"""E5: typede relasjoner i ontologigrafen (WordNet-kanter koblet til betydningen valgt i kontekst), oppå c2s fra E4.

  c2g  : c2s + sum over relasjonstyper r av R_r(relasjonsvektor_r)  (er-en, typer, har-del, del-av, motsatt, beslektet)
  c2gu : kontroll, samme kanter men utypet (én felles R på snittet av alle relasjoner)
  c2gs : kontroll, typede kanter fra et tilfeldig annet ord (samme mengde parametre og struktur, feil innhold)
Kobling betydning -> synset: synset hvis signatur (definisjonsord + overbegrep) har høyest cosinus mot betydningens kontekstnøkkel.
Samme trening/måling som E4; A/c2/c2s-tall hentes fra E4.

E4-tekst:
E4: blandede domener + kombinasjon med prompt-adapteren (C2). Gjenbruker ontologien fra E2 (/cache/ontology/onto_v1.pt).

Trening på blanding (fysikk, GSM8K-matte, Dolly-instruksjoner, MBPP-kode). Nye moduser:
  c2s  : original + lærte prompt-vektorer + P(betydning, faste nøkler) lagt til første token i hvert ord
  c2r  : som c2s, men betydningsvalget trenbart med RFS
Måling: camel, GSM8K test, Dolly holdt ut, MMLU-Pro fysikk, MMLU-Pro andre fag.

E3-tekst under gjelder modusene c1/c2/rfs/ste:

Varianter (alle med fryst modell, samme trening: 2000 camel-oppgaver, 2 epoker):
  ctx  : E2 sin projeksjon, betydning valgt med faste nøkler (argmax)          (lastes, trenes ikke)
  c1   : KONTROLL. Samme projeksjon og samme ord, men inndata er ordets egen vektor, ikke betydningen
  c2   : KONTROLL. Originaltekst + lærte prompt-vektorer foran (generell stiladapter)
  rfs  : betydningsnøkler trenbare; hardt valg forover, RFS-surrogatgradient bakover
         (marginen mot beste konkurrent -> round; round rotert 45° -> trekantbølge -> 1. Fourier-ledd, A = 0.184)
  ste  : som rfs, men rett-gjennom-gradient (A = 0)

  modal run ontology2.py
"""
import json
import math
import os
import random
import time

import modal

from sft import SYSTEM_SUFFIX, eval_image, vol

app = modal.App("ontology4")
img = (eval_image.pip_install("nltk")
       .run_commands("python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4")
       .add_local_python_source("sft", "lexicon"))
PRE = "<|im_start|>user\n"


def make_round(A):
    """round(x) forover; bakover RFS-gradienten (1 - k)/(1 + k), k = sqrt2*pi*A*cos(pi*(x - round x)). A=0 gir STE."""
    import torch
    C = math.sqrt(2) * math.pi * A

    class R(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            xq = torch.round(x)
            ctx.save_for_backward(x - xq)
            return xq

        @staticmethod
        def backward(ctx, g):
            (th,) = ctx.saved_tensors
            if C == 0:
                return g
            k = C * torch.cos(math.pi * th)
            return g * (1 - k) / (1 + k)
    return R.apply


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=65536, timeout=7200)
def run(camel_eval, camel_train, common, model_path="/cache/ckpt/sft9_plan", train_modes="c2g,c2gu,c2gs", epochs=2,
        lr=3e-4, lr_keys=1e-3, tau=0.05, n_mix=600, n_ev=200, n_mmlu=200, n_other=300, max_ans=384, win=8, tag="E5",
        src="/cache/ontology/onto_v1.pt"):
    import collections
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lexicon import Lexicon
    vol.reload()
    from datasets import load_dataset
    t0 = time.time()
    R = random.Random(7)
    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train")); R.shuffle(gsm_tr)
    gsm_te = list(load_dataset("openai/gsm8k", "main", split="test")); R.shuffle(gsm_te)
    dol = [d for d in load_dataset("databricks/databricks-dolly-15k", split="train") if 80 < len(d["response"]) < 2000]
    R.shuffle(dol)
    mbpp = list(load_dataset("google-research-datasets/mbpp", "full", split="train")); R.shuffle(mbpp)
    gq = lambda d: {"q": d["question"], "a": d["answer"].replace("####", "The answer is")}
    dq = lambda d: {"q": d["instruction"] + (("\n\n" + d["context"]) if d["context"] else ""), "a": d["response"]}
    trainset = (camel_train[:n_mix] + [gq(d) for d in gsm_tr[:n_mix]] + [dq(d) for d in dol[:n_mix]]
                + [{"q": d["text"] + "\nYour code should pass these tests:\n" + "\n".join(d["test_list"]), "a": d["code"]}
                   for d in mbpp[:n_mix]])
    evals = {"camel": camel_eval, "gsm8k": [gq(d) for d in gsm_te[:n_ev]], "dolly": [dq(d) for d in dol[-n_ev:]]}
    allmm = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test")); random.Random(1).shuffle(allmm)

    def mmq(ex):
        opts = "\n".join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(ex["options"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": ex["answer"], "cat": ex["category"]}
    print(f"trening {len(trainset)} (blandet), data lastet {time.time() - t0:.0f}s", flush=True)
    CK = f"/cache/ontology/{tag}"
    os.makedirs(CK, exist_ok=True)
    lex = Lexicon(common)
    stop = {w.lower() for w in common[:100]}
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    E = model.get_input_embeddings()
    S = torch.load(src)
    # samle alle betydninger i store tensorer; ord -> (start, slutt)
    rng, Cs, Ks, Ws = {}, [], [], []
    for k, ss in S["onto"].items():
        rng[k] = (len(Cs), len(Cs) + len(ss))
        for s in ss:
            Cs.append(s["c"].float()); Ks.append(s["key"].float()); Ws.append(s["w"])
    Cm = torch.stack(Cs).cuda(); K0 = torch.stack(Ks).cuda()
    W = torch.tensor(Ws, dtype=torch.float32, device="cuda")
    logprior = torch.zeros_like(W)
    for k, (a, b) in rng.items():
        logprior[a:b] = torch.log(W[a:b] / W[a:b].sum())
    print(f"ontologi lastet: {len(rng)} ord, {len(Cm)} betydninger", flush=True)
    _st = {}

    def static(s):
        if s not in _st:
            with torch.no_grad():
                x = E(torch.tensor(tok(s, add_special_tokens=False).input_ids, device="cuda")).float()
            m = x.mean(0); _st[s] = m / m.norm() * x.norm(dim=-1).mean()
        return _st[s]

    def emb(s):
        with torch.no_grad():
            return E(torch.tensor(tok(s, add_special_tokens=False).input_ids, device="cuda"))

    def ctx_vec(segs, i):
        ks = [segs[j][3] for j in range(max(0, i - win), min(len(segs), i + win + 1)) if j != i and segs[j][3] not in stop]
        if not ks:
            return None
        return F.normalize(torch.stack([F.normalize(static(" " + k), dim=0) for k in ks]).mean(0), dim=0)

    def select(key, segs, si, keys, bias, rnd, stats=None):
        a, b = rng[key]
        c = ctx_vec(segs, si)
        if b - a == 1 or c is None:
            return Cm[a + int(W[a:b].argmax())]
        sc = keys[a:b] @ c + 0.02 * logprior[a:b] + (bias[a:b] if bias is not None else 0)
        if stats is not None:
            s0 = K0[a:b] @ c + 0.02 * logprior[a:b]
            stats["valg"] += 1; stats["endret"] += int(sc.argmax() != s0.argmax())
        if rnd is None:
            return Cm[a + int(sc.argmax())]
        top2 = sc.topk(2).values
        other = torch.where(sc >= top2[0], top2[1], top2[0])
        x = 0.5 + 0.99 * torch.tanh((sc - other) / tau)        # i (-0.49, 1.49): round gir 1 for vinneren, ellers 0
        h = rnd(x)
        return h @ Cm[a:b]

    from nltk.corpus import wordnet as wn
    RT = ["er-en", "typer", "har-del", "del-av", "motsatt", "beslektet"]

    def rels(sy):
        lem = lambda ss: [x for y in ss for x in y.lemmas()[:2]]
        return {"er-en": lem(sy.hypernyms() + sy.instance_hypernyms()), "typer": lem(sy.hyponyms()[:8]),
                "har-del": lem(sy.part_meronyms() + sy.substance_meronyms() + sy.member_meronyms()),
                "del-av": lem(sy.part_holonyms() + sy.substance_holonyms() + sy.member_holonyms()),
                "motsatt": [a for l in sy.lemmas() for a in l.antonyms()],
                "beslektet": [d for l in sy.lemmas() for d in l.derivationally_related_forms()][:8]
                + lem(sy.similar_tos() + sy.also_sees() + sy.attributes())}

    def unit(words):
        ws = [w for w in words if w]
        if not ws:
            return None
        return F.normalize(torch.stack([F.normalize(static(" " + w), dim=0) for w in ws]).mean(0), dim=0)
    _syn, _rel, gstat = {}, {}, collections.Counter()

    def synset_of(key, idx):
        if idx not in _syn:
            cands = wn.synsets(key.replace(" ", "_"))[:12]
            best = None
            if cands:
                sc = []
                for sy in cands:
                    sig = unit([w.strip(".,;()") for w in sy.definition().split() if w.lower() not in stop][:20]
                               + [l.name().replace("_", " ") for h in sy.hypernyms() for l in h.lemmas()[:2]])
                    sc.append(float(sig @ K0[idx]) if sig is not None else -1)
                best = cands[max(range(len(cands)), key=lambda i: sc[i])]
            _syn[idx] = best
        return _syn[idx]

    def relvecs(key, idx):
        """[len(RT), 2048] relasjonsvektorer og maske for betydning idx av ordet key."""
        if idx not in _rel:
            sy = synset_of(key, idx)
            V = torch.zeros(len(RT), 2048, device="cuda"); m = torch.zeros(len(RT), device="cuda")
            if sy is not None:
                rr = rels(sy)
                for j, r in enumerate(RT):
                    u = unit([l.name().replace("_", " ") for l in rr[r]])
                    if u is not None:
                        V[j] = u; m[j] = 1
            _rel[idx] = (V, m)
        return _rel[idx]
    gkeys = sorted(rng); _perm = list(gkeys); random.Random(0).shuffle(_perm); shufmap = dict(zip(gkeys, _perm))

    def sense_idx(key, segs, si):
        a, b = rng[key]
        c = ctx_vec(segs, si)
        if b - a == 1 or c is None:
            return a + int(W[a:b].argmax())
        return a + int((K0[a:b] @ c + 0.02 * logprior[a:b]).argmax())

    def graph_delta(mode, M, key, idx):
        if mode == "c2gs":                       # kontroll: kantene til et tilfeldig annet ord (dets vanligste betydning)
            k2 = shufmap[key]; a2, b2 = rng[k2]
            V, m = relvecs(k2, a2 + int(W[a2:b2].argmax()))
        else:
            V, m = relvecs(key, idx)
        gstat["ord"] += 1; gstat["med kant"] += int(m.sum() > 0); gstat["kanter"] += int(m.sum())
        if m.sum() == 0:
            return 0
        if mode == "c2gu":
            return M["R"][0]((V * m[:, None]).sum(0) / m.sum())
        return sum(M["R"][j](V[j]) for j in range(len(RT)) if m[j] > 0)

    def build(body, mode, M, stats=None):
        if mode in ("c2g", "c2gu", "c2gs"):
            enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
            ids = torch.tensor(enc.input_ids, device="cuda"); offs = enc.offset_mapping
            x = E(ids).float()
            segs = lex.segment(body)
            rows, vecs, ti = [], [], 0
            for si, (s, e, kind, key) in enumerate(segs):
                if key in stop or key not in rng:
                    continue
                while ti < len(offs) and offs[ti][1] <= s:
                    ti += 1
                if ti >= len(offs):
                    break
                idx = sense_idx(key, segs, si)
                rows.append(ti); vecs.append(M["P"](Cm[idx]) + graph_delta(mode, M, key, idx))
            if rows:
                x = x.index_add(0, torch.tensor(rows, device="cuda"), torch.stack(vecs))
            return [M["prefix"].to(torch.bfloat16), x.to(torch.bfloat16)], len(ids)
        if mode in ("c2s", "c2r"):
            enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
            ids = torch.tensor(enc.input_ids, device="cuda"); offs = enc.offset_mapping
            x = E(ids).float()
            segs = lex.segment(body)
            rows, vecs, ti = [], [], 0
            for si, (s, e, kind, key) in enumerate(segs):
                if key in stop or key not in rng:
                    continue
                while ti < len(offs) and offs[ti][1] <= s:
                    ti += 1
                if ti >= len(offs):
                    break
                rows.append(ti)
                if mode == "c2s":
                    vecs.append(select(key, segs, si, K0, None, None))
                else:
                    vecs.append(select(key, segs, si, M["keys"], M["bias"], M["rnd"], stats))
            if rows:
                x = x.index_add(0, torch.tensor(rows, device="cuda"), M["P"](torch.stack(vecs)))
            return [M["prefix"].to(torch.bfloat16), x.to(torch.bfloat16)], len(ids)
        if mode in ("A", "c2"):
            x = emb(body)
            return ([M["prefix"].to(torch.bfloat16)] if mode == "c2" else []) + [x], len(x)
        segs = lex.segment(body)
        vs, pos, n = [], 0, 0
        for si, (s, e, kind, key) in enumerate(segs):
            pre = body[pos:s]; lead = ""
            if pre.endswith(" "):
                pre, lead = pre[:-1], " "
            if pre:
                x = emb(pre); vs.append(x); n += len(x)
            v = static(lead + body[s:e])
            if mode != "Eall" and key not in stop and key in rng:
                if mode == "c1":
                    v = v + M["P"](F.normalize(static(" " + key), dim=0))
                elif mode == "ctx":
                    v = v + M["P"](select(key, segs, si, K0, None, None))
                else:
                    v = v + M["P"](select(key, segs, si, M["keys"], M["bias"], M["rnd"], stats))
            vs.append(v.to(torch.bfloat16)[None]); n += 1
            pos = e
        if body[pos:]:
            x = emb(body[pos:]); vs.append(x); n += len(x)
        return vs, n

    def seq(body, tail, mode, M, ans=None, stats=None):
        vs, n = build(body, mode, M, stats)
        return torch.cat([emb(PRE)] + vs + [emb(tail)] + ([E(ans)] if ans is not None else [])), n

    suffix = SYSTEM_SUFFIX + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def new_modules(mode):
        M = {}
        if mode == "ctx":
            P = torch.nn.Linear(2048, 2048).cuda(); P.load_state_dict(S["P"]); M["P"] = P
            return M
        P = torch.nn.Linear(2048, 2048).cuda()
        torch.nn.init.zeros_(P.weight); torch.nn.init.zeros_(P.bias)
        M["P"] = P
        if mode in ("c2g", "c2gu", "c2gs"):
            M["R"] = torch.nn.ModuleList([torch.nn.Linear(2048, 2048, bias=False) for _ in (RT if mode != "c2gu" else [0])]).cuda()
            for r in M["R"]:
                torch.nn.init.zeros_(r.weight)
        if mode in ("c2", "c2s", "c2r", "c2g", "c2gu", "c2gs"):
            M["prefix"] = torch.nn.Parameter(emb("Read the following request carefully and then write a careful, detailed answer.").float().clone())
        if mode in ("rfs", "ste", "c2r"):
            M["keys"] = torch.nn.Parameter(K0.clone()); M["bias"] = torch.nn.Parameter(torch.zeros_like(W))
            M["rnd"] = make_round(0.0 if mode == "ste" else 0.184)
        return M

    def params(M):
        g = [{"params": list(M["P"].parameters()), "lr": lr}]
        if "R" in M:
            g.append({"params": list(M["R"].parameters()), "lr": lr})
        if "prefix" in M:
            g.append({"params": [M["prefix"]], "lr": lr})
        if "keys" in M:
            g.append({"params": [M["keys"], M["bias"]], "lr": lr_keys})
        return g

    def save(M, path):
        torch.save({k: (v.state_dict() if hasattr(v, "state_dict") else v.detach().cpu()) for k, v in M.items() if k != "rnd"}, path)

    def load(M, path):
        d = torch.load(path)
        for k, v in d.items():
            if k in ("P", "R"):
                M[k].load_state_dict(v)
            else:
                M[k].data.copy_(v.cuda())

    # ---------------------------------------------------------------- trening
    Ms, info = {}, {}
    for mode in [m for m in train_modes.split(",") if m]:
        M = new_modules(mode); Ms[mode] = M
        path = f"{CK}/{mode}.pt"
        if os.path.exists(path):
            load(M, path); info[mode] = json.load(open(path + ".json")); print(f"{mode} lastet", flush=True); continue
        opt = torch.optim.AdamW(params(M), weight_decay=0.0)
        losses, t1 = [], time.time()
        for ep in range(epochs):
            order = list(range(len(trainset))); random.Random(ep).shuffle(order)
            for step, i in enumerate(order):
                it = trainset[i]
                A = torch.tensor(tok(it["a"], add_special_tokens=False).input_ids[:256], device="cuda")
                X, _ = seq(it["q"], suffix, mode, M, A)
                lg = model(inputs_embeds=X[None]).logits[0, -len(A) - 1:-1].float()
                loss = F.cross_entropy(lg, A) / 8
                if loss.requires_grad:        # oppgaver uten ontologiord gir ingen gradient i rfs-modus
                    loss.backward()
                if (step + 1) % 8 == 0:
                    opt.step(); opt.zero_grad()
                losses.append(float(loss) * 8)
        info[mode] = {"loss start/slutt": [round(float(np.mean(losses[:200])), 4), round(float(np.mean(losses[-200:])), 4)],
                      "sek": round(time.time() - t1)}
        save(M, path); json.dump(info[mode], open(path + ".json", "w")); vol.commit()
        print(f"{mode} trent og lagret: {info[mode]}", flush=True)

    # ---------------------------------------------------------------- måling
    mm = [mmq(e) for e in allmm if e["category"] == "physics"][:n_mmlu]
    other = [mmq(e) for e in allmm if e["category"] != "physics"][:n_other]
    sets = list(evals.items()) + [("mmlu_fysikk", mm), ("mmlu_andre", other)]
    letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]
    res = {}
    with torch.no_grad():
        for kind, items in sets:
            for mode, M in Ms.items():
                path = f"{CK}/eval_{kind}_{mode}.json"
                if os.path.exists(path):
                    res.setdefault(kind, {})[mode] = json.load(open(path)); continue
                r = {"nll": [], "len": [], "ok": []}
                st = {"valg": 0, "endret": 0} if mode in ("rfs", "ste", "c2r") else None
                for it in items:
                    if "a" in it:
                        body, tail = it["q"], suffix
                        ans = torch.tensor(tok(it["a"], add_special_tokens=False).input_ids[:max_ans], device="cuda")
                    else:
                        body = it["q"]
                        tail = ("\n\nAnswer with the letter of the correct option." + SYSTEM_SUFFIX
                                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is (")
                        ans = None
                    X, n = seq(body, tail, mode, M, ans, st)
                    r["len"].append(n)
                    if ans is not None:
                        lg = model(inputs_embeds=X[None]).logits[0, -len(ans) - 1:-1].float()
                        r["nll"].append(float(F.cross_entropy(lg, ans)))
                    else:
                        ll = torch.log_softmax(model(inputs_embeds=X[None]).logits[0, -1].float()[letters], -1)
                        gi = "ABCDEFGHIJ".index(it["gold"])
                        r["nll"].append(float(-ll[gi])); r["ok"].append(int(ll.argmax()) == gi)
                if st:
                    r["valg endret mot faste nøkler"] = f"{st['endret']} av {st['valg']}"
                res.setdefault(kind, {})[mode] = r
                json.dump(r, open(path, "w")); vol.commit()
                print(f"måling {kind}/{mode} lagret ({time.time() - t0:.0f}s)", flush=True)
    names = {"A": "A: original", "Eall": "Eall: én vektor per ord", "ctx": "Eall + P(betydning, faste nøkler) [E2]",
             "c1": "KONTROLL c1: Eall + P(ordets egen vektor)", "c2": "KONTROLL c2: original + lærte prompt-vektorer",
             "rfs": "Eall + P(betydning, trenbart valg, RFS)", "ste": "Eall + P(betydning, trenbart valg, STE)",
             "c2s": "original + prompt-vektorer + P(betydning, faste nøkler)",
             "c2r": "original + prompt-vektorer + P(betydning, trenbart valg, RFS)",
             "c2g": "c2s + typede relasjoner (WordNet-kanter fra valgt betydning)",
             "c2gu": "KONTROLL: c2s + utypede relasjoner", "c2gs": "KONTROLL: c2s + typede kanter fra tilfeldig annet ord"}
    out = {}
    for kind, d in res.items():
        out[kind] = {}
        for mode, r in d.items():
            o = {"NLL": round(float(np.mean(r["nll"])), 4), "inndata-lengde": round(float(np.mean(r["len"])), 1)}
            if r["ok"]:
                o["riktig"] = f"{100 * np.mean(r['ok']):.1f} %"
            if "valg endret mot faste nøkler" in r:
                o["valg endret mot faste nøkler"] = r["valg endret mot faste nøkler"]
            out[kind][names[mode]] = o
    return {"res": out, "trening": info, "graf": dict(gstat), "synset koblet": sum(v is not None for v in _syn.values()),
            "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n_mix: int = 600, epochs: int = 2, n_eval: int = 300, n_ev: int = 200, n_mmlu: int = 200, n_other: int = 300,
         tag: str = "E5", train_modes: str = "c2g,c2gu,c2gs"):
    import glob
    from sft import RESULTS_DIR
    D = "/mnt/HC_Volume_106406885/modell2/data"
    common = [w.strip() for w in open(f"{D}/vocab/google10k.txt") if w.strip()][:1000]
    fs = sorted(glob.glob(f"{D}/camel_physics/raw/*.json")); random.Random(5).shuffle(fs)

    def load(ff):
        out = []
        for f in ff:
            d = json.load(open(f)); out.append({"q": d["message_1"], "a": d["message_2"]})
        return out
    R = run.remote(load(fs[:n_eval]), load(fs[5500:5500 + n_mix]), common, epochs=epochs, n_mix=n_mix, n_ev=n_ev,
                   n_mmlu=n_mmlu, n_other=n_other, tag=tag, train_modes=train_modes)
    print(json.dumps(R, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ontology_{tag}.json", "w"), indent=1, ensure_ascii=False)
