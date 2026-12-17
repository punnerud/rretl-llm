"""E6d: nøkkel-verdi-minne på tre nivåer (ord i kontekst, setning, hele spørsmålet), ingen lærer ved bruk.

Bygging: læreren og eleven leser korpuset (samme filtrerte MMLU-korpus som E6c). For hver forekomst lagres
  nøkkel = elevens tilstand (lag 14, finnes ved bruk), verdi = lærerens tilstand (lag 18), snitt over tokenene.
  ord: hver ontologi-ordforekomst; setning: hver setning/alternativlinje; spørsmål: hele spørsmålsteksten.
Bruk: elevens rene tilstander gir spørringer -> topp-k (k=8, softmax over cosinus/0,05) blant lagrede nøkler
  (ord: bare forekomster av samme ord) -> vektet verdi -> egen lavrang-mapper per nivå -> elevens residual etter lag 14
  på tokenene til ordet/setningen/spørsmålet. Under trening utelates forekomster fra samme spørsmål.
  w, s, q : ett nivå;  all : alle tre;  all_self : KONTROLL, alle tre med elevens egne tilstander som verdi.
Sammenlign med E6b (lærer aktiv) og E6c (snitt per betydning).

E6c (trinn 2): lærerkunnskap lagret i ontologien, ingen lærer når modellen brukes.

Database: læreren (Qwen3-8B, lag 18) leser et korpus av MMLU-spørsmål (holdt-ut MMLU og målte MMLU-Pro-spørsmål filtrert
bort). For hvert ontologiord velges betydning med faste nøkler (som c2s), og lærerens snitt-tilstand over ordets tokens
summeres per betydning. Ved bruk: oppslag DB[betydning] -> samme lavrang-mapper -> elevens residual etter lag 14 på ordets
tokens. Læreren brukes bare til KL-målet under trening.
  t8db   : database fra læreren
  selfdb : KONTROLL, identisk database bygget av elevens egne tilstander (lag 14)
Sammenlign med E6b (læreren aktiv: 63,7 / 27,5 / 42,3 %; kontroll 58,2 / 23,0 / 35,7 %).

E6b: rettet test. Samme mapper og kontroll som E6 trinn 1, men trent på flervalgsspørsmål med kunnskap (MMLU),
der læreren er klart bedre. Mål: 0,5 * CE(fasitbokstav) + 0,5 * KL(lærerens bokstavfordeling || elevens).
Måling: holdt-ut MMLU, MMLU-Pro fysikk og andre fag (MMLU-Pro-spørsmål som finnes i treningsdataene er fjernet).

E6 trinn 1: kan tilstander fra en større modell (Qwen3-8B) bære kunnskap inn i 1,7B-modellen?

Læreren leser samme tokensekvens (samme tokenizer) som eleven, frem til svaret. Lærerens tilstand fra et midtre lag
kartlegges med en liten lavrang-mapper (d -> 256 -> 2048, null-initialisert ut) og legges til elevens residualstrøm
etter lag 14 på de samme posisjonene. Eleven er fryst; bare mapperen trenes.

Mål: 0,5 * CE(fasit) + 0,5 * KL(lærerens fordeling || elevens) på svartokenene. Samme mål for alle varianter.
  t8   : kilde = Qwen3-8B, lag 18 av 36
  self : KONTROLL, kilde = eleven selv (lag 14, ren kjøring). Samme mapper og samme mål.
         Bare forskjellen t8 - self er kunnskap fra den store modellen.
Måling: camel, GSM8K, Dolly (NLL mot fasit), MMLU-Pro fysikk og andre fag (bokstav), for eleven (A), læreren og variantene.

  modal run teacher_map.py
"""
import json
import os
import random
import time

import modal

from sft import SYSTEM_SUFFIX, eval_image, vol

app = modal.App("teacher-mem")
img = (eval_image.pip_install("nltk")
       .run_commands("python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4")
       .add_local_python_source("sft", "lexicon"))
PRE = "<|im_start|>user\n"


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=98304, timeout=7200)
def run(common, model_path="/cache/ckpt/sft9_plan", teacher="Qwen/Qwen3-8B", t_layer=18, s_layer=14,
        rank=256, train_modes="w,s,q,all,all_self", topk=8, temp=0.05, epochs=2, win=8, src="/cache/ontology/onto_v1.pt", n_corpus=0, lr=3e-4, n_train=4000, n_hold=400, n_mmlu=200, n_other=300, max_ans=384,
        tag="E6d"):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    vol.reload()
    from datasets import load_dataset
    t0 = time.time()
    L = "ABCDEFGHIJ"
    mm1 = list(load_dataset("cais/mmlu", "all", split="test")) + list(load_dataset("cais/mmlu", "all", split="validation"))
    random.Random(7).shuffle(mm1)

    def q1(ex):
        opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(ex["choices"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": L[ex["answer"]], "k": len(ex["choices"])}
    trainset = [q1(e) for e in mm1[:n_train]]
    seen = {" ".join(e["question"].split())[:80].lower() for e in mm1[:n_train]}
    allmm = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test")); random.Random(1).shuffle(allmm)
    allmm = [e for e in allmm if " ".join(e["question"].split())[:80].lower() not in seen]

    def mmq(ex):
        opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(ex["options"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": ex["answer"], "k": len(ex["options"])}
    evals = {"mmlu_holdt": [q1(e) for e in mm1[n_train:n_train + n_hold]],
             "mmlu_fysikk": [mmq(e) for e in allmm if e["category"] == "physics"][:n_mmlu],
             "mmlu_andre": [mmq(e) for e in allmm if e["category"] != "physics"][:n_other]}
    evkeys = {" ".join(e["q"].split("\n\nOptions:")[0].split())[:80].lower() for v in evals.values() for e in v}
    corpus = [q1(e) for e in mm1[:n_train] + mm1[n_train + n_hold:]
              if " ".join(e["question"].split())[:80].lower() not in evkeys]
    corpus = corpus[:n_corpus] if n_corpus else corpus
    print(f"korpus til database: {len(corpus)} spørsmål", flush=True)
    print(f"trening {len(trainset)}, data lastet {time.time() - t0:.0f}s", flush=True)
    CK = f"/cache/teacher_map/{tag}"
    os.makedirs(CK, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    stu = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    tea = AutoModelForCausalLM.from_pretrained(teacher, torch_dtype=torch.bfloat16).cuda().eval()
    ttok = AutoTokenizer.from_pretrained(teacher)
    assert ttok("Hello world, F = ma.").input_ids == tok("Hello world, F = ma.").input_ids, "ulik tokenizer"
    for p in list(stu.parameters()) + list(tea.parameters()):
        p.requires_grad_(False)
    V = min(stu.config.vocab_size, tea.config.vocab_size)
    print(f"modeller lastet {time.time() - t0:.0f}s, vocab {V}", flush=True)
    vol.commit()
    from lexicon import Lexicon
    lex = Lexicon(common)
    stop = {w.lower() for w in common[:100]}
    E = stu.get_input_embeddings()
    S = torch.load(src)
    rng, Ks, Ws = {}, [], []
    for k, ss in S["onto"].items():
        rng[k] = (len(Ks), len(Ks) + len(ss))
        for x in ss:
            Ks.append(x["key"].float()); Ws.append(x["w"])
    K0 = torch.stack(Ks).cuda(); W = torch.tensor(Ws, dtype=torch.float32, device="cuda")
    logprior = torch.zeros_like(W)
    for k, (a, b) in rng.items():
        logprior[a:b] = torch.log(W[a:b] / W[a:b].sum())
    NS = len(K0)
    _st = {}

    def static(w):
        if w not in _st:
            with torch.no_grad():
                x = E(torch.tensor(tok(w, add_special_tokens=False).input_ids, device="cuda")).float()
            m = x.mean(0); _st[w] = m / m.norm() * x.norm(dim=-1).mean()
        return _st[w]

    def ctx_vec(segs, i):
        ks = [segs[j][3] for j in range(max(0, i - win), min(len(segs), i + win + 1)) if j != i and segs[j][3] not in stop]
        if not ks:
            return None
        return F.normalize(torch.stack([F.normalize(static(" " + k), dim=0) for k in ks]).mean(0), dim=0)

    def sense_idx(key, segs, si):
        a, b = rng[key]
        c = ctx_vec(segs, si)
        if b - a == 1 or c is None:
            return a + int(W[a:b].argmax())
        return a + int((K0[a:b] @ c + 0.02 * logprior[a:b]).argmax())
    _sp = {}

    def spans(it):
        """[(tokenposisjoner, betydning)] for ontologiordene i spørsmålet; posisjoner i hele prompten."""
        if it["q"] in _sp:
            return _sp[it["q"]]
        text = PRE + it["q"] + mm_tail
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs, base = enc.offset_mapping, len(PRE)
        segs = lex.segment(it["q"])
        out = []
        for si, (s0, e0, kind, key) in enumerate(segs):
            if key in stop or key not in rng:
                continue
            s1, e1 = s0 + base, e0 + base
            tp = [i for i, (a, b) in enumerate(offs) if a < e1 and b > s1 and i > 0]
            if tp:
                out.append((tp, key))
        _sp[it["q"]] = out
        return out

    import re as _re

    def sent_spans(it):
        """Token-posisjoner per setning/linje i spørsmålet, og for hele spørsmålet."""
        text = PRE + it["q"] + mm_tail
        offs, base = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping, len(PRE)
        tpos = lambda s1, e1: [i for i, (a, b) in enumerate(offs) if a < e1 and b > s1 and i > 0]
        ss = [tpos(m.start() + base, m.end() + base) for m in _re.finditer(r"[^.?!\n]+[.?!]?", it["q"])]
        return [t for t in ss if len(t) >= 3], tpos(base, base + len(it["q"]))

    suffix = SYSTEM_SUFFIX + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    mm_tail = ("\n\nAnswer with the letter of the correct option." + SYSTEM_SUFFIX
               + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is (")
    letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]

    def ids_of(it):
        if "a" in it:
            p = tok(PRE + it["q"] + suffix, add_special_tokens=False).input_ids
            a = tok(it["a"], add_special_tokens=False).input_ids[:max_ans]
        else:
            p = tok(PRE + it["q"] + mm_tail, add_special_tokens=False).input_ids
            a = []
        return torch.tensor(p + a, device="cuda")[None], len(p), len(a)

    def norm(h):
        return F.layer_norm(h.float(), h.shape[-1:]).clamp(-5, 5)

    # ------------------------------------------------- minne på tre nivåer
    qidmap = {it["q"]: n for n, it in enumerate(corpus)}
    mp = f"{CK}/mem.pt"
    if os.path.exists(mp):
        MEM = torch.load(mp); print("minne lastet", flush=True)
    else:
        buf = {lv: {"k": [], "vt": [], "qid": [], "key": []} for lv in "wsq"}
        t1 = time.time()
        with torch.no_grad():
            for n, it in enumerate(corpus):
                ids, P, _ = ids_of(it)
                ht = norm(tea(ids, output_hidden_states=True).hidden_states[t_layer][0])
                hs = norm(stu(ids, output_hidden_states=True).hidden_states[s_layer][0])
                ss, qq = sent_spans(it)
                for lv, items in (("w", spans(it)), ("s", [(t, None) for t in ss]), ("q", [(qq, None)] if qq else [])):
                    for tp, key in items:
                        buf[lv]["k"].append(hs[tp].mean(0).half()); buf[lv]["vt"].append(ht[tp].mean(0).half())
                        buf[lv]["qid"].append(n); buf[lv]["key"].append(key)
                if n % 2000 == 0:
                    print(f"minne {n}/{len(corpus)} ({time.time() - t1:.0f}s)", flush=True)
        MEM = {lv: {"k": torch.stack(d["k"]).cpu(), "vt": torch.stack(d["vt"]).cpu(), "qid": torch.tensor(d["qid"]),
                    "key": d["key"]} for lv, d in buf.items()}
        torch.save(MEM, mp); vol.commit()
    G = {}
    for lv, d in MEM.items():
        g = {"kn": F.normalize(d["k"].cuda().float(), dim=-1).half(), "vt": d["vt"].cuda(), "vs": d["k"].cuda(),
             "qid": d["qid"].cuda()}
        if lv == "w":
            byk = {}
            for i, k in enumerate(d["key"]):
                byk.setdefault(k, []).append(i)
            g["byk"] = {k: torch.tensor(v, device="cuda") for k, v in byk.items()}
        G[lv] = g
        print(f"minne {lv}: {len(d['qid'])} forekomster", flush=True)
    dstat = {"ord": 0, "med oppslag": 0}

    def retrieve(lv, q, vkey, ex, cand=None):
        g = G[lv]
        kn = g["kn"] if cand is None else g["kn"][cand]
        sim = (kn.float() @ q)
        qi = g["qid"] if cand is None else g["qid"][cand]
        sim = sim.masked_fill(qi == ex, -1e4)
        k = min(topk, len(sim))
        v, i = sim.topk(k)
        ok = v > -1e3
        if not ok.any():
            return None
        v, i = v[ok], i[ok]
        w = torch.softmax(v / temp, 0)
        idx = i if cand is None else cand[i]
        return w @ g[vkey][idx].float()

    # ------------------------------------------------- injeksjon i elevens residual etter lag s_layer
    inj = {"d": None}

    def hook(mod, inp, out):
        if inj["d"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        d = inj["d"]
        h = torch.cat([h[:, :d.shape[1]] + d.to(h.dtype), h[:, d.shape[1]:]], 1)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    stu.model.layers[s_layer - 1].register_forward_hook(hook)

    def source(mode, ids, P):
        """Kildetilstander for promptposisjonene [1, P, d]."""
        with torch.no_grad():
            if mode == "t8":
                h = tea(ids[:, :P], output_hidden_states=True).hidden_states[t_layer]
            else:
                inj["d"] = None
                h = stu(ids[:, :P], output_hidden_states=True).hidden_states[s_layer]
        h = norm(h); h[:, 0] = 0                                   # første token: massiv-aktiveringssink
        return h

    def new_mapper(d_in):
        m = torch.nn.Sequential(torch.nn.Linear(d_in, rank), torch.nn.GELU(), torch.nn.Linear(rank, 2048)).cuda()
        torch.nn.init.zeros_(m[2].weight); torch.nn.init.zeros_(m[2].bias)
        return m
    LV = {"w": "w", "s": "s", "q": "q", "all": "wsq", "all_self": "wsq"}

    def new_mods(mode):
        d_in = stu.config.hidden_size if mode == "all_self" else tea.config.hidden_size
        return torch.nn.ModuleDict({lv: new_mapper(d_in) for lv in LV[mode]})

    def mem_delta(mode, M, it, P):
        vkey = "vs" if mode == "all_self" else "vt"
        ex = qidmap.get(it["q"], -1)
        ids, _, _ = ids_of(it)
        with torch.no_grad():
            inj["d"] = None
            hs = norm(stu(ids[:, :P], output_hidden_states=True).hidden_states[s_layer][0])
        d = torch.zeros(1, P, 2048, device="cuda")
        for lv in LV[mode]:
            rows, vals = [], []
            with torch.no_grad():
                if lv == "w":
                    for tp, key in spans(it):
                        dstat["ord"] += 1
                        cand = G["w"]["byk"].get(key)
                        if cand is None:
                            continue
                        v = retrieve("w", F.normalize(hs[tp].mean(0), dim=0), vkey, ex, cand)
                        if v is not None:
                            dstat["med oppslag"] += 1
                            rows += tp; vals += [v] * len(tp)
                else:
                    ss, qq = sent_spans(it)
                    for tp in (ss if lv == "s" else ([qq] if qq else [])):
                        v = retrieve(lv, F.normalize(hs[tp].mean(0), dim=0), vkey, ex)
                        if v is not None:
                            rows += tp; vals += [v] * len(tp)
            if rows:
                d = d.index_add(1, torch.tensor(rows, device="cuda"), M[lv](torch.stack(vals))[None])
        return d

    def forward(mode, M, ids, P, it=None):
        inj["d"] = mem_delta(mode, M, it, P) if M is not None else None
        out = stu(ids).logits
        inj["d"] = None
        return out

    # ------------------------------------------------- trening
    Ms, info = {"A": None}, {}
    for mode in [m for m in train_modes.split(",") if m]:
        M = new_mods(mode); Ms[mode] = M
        path = f"{CK}/{mode}.pt"
        if os.path.exists(path):
            M.load_state_dict(torch.load(path)); info[mode] = json.load(open(path + ".json")); print(f"{mode} lastet"); continue
        opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=0.01)
        ce_l, kl_l, t1 = [], [], time.time()
        for ep in range(epochs):
            order = list(range(len(trainset))); random.Random(ep).shuffle(order)
            for step, i in enumerate(order):
                it = trainset[i]
                ids, P, _ = ids_of(it)
                li = letters[:it["k"]]
                with torch.no_grad():
                    tl = torch.log_softmax(tea(ids).logits[0, -1].float()[li], -1)
                lg = torch.log_softmax(forward(mode, M, ids, P, it)[0, -1].float()[li], -1)
                gi = L.index(it["gold"])
                ce = -lg[gi]
                kl = (tl.exp() * (tl - lg)).sum()
                ((0.5 * ce + 0.5 * kl) / 8).backward()
                if (step + 1) % 8 == 0:
                    opt.step(); opt.zero_grad()
                ce_l.append(float(ce)); kl_l.append(float(kl))
                if step % 1000 == 0:
                    print(f"{mode} ep {ep} steg {step}: ce {np.mean(ce_l[-500:]):.4f} kl {np.mean(kl_l[-500:]):.4f} "
                          f"({time.time() - t1:.0f}s)", flush=True)
        info[mode] = {"ce start/slutt": [round(float(np.mean(ce_l[:500])), 4), round(float(np.mean(ce_l[-500:])), 4)],
                      "kl start/slutt": [round(float(np.mean(kl_l[:500])), 4), round(float(np.mean(kl_l[-500:])), 4)],
                      "sek": round(time.time() - t1)}
        torch.save(M.state_dict(), path); json.dump(info[mode], open(path + ".json", "w")); vol.commit()
        print(f"{mode} trent og lagret: {info[mode]}", flush=True)

    # ------------------------------------------------- måling (eleven A, læreren, variantene)
    res = {}
    with torch.no_grad():
        for kind, items in evals.items():
            for mode in [m for m in Ms if m != "A"]:
                path = f"{CK}/eval_{kind}_{mode}.json"
                if os.path.exists(path):
                    res.setdefault(kind, {})[mode] = json.load(open(path)); continue
                r = {"nll": [], "ok": []}
                for it in items:
                    ids, P, La = ids_of(it)
                    lg = forward(mode, Ms[mode], ids, P, it)
                    if La:
                        r["nll"].append(float(F.cross_entropy(lg[0, P - 1:P + La - 1].float(), ids[0, P:P + La])))
                    else:
                        ll = torch.log_softmax(lg[0, -1].float()[letters[:it["k"]]], -1)
                        gi = L.index(it["gold"])
                        r["nll"].append(float(-ll[gi])); r["ok"].append(int(ll.argmax()) == gi)
                res.setdefault(kind, {})[mode] = r
                json.dump(r, open(path, "w")); vol.commit()
                print(f"måling {kind}/{mode} lagret ({time.time() - t0:.0f}s)", flush=True)
    names = {"A": "A: elev alene", "lærer": f"lærer {teacher} alene",
             "w": "minne: ord i kontekst", "s": "minne: setning", "q": "minne: hele spørsmålet",
             "all": "minne: alle tre nivåer", "all_self": "KONTROLL: alle tre nivåer, egne tilstander som verdi"}
    out = {}
    for kind, d in res.items():
        out[kind] = {}
        for mode, r in d.items():
            o = {"NLL": round(float(np.mean(r["nll"])), 4)}
            if r["ok"]:
                o["riktig"] = f"{100 * np.mean(r['ok']):.1f} %"
            out[kind][names[mode]] = o
    return {"res": out, "trening": info, "oppslag": dstat, "minne": {lv: len(MEM[lv]["qid"]) for lv in MEM}, "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n_train: int = 4000, epochs: int = 2, n_hold: int = 400, n_mmlu: int = 200, n_other: int = 300, tag: str = "E6d",
         train_modes: str = "w,s,q,all,all_self", n_corpus: int = 0):
    from sft import RESULTS_DIR
    D = "/mnt/HC_Volume_106406885/modell2/data"
    common = [w.strip() for w in open(f"{D}/vocab/google10k.txt") if w.strip()][:1000]
    R = run.remote(common, epochs=epochs, n_train=n_train, n_hold=n_hold, n_mmlu=n_mmlu, n_other=n_other, tag=tag,
                   train_modes=train_modes, n_corpus=n_corpus)
    print(json.dumps(R, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_teacher_mem_{tag}.json", "w"), indent=1,
              ensure_ascii=False)
