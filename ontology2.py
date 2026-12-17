"""E3: kontroll og trenbart betydningsvalg med RFS. Gjenbruker ontologien og projeksjonen fra E2 (/cache/ontology/onto_v1.pt).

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

from sft import SYSTEM_SUFFIX, eval_image, load_math_tasks, vol

app = modal.App("ontology2")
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
def run(evalset, trainset, common, model_path="/cache/ckpt/sft9_plan", train_modes="c1,c2,rfs,ste", epochs=2,
        lr=3e-4, lr_keys=1e-3, tau=0.05, n_mmlu=200, max_ans=384, win=8, tag="E3", src="/cache/ontology/onto_v1.pt"):
    import collections
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lexicon import Lexicon
    t0 = time.time()
    CK = f"/cache/ontology/{tag}"
    os.makedirs(CK, exist_ok=True)
    vol.reload()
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

    def build(body, mode, M, stats=None):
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
        if mode == "c2":
            M["prefix"] = torch.nn.Parameter(emb("The following is a physics question. Read it carefully and then write a detailed solution.").float().clone())
        if mode in ("rfs", "ste"):
            M["keys"] = torch.nn.Parameter(K0.clone()); M["bias"] = torch.nn.Parameter(torch.zeros_like(W))
            M["rnd"] = make_round(0.184 if mode == "rfs" else 0.0)
        return M

    def params(M):
        g = [{"params": list(M["P"].parameters()), "lr": lr}]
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
            if k == "P":
                M["P"].load_state_dict(v)
            else:
                M[k].data.copy_(v.cuda())

    # ---------------------------------------------------------------- trening
    Ms, info = {"A": {}, "Eall": {}, "ctx": new_modules("ctx")}, {}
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
                loss.backward()
                if (step + 1) % 8 == 0:
                    opt.step(); opt.zero_grad()
                losses.append(float(loss) * 8)
        info[mode] = {"loss start/slutt": [round(float(np.mean(losses[:200])), 4), round(float(np.mean(losses[-200:])), 4)],
                      "sek": round(time.time() - t1)}
        save(M, path); json.dump(info[mode], open(path + ".json", "w")); vol.commit()
        print(f"{mode} trent og lagret: {info[mode]}", flush=True)

    # ---------------------------------------------------------------- måling
    mm = [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"][:n_mmlu]
    letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]
    res, sel_stats = {}, {}
    with torch.no_grad():
        for kind, items in (("camel", evalset), ("mmlu", mm)):
            for mode, M in Ms.items():
                path = f"{CK}/eval_{kind}_{mode}.json"
                if os.path.exists(path):
                    res.setdefault(kind, {})[mode] = json.load(open(path)); continue
                r = {"nll": [], "len": [], "ok": []}
                st = {"valg": 0, "endret": 0} if mode in ("rfs", "ste") else None
                for it in items:
                    if kind == "camel":
                        body, tail = it["q"], suffix
                        ans = torch.tensor(tok(it["a"], add_special_tokens=False).input_ids[:max_ans], device="cuda")
                    else:
                        body, rest = it["q"].split("\n\nAnswer with the letter")
                        tail = "\n\nAnswer with the letter" + rest + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is ("
                        ans = None
                    X, n = seq(body, tail, mode, M, ans, st)
                    r["len"].append(n)
                    if kind == "camel":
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
             "rfs": "Eall + P(betydning, trenbart valg, RFS)", "ste": "Eall + P(betydning, trenbart valg, STE)"}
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
    return {"res": out, "trening": info, "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n_train: int = 2000, epochs: int = 2, n_eval: int = 500, n_mmlu: int = 200, tag: str = "E3",
         train_modes: str = "c1,c2,rfs,ste"):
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
    R = run.remote(load(fs[:n_eval]), load(fs[5500:5500 + n_train]), common, epochs=epochs, n_mmlu=n_mmlu, tag=tag,
                   train_modes=train_modes)
    print(json.dumps(R, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ontology_{tag}.json", "w"), indent=1, ensure_ascii=False)
