"""RFS for variabelbinding: kan bindingen tall -> variabel læres bare fra om svaret blir riktig, gjennom et hardt valg?

Oppgaver: én lov fra physlib, der målet er et rent potensuttrykk av de andre variablene (log-lineært):
  log y = log c + sum_v p_v log x_v      (eksponenter og konstant funnet numerisk og kontrollert)
Tekst: tall med enhet (+ 1-2 forstyrrende tall fra andre variabler), i tilfeldig rekkefølge.
  named : «the mass is 6.7 kg, ...»          units : «the given quantities are 6.7 kg, ...» (vanskelig)
Elev: sft9_plan, fryst. Tilstanden (lag 14 + 28) ved slutten av hvert tall+enhet -> lineært lag -> skår per variabel
(+ «ingen»). Bindingen er et hardt one-hot-valg forover; svaret regnes deriverbart i log-rommet med lovens eksponenter.
Loven og målet er gitt (det er bindingen som testes).
  sup  : overvåket CE mot riktig variabel (øvre grense, bruker merkelapper)
  soft : bare svarsignal, softmax forover under trening (hardt ved måling)
  ste  : bare svarsignal, hardt forover, rett-gjennom bakover
  rfs  : bare svarsignal, hardt forover, RFS bakover (45°-trekant, 1. Fourier-ledd, A = 0.184)
Måling på holdt-ut oppgaver: binding riktig (tall lovens variabler), svar riktig (innen 3 %), med hard argmax.

  modal run rfs_bind.py
"""
import json
import math
import random
import time

import modal

from sft import RESULTS_DIR, eval_image, vol

app = modal.App("rfs-bind")
img = eval_image.add_local_python_source("sft")
PRE = "<|im_start|>user\n"


def monomial(L, target, rng):
    """(logc, {var: p}) hvis target = c * prod x^p for lovens andre variabler, ellers None."""
    import numpy as np
    from physlib import VARS, solve
    others = [v for v in L.vars if v != target]
    X, Y = [], []
    for _ in range(40):
        g = {v: math.exp(rng.uniform(math.log(VARS[v][2][0]), math.log(VARS[v][2][1]))) for v in others}
        if any(VARS[v][2][0] <= 0 for v in others):
            return None
        try:
            y = solve(g, target, [L])[0]
        except Exception:
            return None
        if y is None or not y > 0:
            return None
        X.append([math.log(g[v]) for v in others] + [1.0]); Y.append(math.log(y))
    X, Y = np.array(X), np.array(Y)
    co, *_ = np.linalg.lstsq(X, Y, rcond=None)
    if np.abs(X @ co - Y).max() > 1e-6:
        return None
    p = {v: float(c) for v, c in zip(others, co[:-1])}
    if any(abs(c * 2 - round(c * 2)) > 1e-6 for c in p.values()):
        return None
    return float(co[-1]), {v: round(c * 2) / 2 for v, c in p.items() if abs(c) > 1e-9}


def make_data(n=3000, seed=0):
    from physlib import LIB, VARS, fmt, nice
    rng = random.Random(seed)
    forms = {}
    for L in LIB.values():
        for t in L.vars:
            m = monomial(L, t, random.Random(1))
            if m and len(m[1]) >= 2 and VARS[t][2][0] > 0:
                forms[(L.name, t)] = m
    keys = sorted(forms)
    allv = sorted(VARS)
    items = []
    while len(items) < n:
        ln, t = rng.choice(keys)
        logc, p = forms[(ln, t)]
        used = sorted(p)
        given = {v: nice(*VARS[v][2], rng) for v in used}
        extra = rng.sample([v for v in allv if v not in used and v != t and VARS[v][2][0] > 0], rng.randint(1, 2))
        for v in extra:
            given[v] = nice(*VARS[v][2], rng)
        order = list(given); rng.shuffle(order)
        y = math.exp(logc + sum(p[v] * math.log(given[v]) for v in used))
        out = {"law": ln, "target": t, "logy": math.log(y), "logc": logc, "p": p, "labels": order,
               "vals": [given[v] for v in order]}
        for kind in ("named", "units"):
            txt, spans = "In a physics problem, " + ("" if kind == "named" else "the given quantities are "), []
            for i, v in enumerate(order):
                piece = (f"{VARS[v][0]} is " if kind == "named" else "")
                num = f"{fmt(given[v])} {VARS[v][1]}"
                txt += ("" if i == 0 else ", ") + piece
                spans.append((len(txt), len(txt) + len(num))); txt += num
            txt += f". What is {VARS[t][0]} in {VARS[t][1]}?"
            out[kind] = {"q": txt, "spans": spans}
        items.append(out)
    return items, allv, len(keys)


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3600)
def run(items, allv, model_path="/cache/ckpt/sft9_plan", layers=(14, 28), seeds=(0, 1, 2), epochs=400, tau=0.5,
        temp=0.3, A=0.184, n_test=600, modes="sup,soft,ste,rfs"):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    V = len(allv); vid = {v: i for i, v in enumerate(allv)}

    def states(kind):
        H = []
        with torch.no_grad():
            for it in items:
                q, sp = it[kind]["q"], it[kind]["spans"]
                enc = tok(PRE + q, add_special_tokens=False, return_offsets_mapping=True)
                hs = model(torch.tensor([enc.input_ids], device="cuda"), output_hidden_states=True).hidden_states
                h = torch.cat([hs[l][0] for l in layers], -1).float()
                rows = []
                for s, e in sp:
                    e1 = e + len(PRE)
                    rows.append(max(i for i, (a, b) in enumerate(enc.offset_mapping) if a < e1))
                H.append(h[rows].cpu())
        return H

    res = {}
    for kind in ("named", "units"):
        H = states(kind)
        flat = torch.cat(H[n_test:])
        a = flat.abs().mean(0); keep = a <= 10 * a.median()
        fs = flat[:, keep].sort(0).values; m_ = fs.shape[0]
        med = fs[m_ // 2]; iqr = (fs[(3 * m_) // 4] - fs[m_ // 4]) / 1.35 + 1e-3
        Hn = [((h[:, keep] - med) / iqr).clamp(-5, 5).cuda() for h in H]
        D = int(keep.sum())
        # pakk: alle spenn i én tensor, med oppgave-indeks
        def pack(idx):
            X = torch.cat([Hn[i] for i in idx]); g = torch.tensor([j for j, i in enumerate(idx) for _ in range(len(Hn[i]))], device="cuda")
            lab = torch.tensor([vid[v] for i in idx for v in items[i]["labels"]], device="cuda")
            lx = torch.tensor([math.log(x) for i in idx for x in items[i]["vals"]], device="cuda")
            P = torch.zeros(len(idx), V + 1, device="cuda")
            for j, i in enumerate(idx):
                for v, pv in items[i]["p"].items():
                    P[j, vid[v]] = pv
            used = torch.tensor([v in items[i]["p"] for i in idx for v in items[i]["labels"]], device="cuda")
            return X, g, lab, lx, P, torch.tensor([items[i]["logc"] for i in idx], device="cuda"), \
                torch.tensor([items[i]["logy"] for i in idx], device="cuda"), used, len(idx)
        tr, te = pack(list(range(n_test, len(items)))), pack(list(range(n_test)))

        C = math.sqrt(2) * math.pi * A

        class R(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, c):
                xq = torch.round(x); ctx.save_for_backward(x - xq); ctx.c = c; return xq

            @staticmethod
            def backward(ctx, gr):
                (th,) = ctx.saved_tensors
                if ctx.c == 0:
                    return gr, None
                k = ctx.c * torch.cos(math.pi * th)
                return gr * (1 - k) / (1 + k), None

        def predict(S, data, mode, lam=1.0):
            X, g, lab, lx, P, lc, ly, used, n = data
            if mode == "soft":
                B = torch.softmax(S / temp, -1)
            elif mode in ("srfs", "anneal"):
                top2 = S.topk(2, -1).values
                other = torch.where(S >= top2[:, :1], top2[:, 1:2], top2[:, :1])
                x = 0.5 * (1 + torch.tanh((S - other) / tau))  # (0, 1): sikkert valg på 0 eller 1
                soft = torch.softmax(S / temp, -1)
                if mode == "srfs":
                    # hardt forover; bakover softmax-gradienten skalert med RFS-faktoren (1-k)/(1+k) for hvert valg
                    th = (x - torch.round(x)).detach()
                    k = C * torch.cos(math.pi * th)
                    f = ((1 - k) / (1 + k)).detach()
                    hard = F.one_hot(S.argmax(-1), V + 1).float()
                    B = hard + soft * f - (soft * f).detach()
                else:
                    # myk -> hard: blanding av softmax og hardt RFS-valg, lam går 0 -> 1
                    B = (1 - lam) * soft + lam * R.apply(x, C)
            else:
                top2 = S.topk(2, -1).values
                other = torch.where(S >= top2[:, :1], top2[:, 1:2], top2[:, :1])
                x = 0.5 * (1 + torch.tanh((S - other) / tau))  # (0, 1): sikkert valg på 0 eller 1
                B = R.apply(x, 0.0 if mode == "ste" else C) if mode in ("ste", "rfs") else F.one_hot(S.argmax(-1), V + 1).float()
            lv = torch.zeros(n, V + 1, device="cuda").index_add(0, g, B * lx[:, None])     # log-verdi per variabel
            return lc + (P * lv).sum(-1)

        def evaluate(Wm, E, scale, data):
            X, g, lab, lx, P, lc, ly, used, n = data
            with torch.no_grad():
                S = scale * F.normalize(Wm(X), dim=-1) @ F.normalize(E, dim=-1).T
                pr = predict(S, data, "hard")
                bind = (S.argmax(-1) == lab)[used].float().mean().item()
                ans = ((pr - ly).abs() < math.log(1.03)).float().mean().item()
            return round(100 * bind, 1), round(100 * ans, 1)

        for mode in modes.split(","):
            r = []
            for seed in seeds:
                torch.manual_seed(seed)
                Wm = torch.nn.Linear(D, 256).cuda(); E = torch.nn.Parameter(torch.randn(V + 1, 256, device="cuda"))
                scale = 10.0
                opt = torch.optim.AdamW(list(Wm.parameters()) + [E], lr=2e-3, weight_decay=1e-2)
                X, g, lab, lx, P, lc, ly, used, n = tr
                curve = []
                for ep in range(epochs):
                    S = scale * F.normalize(Wm(X), dim=-1) @ F.normalize(E, dim=-1).T
                    if mode == "sup":
                        loss = F.cross_entropy(S, lab)
                    else:
                        lam = min(1.0, ep / (0.6 * epochs))
                        loss = F.huber_loss(predict(S, tr, mode, lam), ly, delta=1.0)
                    opt.zero_grad(); loss.backward(); opt.step()
                    if ep % 50 == 49:
                        curve.append(evaluate(Wm, E, scale, te))
                b, a_ = evaluate(Wm, E, scale, te)
                r.append({"binding": b, "svar": a_, "kurve (binding, svar) hver 50. epoke": curve})
            res.setdefault(kind, {})[mode] = {
                "binding %": f"{np.mean([x['binding'] for x in r]):.1f} ± {np.std([x['binding'] for x in r]):.1f}",
                "svar riktig %": f"{np.mean([x['svar'] for x in r]):.1f} ± {np.std([x['svar'] for x in r]):.1f}",
                "per seed": r}
            print(kind, mode, res[kind][mode]["binding %"], res[kind][mode]["svar riktig %"], f"({time.time() - t0:.0f}s)", flush=True)
    return {"res": res, "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n: int = 3000, epochs: int = 400, tau: float = 0.5, amp: float = 0.184, modes: str = "sup,soft,ste,rfs",
         tag: str = ""):
    items, allv, nforms = make_data(n)
    print(f"{len(items)} oppgaver, {nforms} (lov, mål)-par som er potensuttrykk, {len(allv)} variabler")
    print(items[0]["named"]["q"]); print(items[0]["units"]["q"])
    R = run.remote(items, allv, epochs=epochs, tau=tau, A=amp, modes=modes)
    R["data"] = {"oppgaver": len(items), "potensuttrykk": nforms, "variabler": len(allv)}
    print(json.dumps({k: {m: {kk: vv for kk, vv in d.items() if kk != "per seed"} for m, d in v.items()}
                      for k, v in R["res"].items()}, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_rfs_bind{tag}.json", "w"), indent=1, ensure_ascii=False)
