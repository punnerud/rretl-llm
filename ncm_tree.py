"""Beslutningstre ved inferens for mini-NCM (6×6 sudoku), kun CPU, bruker GPU-trente modeller fra ncm/gpu/ncm.

Strategier (alle bruker samme trente NCM, ingen ny trening):
  greedy       : argmax på hvert nivå (5 NFE), som i evalueringen
  bestofN      : N greiner, temperatur-sampling på de grove nivåene → sifre → verifikator (sudoku-reglene) velger
                 en gyldig gren; ellers den med færrest regelbrudd   (N×5 NFE, men parallelt: dybde 5)
  refine       : greedy → sjekk regelbrudd → lås de sikreste ikke-konfliktende cellene som "gitte" → kjør på nytt
                 (iterativ, dybde 5×R)
  tree         : bestofN + refine på beste gren
Verifikatoren er gratis her (sudoku-regler); i kode tilsvarer den enhetstester, i matte math_verify.

  NCM_OUT=/mnt/HC_Volume_106406885/modell2/ncm/gpu/ncm python ncm_tree.py --gen ncm_digits_tok_hybrid_A0.184_allk_s0_s0
"""
import argparse
import json
import os
import time

os.environ.setdefault("NCM_OUT", "/mnt/HC_Volume_106406885/modell2/ncm/gpu/ncm")
import numpy as np
import torch
import torch.nn.functional as F

import ncm_sudoku as S

torch.set_num_threads(2)


def violations(G):
    """Antall regelbrudd per rutenett (duplikater i rader/kolonner/bokser). G: [B, 36] tensor 1..6."""
    G = G.view(-1, S.N, S.N)
    oh = F.one_hot(G.clamp(0, S.N), S.N + 1)[..., 1:].float()  # [B,6,6,6]
    rows = (oh.sum(2) - 1).clamp(min=0).sum((1, 2))
    cols = (oh.sum(1) - 1).clamp(min=0).sum((1, 2))
    bx = oh.view(-1, 3, 2, 2, 3, S.N).permute(0, 1, 3, 2, 4, 5).reshape(-1, 6, 6, S.N)
    boxes = (bx.sum(2) - 1).clamp(min=0).sum((1, 2))
    return rows + cols + boxes


def cell_conflicts(G):
    """Per celle: antall andre celler i samme rad/kol/boks med samme siffer. G: [B,36]."""
    B = G.size(0)
    r = torch.arange(36) // 6
    c = torch.arange(36) % 6
    b = (r // 2) * 2 + (c // 3)
    peer = ((r[:, None] == r[None]) | (c[:, None] == c[None]) | (b[:, None] == b[None])) & ~torch.eye(36, dtype=torch.bool)
    same = (G[:, :, None] == G[:, None, :]) & peer[None]
    return same.sum(-1)


@torch.no_grad()
def sample_path(gen, tok, puzzle, temp, branch_levels):
    """Én forward-kjede (5 NFE). Grove nivåer i branch_levels samples med temperatur, resten argmax.
    Returnerer sifre [B,36] og sannsynligheter [B,36,7]."""
    codes = []
    K = len(S.LEVELS)
    for k in range(K - 1):
        zprev = tok.zhat_from_codes(codes) if codes else None
        logits = gen(puzzle, [k], [zprev])[0]
        if temp > 0 and k in branch_levels:
            codes.append(torch.distributions.Categorical(logits=logits / temp).sample())
        else:
            codes.append(logits.argmax(-1))
    h = gen(puzzle, [K - 1], [tok.zhat_from_codes(codes)], digits=True)[0]
    p = h.softmax(-1)
    p[..., 0] = 0
    d = p.argmax(-1)
    d = torch.where(puzzle > 0, puzzle, d)  # gitte tall er gitt
    return d, p


@torch.no_grad()
def refine(gen, tok, puzzle, rounds, per_round=6):
    P = puzzle.clone()
    d, p = sample_path(gen, tok, P, 0, ())
    nfe = 5
    for _ in range(rounds):
        bad = violations(d) > 0
        if not bad.any():
            break
        conf = p.max(-1).values
        conf = torch.where((P > 0) | (cell_conflicts(d) > 0), torch.full_like(conf, -1), conf)
        top = conf.topk(per_round, -1).indices
        newP = P.clone()
        newP.scatter_(1, top, d.gather(1, top))
        P = torch.where(bad[:, None], newP, P)
        d2, p2 = sample_path(gen, tok, P, 0, ())
        nfe += 5
        d = torch.where(bad[:, None], d2, d)
        p = torch.where(bad[:, None, None], p2, p)
    return d, nfe


@torch.no_grad()
def best_of_n(gen, tok, puzzle, n, temp, branch_levels, refine_rounds=0):
    B = puzzle.size(0)
    Pn = puzzle.repeat_interleave(n, 0)
    torch.manual_seed(0)
    if refine_rounds:
        # grein først, så forbedre hver grein (tree): enkel variant = sample grein, deretter refine fra den
        d, p = sample_path(gen, tok, Pn, temp, branch_levels)
        dd, _ = refine_from(gen, tok, Pn, d, p, refine_rounds)
        d = dd
    else:
        d, _ = sample_path(gen, tok, Pn, temp, branch_levels)
    v = violations(d).view(B, n)
    pick = v.argmin(-1)  # gyldig (0 brudd) foretrekkes, ellers færrest brudd
    return d.view(B, n, 36)[torch.arange(B), pick]


@torch.no_grad()
def best_of_n_conf(gen, tok, puzzle, n, temp, branch_levels):
    """Kontroll uten verifikator: velg grein etter modellens egen sikkerhet (snitt log-sannsynlighet for sifrene)."""
    B = puzzle.size(0)
    Pn = puzzle.repeat_interleave(n, 0)
    torch.manual_seed(0)
    d, p = sample_path(gen, tok, Pn, temp, branch_levels)
    score = p.max(-1).values.clamp_min(1e-9).log().mean(-1).view(B, n)
    return d.view(B, n, 36)[torch.arange(B), score.argmax(-1)]


@torch.no_grad()
def refine_random(gen, tok, puzzle, rounds, per_round=6):
    """Kontroll: samme løkke som refine, men låser tilfeldige (ikke-konfliktende) celler i stedet for de sikreste."""
    g = torch.Generator().manual_seed(0)
    P = puzzle.clone()
    d, p = sample_path(gen, tok, P, 0, ())
    for _ in range(rounds):
        bad = violations(d) > 0
        if not bad.any():
            break
        conf = torch.rand(d.shape, generator=g)
        conf = torch.where((P > 0) | (cell_conflicts(d) > 0), torch.full_like(conf, -1), conf)
        top = conf.topk(per_round, -1).indices
        newP = P.clone()
        newP.scatter_(1, top, d.gather(1, top))
        P = torch.where(bad[:, None], newP, P)
        d2, _ = sample_path(gen, tok, P, 0, ())
        d = torch.where(bad[:, None], d2, d)
    return d


@torch.no_grad()
def refine_from(gen, tok, P, d, p, rounds, per_round=6):
    P = P.clone()
    for _ in range(rounds):
        bad = violations(d) > 0
        if not bad.any():
            break
        conf = p.max(-1).values
        conf = torch.where((P > 0) | (cell_conflicts(d) > 0), torch.full_like(conf, -1), conf)
        top = conf.topk(per_round, -1).indices
        newP = P.clone()
        newP.scatter_(1, top, d.gather(1, top))
        P = torch.where(bad[:, None], newP, P)
        d2, p2 = sample_path(gen, tok, P, 0, ())
        d = torch.where(bad[:, None], d2, d)
        p = torch.where(bad[:, None, None], p2, p)
    return d, p


def _groups():
    r = torch.arange(36) // 6
    c = torch.arange(36) % 6
    b = (r // 2) * 2 + (c // 3)
    return [r, c, b]


GROUPS = _groups()


def maxent_project(p, puzzle, iters=50):
    """Jaynes / minimum kryss-entropi: finn q som minimerer KL(q || p) under reglene
    (hver celle har én verdi; hvert siffer forekommer nøyaktig én gang per rad, kolonne og boks; gitte tall er faste).
    Løses med iterativ proporsjonal tilpasning (Sinkhorn/IPF), som konvergerer til I-projeksjonen.
    p: [B,36,7] (indeks 0 ubrukt) -> q: [B,36,6] for sifrene 1..6."""
    q = p[..., 1:].clamp_min(1e-6)
    giv = F.one_hot((puzzle - 1).clamp(min=0), S.N).float()
    q = torch.where((puzzle > 0)[..., None], giv, q)
    for _ in range(iters):
        q = q / q.sum(-1, keepdim=True)  # én verdi per celle
        for g in GROUPS:  # hvert siffer én gang per gruppe
            sums = torch.zeros(q.size(0), 6, S.N).index_add_(1, g, q)
            q = q / sums[:, g, :].clamp_min(1e-9)
        q = torch.where((puzzle > 0)[..., None], giv, q)
    return q / q.sum(-1, keepdim=True)


@torch.no_grad()
def maxent_refine(gen, tok, puzzle, rounds, per_round=6, iters=50):
    """Tenk i regler: modellens sannsynligheter -> MaxEnt-projeksjon på reglene -> beslutt; ved brudd lås
    de sikreste (etter projeksjon) og kjør modellen på nytt."""
    P = puzzle.clone()
    _, p = sample_path(gen, tok, P, 0, ())
    q = maxent_project(p, P, iters)
    d = q.argmax(-1) + 1
    for _ in range(rounds):
        bad = violations(d) > 0
        if not bad.any():
            break
        conf = q.max(-1).values
        conf = torch.where((P > 0) | (cell_conflicts(d) > 0), torch.full_like(conf, -1), conf)
        top = conf.topk(per_round, -1).indices
        newP = P.clone()
        newP.scatter_(1, top, d.gather(1, top))
        P = torch.where(bad[:, None], newP, P)
        _, p2 = sample_path(gen, tok, P, 0, ())
        q2 = maxent_project(p2, P, iters)
        d = torch.where(bad[:, None], q2.argmax(-1) + 1, d)
        q = torch.where(bad[:, None, None], q2, q)
    return d


@torch.no_grad()
def ar_decode(m, P, temp=0.0, gen=None):
    """AR (36 sekvensielle steg), gitte tall tvinges inn. Returnerer sifre og sannsynlighet per celle."""
    out = torch.zeros(P.size(0), 0, dtype=torch.long)
    probs = []
    for i in range(S.L):
        lg = S.ar_forward(m, P, out)[:, i]
        lg[:, 0] = -1e9
        pr = lg.softmax(-1)
        nxt = torch.multinomial((lg / temp).softmax(-1), 1, generator=gen) if temp > 0 else pr.argmax(-1, keepdim=True)
        nxt = torch.where(P[:, i:i + 1] > 0, P[:, i:i + 1], nxt)
        probs.append(pr.gather(1, nxt))
        out = torch.cat([out, nxt], 1)
    return out, torch.cat(probs, 1)


@torch.no_grad()
def ar_refine(m, puzzle, rounds, per_round=6):
    P = puzzle.clone()
    d, conf = ar_decode(m, P)
    for _ in range(rounds):
        bad = violations(d) > 0
        if not bad.any():
            break
        c = torch.where((P > 0) | (cell_conflicts(d) > 0), torch.full_like(conf, -1), conf)
        top = c.topk(per_round, -1).indices
        newP = P.clone()
        newP.scatter_(1, top, d.gather(1, top))
        P = torch.where(bad[:, None], newP, P)
        d2, c2 = ar_decode(m, P)
        d = torch.where(bad[:, None], d2, d)
        conf = torch.where(bad[:, None], c2, conf)
    return d


@torch.no_grad()
def ar_best_of_n(m, puzzle, n, temp=1.0):
    B = puzzle.size(0)
    g = torch.Generator().manual_seed(0)
    d, _ = ar_decode(m, puzzle.repeat_interleave(n, 0), temp, g)
    pick = violations(d).view(B, n).argmin(-1)
    return d.view(B, n, 36)[torch.arange(B), pick]


def main_ar(a):
    m = S.Seq()
    m.load_state_dict(torch.load(f"{S.OUT}/{a.ar}.pt", map_location="cpu"))
    m.eval()
    T = np.load(f"{S.OUT}/test.npz")
    strategies = {"ar_greedy": (lambda P: ar_decode(m, P)[0], 36, 36),
                  "ar_refine4": (lambda P: ar_refine(m, P, 4), 180, 180),
                  "ar_best4": (lambda P: ar_best_of_n(m, P, 4), 144, 36),
                  "ar_best16": (lambda P: ar_best_of_n(m, P, 16), 576, 36)}
    res = {"ar": a.ar, "n_per_diff": a.n, "results": {}}
    for name in a.strategies.split(","):
        fn, nfe_total, depth = strategies[name]
        t0 = time.time()
        out = {"nfe_total_max": nfe_total, "sequential_depth_max": depth}
        for diff in ("easy", "medium", "hard"):
            P = torch.from_numpy(T[diff][: a.n]).long()
            preds = torch.cat([fn(P[i:i + 50]) for i in range(0, len(P), 50)]).numpy()
            out[diff] = float(np.mean([S.valid(g, p) for g, p in zip(preds, P.numpy())]))
        out["cpu_s"] = time.time() - t0
        res["results"][name] = out
        print(a.ar, name, json.dumps(out), flush=True)
    json.dump(res, open(f"/mnt/HC_Volume_106406885/modell2/ncm/tree_{a.ar}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="ncm_digits_tok_hybrid_A0.184_allk_s0_s0")
    ap.add_argument("--n", type=int, default=200, help="oppgaver per vanskelighetsgrad")
    ap.add_argument("--strategies", default="greedy,refine1,refine2,refine4,refine8,best4,best16,best64,tree16")
    ap.add_argument("--ar", default="", help="f.eks. ar_s0: kjør AR-strategier i stedet")
    a = ap.parse_args()
    if a.ar:
        if a.strategies == ap.get_default("strategies"):
            a.strategies = "ar_greedy,ar_refine4,ar_best4,ar_best16"
        return main_ar(a)
    meta = json.load(open(f"{S.OUT}/{a.gen}.json"))
    tok = S.load_tok(meta["tok"])
    gen = S.NCMGen()
    gen.load_state_dict(torch.load(f"{S.OUT}/{a.gen}.pt", map_location="cpu"))
    gen.eval()
    T = np.load(f"{S.OUT}/test.npz")
    BR = (0, 1, 2, 3)  # grein på alle grove nivåer (1, 2, 6, 12)
    strategies = {
        "greedy": (lambda P: sample_path(gen, tok, P, 0, ())[0], 5, 5),
        "refine1": (lambda P: refine(gen, tok, P, 1)[0], 10, 10),
        "refine2": (lambda P: refine(gen, tok, P, 2)[0], 15, 15),
        "refine4": (lambda P: refine(gen, tok, P, 4)[0], 25, 25),
        "refine8": (lambda P: refine(gen, tok, P, 8)[0], 45, 45),
        "best4": (lambda P: best_of_n(gen, tok, P, 4, 1.0, BR), 20, 5),
        "maxent": (lambda P: maxent_refine(gen, tok, P, 0), 5, 5),
        "rules_only": (lambda P: maxent_project(torch.ones(P.size(0), 36, S.N + 1), P).argmax(-1) + 1, 0, 0),
        "maxent_refine1": (lambda P: maxent_refine(gen, tok, P, 1), 10, 10),
        "maxent_refine2": (lambda P: maxent_refine(gen, tok, P, 2), 15, 15),
        "maxent_refine4": (lambda P: maxent_refine(gen, tok, P, 4), 25, 25),
        "best16_conf": (lambda P: best_of_n_conf(gen, tok, P, 16, 1.0, BR), 80, 5),
        "refine4_random": (lambda P: refine_random(gen, tok, P, 4), 25, 25),
        "best16": (lambda P: best_of_n(gen, tok, P, 16, 1.0, BR), 80, 5),
        "best64": (lambda P: best_of_n(gen, tok, P, 64, 1.0, BR), 320, 5),
        "tree16": (lambda P: best_of_n(gen, tok, P, 16, 1.0, BR, refine_rounds=4), 400, 25),
    }
    res = {"gen": a.gen, "n_per_diff": a.n, "results": {}}
    for name in a.strategies.split(","):
        fn, nfe_total, depth = strategies[name]
        t0 = time.time()
        out = {"nfe_total_max": nfe_total, "sequential_depth_max": depth}
        for diff in ("easy", "medium", "hard"):
            P = torch.from_numpy(T[diff][: a.n]).long()
            preds = torch.cat([fn(P[i:i + 50]) for i in range(0, len(P), 50)]).numpy()
            out[diff] = float(np.mean([S.valid(g, p) for g, p in zip(preds, P.numpy())]))
        out["cpu_s"] = time.time() - t0
        res["results"][name] = out
        print(a.gen, name, json.dumps(out), flush=True)
    tag = "" if a.strategies == ap.get_default("strategies") else "_" + a.strategies.replace(",", "-")[:60]
    path = f"/mnt/HC_Volume_106406885/modell2/ncm/tree_{a.gen}{tag}.json"
    json.dump(res, open(path, "w"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
