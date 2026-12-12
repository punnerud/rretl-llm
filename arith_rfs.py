"""Reversibel, sammensettbar aritmetikk (rRETL-tanken) lært med gradient gjennom round() — RFS vs STE vs myk.

Lærere: eksakte siffer-celler i PySpell-stil (bare heltall, //, %, ingen import).
Elever: én liten MLP-celle per operasjon, brukt rekursivt over sifrene med delte vekter.
Cellen har en diskret latent tilstand (mente/lån/rest) som går gjennom round() — gradienten derfra er
RFS-surrogatet (arXiv 2612.00568: round rotert 45° -> trekantbølge -> 1. Fourier-ledd) eller STE.
Tilstanden er bare overvåket indirekte, via sifrene den påvirker senere.

Operasjonspar (forward / inverse):
  ADD  (a, b)  -> s = a + b          LSD->MSD, tilstand mente 0..1
  SUB  (s, b)  -> a = s - b          LSD->MSD, tilstand lån 0..1          (inverse av ADD, residual = b)
  MULD (a, d)  -> y = a * d          LSD->MSD, tilstand mente 0..8
  DIVD (y, d)  -> q = y // d, r      MSD->LSD, tilstand rest 0..d-1      (inverse av MULD, residual = d)

rRETL-kjede: (a, b, d) --ADD--> s --MULD--> y ; tilbake: y --DIVD--> s' --SUB--> a'.
Residualen lagrer (b, d) og korreksjonen a - a'. Med residual er rundturen eksakt per konstruksjon;
andelen ikke-null korreksjonssifre måler hvor mye av operasjonen nettet IKKE har lært.

  python arith_rfs.py --steps 3000 --seeds 0,1,2
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

torch.set_num_threads(2)
OUT = os.environ.get("ARITH_OUT", "/mnt/HC_Volume_106406885/modell2/results")


# ----------------------------------------------------------------------------- lærere (PySpell-stil)
def add_cell(a, b, c):
    s = a + b + c
    return s % 10, s // 10


def sub_cell(s, b, w):
    x = s - b - w
    if x < 0:
        return x + 10, 1
    return x, 0


def muld_cell(a, d, c):
    p = a * d + c
    return p % 10, p // 10


def divd_cell(y, d, r):
    x = r * 10 + y
    return x // d, x % d


# Vektoriserte versjoner (samme regler) for datagenerering
def teach(op, x1, x2):
    """x1, x2: (B, L) heltall, LSD først. Returnerer målsifre (B, L) og slutt-tilstand (B,)."""
    B, L = x1.shape
    out = torch.zeros(B, L, dtype=torch.long)
    st = torch.zeros(B, dtype=torch.long)
    order = range(L - 1, -1, -1) if op == "divd" else range(L)
    for i in order:
        a, b = x1[:, i], x2[:, i] if x2.dim() == 2 else x2
        if op == "add":
            s = a + b + st; out[:, i], st = s % 10, s // 10
        elif op == "sub":
            x = a - b - st; neg = (x < 0).long(); out[:, i], st = x + 10 * neg, neg
        elif op == "muld":
            p = a * b + st; out[:, i], st = p % 10, p // 10
        elif op == "divd":
            x = st * 10 + a; out[:, i], st = x // b, x % b
    return out, st


def sample(op, B, L, gen):
    if op in ("add", "sub"):
        a = torch.randint(0, 10, (B, L), generator=gen)
        b = torch.randint(0, 10, (B, L), generator=gen)
        if op == "add":
            return a, b
        s, c = teach("add", a, b)  # SUB får s = a + b (L+1 sifre) og b, og skal gi a
        s = torch.cat([s, c[:, None]], 1)
        return s, torch.cat([b, torch.zeros(B, 1, dtype=torch.long)], 1)
    d = torch.randint(1, 10, (B,), generator=gen)
    return torch.randint(0, 10, (B, L), generator=gen), d


# ----------------------------------------------------------------------------- avrunding med surrogat
def make_round(A):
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


def make_smooth_round(A):
    """Integralet av RFS-gradienten: den glatte kurven y - x + s*sin(pi(x+y)) = 0, s = sqrt2*A
    (round rotert 45°, kun 1. Fourier-ledd, rotert tilbake). Går eksakt gjennom alle heltall.
    Forover: Newton fra round(x). Bakover: dy/dx = (1 - c cos)/(1 + c cos), c = sqrt2*pi*A (= RFS-gradienten)."""
    sA = math.sqrt(2) * A
    C = math.pi * sA

    class S(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            y = torch.round(x)
            for _ in range(12):
                F = y - x + sA * torch.sin(math.pi * (x + y))
                dF = 1 + C * torch.cos(math.pi * (x + y))
                y = torch.clamp(y - F / dF, x - sA, x + sA)
            ctx.save_for_backward(x + y)
            return y

        @staticmethod
        def backward(ctx, g):
            (u,) = ctx.saved_tensors
            k = C * torch.cos(math.pi * u)
            return g * (1 - k) / (1 + k)

    return S.apply


def hat(x, n=10):
    """Trekant-/hatt-koding: én-hot når x er heltall, lineær interpolasjon ellers (gradient slipper gjennom)."""
    j = torch.arange(n, dtype=x.dtype)
    return torch.clamp(1 - (x[..., None] - j).abs(), min=0)


class Cell(nn.Module):
    def __init__(self, n_in=3, h=128, onehot=False):
        super().__init__()
        self.onehot = onehot
        d_in = 30 if onehot else n_in
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, a, b, st):
        if self.onehot:  # sifre er alltid heltall; tilstanden kan være glatt -> hatt-koding (klemt til 0..9)
            feat = torch.cat([hat(a), hat(b), hat(st.clamp(0, 9))], -1)
        else:
            feat = torch.stack([a / 10, b / 10, st / 10], -1)
        z = self.net(feat)
        return z[..., 0] * 10, z[..., 1] * 10  # pre-avrundet siffer, pre-avrundet tilstand


def run(cell, op, x1, x2, q):
    """Kjør eleven rekursivt. q: avrundingsfunksjon (eller identitet i myk modus)."""
    B, L = x1.shape
    x1 = x1.float(); x2 = x2.float()
    st = torch.zeros(B)
    outs = [None] * L
    order = range(L - 1, -1, -1) if op == "divd" else range(L)
    for i in order:
        b = x2[:, i] if x2.dim() == 2 else x2
        u, v = cell(x1[:, i], b, st)
        outs[i] = q(u)
        st = q(v)
    return torch.stack(outs, 1), st


def exact(cell, op, L, n=2000, seed=123):
    gen = torch.Generator().manual_seed(seed + L)
    x1, x2 = sample(op, n, L, gen)
    tgt, tst = teach(op, x1, x2)
    with torch.no_grad():
        out, st = run(cell, op, x1, x2, torch.round)
    ok = (out.round().long() == tgt).all(1) & (st.round().long() == tst)
    return ok.float().mean().item()


def train(op, mode, seed, steps, lr=3e-3, B=256, Lmax=8, onehot=False, eval_every=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    cell = Cell(onehot=onehot)
    opt = torch.optim.Adam(cell.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    if mode == "soft":
        q = lambda x: x
    elif mode == "rfsint":
        q = None  # settes per steg (A annealeres 0.12 -> 0.22, dvs. c 0.53 -> 0.98)
    else:
        q = make_round({"rfs": 0.184, "ste": 0.0}[mode])
    t0 = time.time()
    curve = []
    for step in range(steps):
        if eval_every and step % eval_every == 0:
            curve.append((step, exact(cell, op, 16, n=500)))
        if mode == "rfsint" and step % 100 == 0:
            q = make_smooth_round(0.12 + 0.10 * step / steps)
        L = int(torch.randint(1, Lmax + 1, (1,), generator=gen))
        x1, x2 = sample(op, B, L, gen)
        tgt, tst = teach(op, x1, x2)
        out, st = run(cell, op, x1, x2, q)
        loss = ((out - tgt.float()) ** 2).mean() + ((st - tst.float()) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(cell.parameters(), 1.0)
        opt.step(); sched.step()
    if eval_every:
        curve.append((steps, exact(cell, op, 16, n=500)))
        train.curve = curve
    return cell, loss.item(), time.time() - t0


def chain(cells, L, n=2000, seed=7):
    """rRETL: (a,b,d) -ADD-> s -MULD-> y ; y -DIVD-> s' -SUB-> a'. Residual = (b, d, a - a')."""
    gen = torch.Generator().manual_seed(seed + L)
    a = torch.randint(0, 10, (n, L), generator=gen)
    b = torch.randint(0, 10, (n, L), generator=gen)
    d = torch.randint(1, 10, (n,), generator=gen)
    z = torch.zeros(n, 1, dtype=torch.long)
    with torch.no_grad():
        s, c = run(cells["add"], "add", a, b, torch.round)
        s = torch.cat([s.long(), c.long()[:, None]], 1)
        y, c2 = run(cells["muld"], "muld", s, d, torch.round)
        y = torch.cat([y.long(), c2.long()[:, None]], 1)
        s2, _ = run(cells["divd"], "divd", y, d, torch.round)
        s2 = s2.long()[:, : L + 1]
        a2, _ = run(cells["sub"], "sub", s2, torch.cat([b, z], 1), torch.round)
        a2 = a2.long()[:, :L]
    # sannhet for forward-delen (er y riktig?)
    ts, tc = teach("add", a, b); ts = torch.cat([ts, tc[:, None]], 1)
    ty, tc2 = teach("muld", ts, d); ty = torch.cat([ty, tc2[:, None]], 1)
    corr = a - a2  # rRETL-korreksjonsresidual
    return {"forward_exact": (y == ty).all(1).float().mean().item(),
            "roundtrip_exact_uten_residual": (corr == 0).all(1).float().mean().item(),
            "residual_nonzero_digits": (corr != 0).float().mean().item(),
            "roundtrip_exact_med_residual": ((a2 + corr) == a).all(1).float().mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--modes", default="rfs,ste,soft")
    ap.add_argument("--ops", default="add,sub,muld,divd")
    ap.add_argument("--lens", default="8,16,32,64,128")
    ap.add_argument("--onehot", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    args = ap.parse_args()
    lens = [int(x) for x in args.lens.split(",")]
    res = {"args": vars(args), "runs": [], "chains": []}
    tag = time.strftime("%Y%m%d-%H%M%S")
    for seed in [int(s) for s in args.seeds.split(",")]:
        for mode in args.modes.split(","):
            cells = {}
            for op in args.ops.split(","):
                cell, loss, secs = train(op, mode, seed, args.steps, onehot=args.onehot, eval_every=args.eval_every)
                acc = {L: exact(cell, op, L) for L in lens}
                cells[op] = cell
                r = {"op": op, "mode": mode, "seed": seed, "final_loss": loss, "secs": secs, "exact": acc}
                if args.eval_every:
                    r["curve"] = train.curve
                    r["steps_to_99"] = next((st for st, a in train.curve if a >= 0.99), None)
                res["runs"].append(r)
                print(f"{op:4s} {mode:6s} s{seed} til99 {r.get('steps_to_99')} loss {loss:.4f} {secs:.0f}s  exact@len " +
                      " ".join(f"{L}:{acc[L]:.3f}" for L in lens), flush=True)
            if set(cells) >= {"add", "sub", "muld", "divd"}:
                for L in (8, 32):
                    c = chain(cells, L)
                    res["chains"].append({"mode": mode, "seed": seed, "L": L, **c})
                    print(f"  kjede {mode} s{seed} L={L}: " + " ".join(f"{k} {v:.3f}" for k, v in c.items()), flush=True)
            json.dump(res, open(f"{OUT}/{tag}_arith_rfs.json", "w"), indent=1)
    print("->", f"{OUT}/{tag}_arith_rfs.json")


if __name__ == "__main__":
    main()
