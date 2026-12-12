"""Integer Discrete Flows (Hoogeboom m.fl. 2019) med RFS i stedet for STE — reversibel per konstruksjon.

Additivt koblingslag på heltall:   y_a = x_a,  y_b = x_b + round(t(x_a))
Invers (eksakt, uansett hva t er):  x_b = y_b - round(t(y_a))
Flyten lærer å forutsi og trekke fra (t ≈ -E[x_b | x_a]), så z blir prediksjons-residualer; inversen legger
prediksjonene tilbake. Taps-funksjon: bits/dim under en diskretisert logistisk prior på z.

Gradienten gjennom round() — det eneste som skiller metodene:
  ste     identitet (IDF-paperets valg)
  rfs     hard round forover, RFS-gradient bakover (45°-rotert trapp -> trekantbølge, A = 0.184)
  rfsint  integralet av RFS-gradienten forover: glatt kurve y - x + sqrt2*A*sin(pi(x+y)) = 0 (eksakt gjennom
          heltall), A annealeres 0.12 -> 0.22; eksakt derivert bakover. Evaluering alltid med hard round.

  python idf_rfs.py --layers 4,16 --modes ste,rfs,rfsint --seeds 0,1,2 --steps 3000
"""
import argparse
import gzip
import json
import math
import os
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn

from arith_rfs import make_round, make_smooth_round

torch.set_num_threads(2)
DATA = "/mnt/HC_Volume_106406885/modell2/data/mnist"
OUT = os.environ.get("IDF_OUT", "/mnt/HC_Volume_106406885/modell2/results")
URL = "https://ossci-datasets.s3.amazonaws.com/mnist/{}-images-idx3-ubyte.gz"


def load(split):
    os.makedirs(DATA, exist_ok=True)
    fn = f"{DATA}/{split}-images-idx3-ubyte.gz"
    if not os.path.exists(fn):
        urllib.request.urlretrieve(URL.format(split), fn)
    with gzip.open(fn) as f:
        raw = f.read()
    n, r, c = np.frombuffer(raw[4:16], dtype=">u4")
    x = np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, r, c).astype(np.float32)
    x = x.reshape(n, r // 2, 2, c // 2, 2).mean((2, 4))  # 14x14, fortsatt 8 bit
    return torch.from_numpy(np.round(x).reshape(n, -1))


class Coupling(nn.Module):
    def __init__(self, D, h, g):
        super().__init__()
        self.register_buffer("perm", torch.randperm(D, generator=g))
        self.register_buffer("inv", torch.argsort(self.perm))
        self.da = D // 2
        self.net = nn.Sequential(nn.Linear(self.da, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, D - self.da))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)  # starter som identitet

    def t(self, xa):
        return self.net((xa - 127.5) / 64.0) * 16.0

    def forward(self, x, q):  # stokk -> transformer halvparten -> stokk tilbake (z beholder pikselrekkefølgen)
        x = x[:, self.perm]
        xa, xb = x[:, : self.da], x[:, self.da:]
        return torch.cat([xa, xb + q(self.t(xa))], 1)[:, self.inv]

    def inverse(self, y):
        y = y[:, self.perm]
        ya, yb = y[:, : self.da], y[:, self.da:]
        x = torch.cat([ya, yb - torch.round(self.t(ya))], 1)
        return x[:, self.inv]


class IDF(nn.Module):
    def __init__(self, D, layers, h, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.layers = nn.ModuleList([Coupling(D, h, g) for _ in range(layers)])
        self.mu = nn.Parameter(torch.full((D,), 0.0))
        self.log_s = nn.Parameter(torch.full((D,), math.log(30.0)))

    def forward(self, x, q):
        for l in self.layers:
            x = l(x, q)
        return x

    def inverse(self, z):
        for l in reversed(self.layers):
            z = l.inverse(z)
        return z

    def bpd(self, z):
        s = self.log_s.exp()
        up = torch.sigmoid((z + 0.5 - self.mu) / s)
        lo = torch.sigmoid((z - 0.5 - self.mu) / s)
        logp = torch.log((up - lo).clamp_min(1e-12))
        return -logp.sum(1).mean() / (z.shape[1] * math.log(2))


def run(mode, layers, seed, steps, xtr, xte, h=256, B=128, lr=1e-3, eval_every=500):
    torch.manual_seed(seed)
    model = IDF(xtr.shape[1], layers, h, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(100 + seed)
    q = make_round({"ste": 0.0, "rfs": 0.184}[mode]) if mode != "rfsint" else None
    curve, t0 = [], time.time()

    def test_bpd():
        with torch.no_grad():
            return model.bpd(model(xte, torch.round)).item()

    with torch.no_grad():  # prior starter fra datastatistikk (samme som referansen «bare prior»)
        model.mu.copy_(xtr.mean(0)); model.log_s.copy_((xtr.std(0).clamp_min(1.0) * math.sqrt(3) / math.pi).log())
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            curve.append((step, round(test_bpd(), 4)))
        if step == steps:
            break
        if mode == "rfsint" and step % 100 == 0:
            q = make_smooth_round(0.12 + 0.10 * step / steps)
        xb = xtr[torch.randint(0, len(xtr), (B,), generator=g)]
        loss = model.bpd(model(xb, q))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
    with torch.no_grad():
        z = model(xte, torch.round)
        rec = (model.inverse(z) == xte).all(1).float().mean().item()
        is_int = bool((z == z.round()).all())
    return {"mode": mode, "layers": layers, "seed": seed, "test_bpd": curve[-1][1], "curve": curve,
            "exact_reconstruction": rec, "z_is_integer": is_int, "secs": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2,8")
    ap.add_argument("--modes", default="ste,rfs,rfsint")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    args = ap.parse_args()
    xtr, xte = load("train"), load("t10k")[: args.n_test]
    base = IDF(xtr.shape[1], 0, 1, 0)  # bare prior (ingen flyt): referanse
    with torch.no_grad():
        base.mu.copy_(xtr.mean(0)); base.log_s.copy_((xtr.std(0).clamp_min(1.0) * math.sqrt(3) / math.pi).log())
    res = {"args": vars(args), "prior_only_bpd": round(base.bpd(xte).item(), 4), "runs": []}
    print(f"bare prior (uavhengige piksler): {res['prior_only_bpd']} bits/dim", flush=True)
    tag = time.strftime("%Y%m%d-%H%M%S")
    for L in [int(x) for x in args.layers.split(",")]:
        for seed in [int(s) for s in args.seeds.split(",")]:
            for mode in args.modes.split(","):
                r = run(mode, L, seed, args.steps, xtr, xte)
                res["runs"].append(r)
                print(f"L={L:2d} {mode:6s} s{seed}: test bpd {r['test_bpd']:.4f}  kurve {[c[1] for c in r['curve']]}  "
                      f"rekonstruksjon {r['exact_reconstruction']:.3f} heltall {r['z_is_integer']}  {r['secs']}s", flush=True)
                json.dump(res, open(f"{OUT}/{tag}_idf_rfs.json", "w"), indent=1)
    print("->", f"{OUT}/{tag}_idf_rfs.json")


if __name__ == "__main__":
    main()
