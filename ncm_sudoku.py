"""Mini-NCM (Next-Concept Modeling, arXiv:2610.14162) på 6x6-sudoku, med FSQ-kvantiserer der round() trenes
med STE eller RFS (Rotated Fourier Surrogate, arXiv:2612.00568). Kjøres på CPU.

  python ncm_sudoku.py data
  python ncm_sudoku.py tok   --amp 0      --seed 0 --minutes 12      # STE
  python ncm_sudoku.py tok   --amp 0.184  --seed 0 --minutes 12      # RFS
  python ncm_sudoku.py gen   --tok tok_A0.184_s0 --minutes 30        # NCM-generator (K=5 steg)
  python ncm_sudoku.py ar    --minutes 30                            # autoregressiv baseline (36 steg)
  python ncm_sudoku.py flat  --minutes 30                            # én-stegs parallell baseline
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.environ.get("NCM_OUT", "/mnt/HC_Volume_106406885/modell2/ncm")
N = 6                      # 6x6, bokser 2x3
L = N * N
LEVELS = (1, 2, 6, 12, 36)  # 1 kode, 2 halvdeler, 6 rader, 12 halvrader (=boksrader), 36 celler
FSQ = (5, 5, 5)             # 125 koder per posisjon
D = 128
torch.set_num_threads(2)
DEV = os.environ.get("NCM_DEVICE", "cpu")  # "cuda" på Modal-GPU; data-pipelinen kjører alltid på CPU


# ----------------------------------------------------------------------------- data
def gen_solution(rng):
    g = [0] * L

    def ok(i, v):
        r, c = divmod(i, N)
        if v in g[r * N:(r + 1) * N]:
            return False
        if any(g[rr * N + c] == v for rr in range(N)):
            return False
        br, bc = r // 2 * 2, c // 3 * 3
        return all(g[(br + a) * N + bc + b] != v for a in range(2) for b in range(3))

    def bt(i):
        if i == L:
            return True
        vals = list(range(1, N + 1))
        rng.shuffle(vals)
        for v in vals:
            if ok(i, v):
                g[i] = v
                if bt(i + 1):
                    return True
                g[i] = 0
        return False

    bt(0)
    return g


def valid(grid, puzzle=None):
    """grid: [36] ints 1..6. Gyldig sudoku (og konsistent med gitte tall)?"""
    G = np.asarray(grid).reshape(N, N)
    full = set(range(1, N + 1))
    for i in range(N):
        if set(G[i]) != full or set(G[:, i]) != full:
            return False
    for br in range(0, N, 2):
        for bc in range(0, N, 3):
            if set(G[br:br + 2, bc:bc + 3].ravel()) != full:
                return False
    if puzzle is not None:
        p = np.asarray(puzzle)
        if np.any((p > 0) & (p != np.asarray(grid))):
            return False
    return True


def cmd_data(a):
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(0)
    seen, sols = set(), []
    t0 = time.time()
    while len(sols) < a.n_train + a.n_test:
        s = tuple(gen_solution(rng))
        if s not in seen:
            seen.add(s)
            sols.append(s)
    sols = np.array(sols, dtype=np.int64)
    np.save(f"{OUT}/train.npy", sols[: a.n_train])
    test = sols[a.n_train:]
    r = np.random.default_rng(1)
    puzzles = {}
    for name, (lo, hi) in {"easy": (18, 20), "medium": (14, 16), "hard": (10, 12)}.items():
        P = test.copy()
        for i in range(len(P)):
            keep = r.choice(L, size=r.integers(lo, hi + 1), replace=False)
            m = np.zeros(L, bool)
            m[keep] = True
            P[i][~m] = 0
        puzzles[name] = P
    np.savez(f"{OUT}/test.npz", solutions=test, **puzzles)
    assert all(valid(s) for s in sols[:200])
    print(f"{len(sols)} unike løsninger på {time.time() - t0:.0f}s")


def make_puzzles(sol, rng, lo=10, hi=20):
    """Tilfeldige oppgaver fra løsninger: behold lo..hi celler, resten 0."""
    B = sol.size(0)
    k = torch.randint(lo, hi + 1, (B, 1), generator=rng)
    scores = torch.rand(B, L, generator=rng)
    thr = scores.sort(1).values.gather(1, k - 1)
    return torch.where(scores <= thr, sol, torch.zeros_like(sol))


def augment(sol, rng):
    """Sudoku-symmetrier: siffer-permutasjon (6!). Gir nesten uendelig variasjon."""
    B = sol.size(0)
    perm = torch.stack([torch.randperm(N, generator=rng) + 1 for _ in range(B)])
    perm = torch.cat([torch.zeros(B, 1, dtype=torch.long), perm], 1)
    return perm.gather(1, sol)


# ----------------------------------------------------------------------------- RFS / FSQ
class RoundRFS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c):
        xq = torch.round(x)
        ctx.c = c
        if c > 0:
            ctx.save_for_backward(x - xq)
        return xq

    @staticmethod
    def backward(ctx, g):
        if ctx.c == 0:
            return g, None
        (theta,) = ctx.saved_tensors
        k = ctx.c * torch.cos(math.pi * theta)
        return g * (1 - k) / (1 + k), None


def blocks(d, n, heads=4):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class Tokenizer(nn.Module):
    def __init__(self, A=0.0, d=D, n_layers=2, pool="attn"):
        super().__init__()
        self.c = math.sqrt(2) * math.pi * A
        self.pool = pool
        # Down_k: lærte spørringer (l_k per nivå) som attenderer over residualen. Snitt-pooling over en sudoku-rad
        # er nesten informasjonsløst (hver rad inneholder alle sifre), så de grove nivåene kollapser med "avg".
        self.qry = nn.ParameterList([nn.Parameter(torch.randn(l, d) * 0.02) for l in LEVELS])
        self.attn = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in LEVELS])
        self.pnorm = nn.ModuleList([nn.LayerNorm(d) for _ in LEVELS])
        # BatchNorm før FSQ: tvinger varians per kode-dimensjon over batchen. Uten dette driver de grove nivåene
        # mot en konstant, mettet verdi (std over batch ~0.001) og bærer ingen informasjon.
        self.qnorm = nn.ModuleList([nn.BatchNorm1d(len(FSQ), affine=False) for _ in LEVELS])
        self.emb = nn.Embedding(N + 1, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.enc, self.dec = blocks(d, n_layers), blocks(d, n_layers)
        self.down = nn.ModuleList([nn.Linear(d, len(FSQ)) for _ in LEVELS])
        self.up = nn.ModuleList([nn.Linear(len(FSQ), d) for _ in LEVELS])
        self.head = nn.Linear(d, N + 1)
        self.register_buffer("hw", torch.tensor([(l - 1) / 2 for l in FSQ]))
        self.register_buffer("radix", torch.tensor([int(np.prod(FSQ[i + 1:])) for i in range(len(FSQ))]))

    def quant(self, u, k=None):
        if k is not None and self.pool != "avg":
            B, l, c = u.shape
            u = self.qnorm[k](u.reshape(B * l, c)).reshape(B, l, c)
        zb = torch.tanh(u) * self.hw
        q = RoundRFS.apply(zb, self.c)
        idx = ((q.detach() + self.hw).long() * self.radix).sum(-1)
        return q / self.hw, idx

    def idx_to_q(self, idx):
        digits = (idx.unsqueeze(-1) // self.radix) % torch.tensor(FSQ, device=idx.device)
        return (digits.float() - self.hw) / self.hw

    def contrib(self, k, qn):
        e = self.up[k](qn)
        return F.interpolate(e.transpose(1, 2), size=L, mode="nearest").transpose(1, 2)

    def encode(self, x):
        z = self.enc(self.emb(x) + self.pos)
        zhat, zs, codes = torch.zeros_like(z), [], []
        for k, l in enumerate(LEVELS):
            avg = F.adaptive_avg_pool1d((z - zhat).transpose(1, 2), l).transpose(1, 2)
            if self.pool == "avg":
                u = avg
            else:
                # hybrid: snitt-pooling (bevarer identitetsveien på fine nivåer) + attention som lar grove
                # slotter hente informasjon fra hvilke som helst celler. (Ren attention kollapset: alle
                # spørringer er nesten like ved init og ser samme gjennomsnitt.)
                kv = self.pnorm[k](z - zhat) + self.pos
                q = self.pnorm[k](avg) + self.qry[k]
                u = avg + self.attn[k](q, kv, kv, need_weights=False)[0]
            qn, idx = self.quant(self.down[k](u), k)
            zhat = zhat + self.contrib(k, qn)
            zs.append(zhat)
            codes.append(idx)
        return z, zs, codes

    def zhat_from_codes(self, codes):
        """codes: liste av [B, l_k] for nivå 0..k-1 -> kumulativ rekonstruksjon [B, L, d]."""
        zhat = 0
        for k, idx in enumerate(codes):
            zhat = zhat + self.contrib(k, self.idx_to_q(idx))
        return zhat

    def decode(self, zhat):
        return self.head(self.dec(zhat + self.pos))


def cmd_tok(a):
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    train = torch.from_numpy(np.load(f"{OUT}/train.npy"))
    test = torch.from_numpy(np.load(f"{OUT}/test.npz")["solutions"]).to(DEV)
    m = Tokenizer(A=a.amp, pool=a.pool).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    name = f"tok_{a.pool}_A{a.amp}_{'allk' if a.allk else 'p' + str(a.pfull)}_s{a.seed}"
    t0, step, log = time.time(), 0, []
    while time.time() - t0 < a.minutes * 60:
        x = augment(train[torch.randint(len(train), (a.bs,), generator=rng)], rng).to(DEV)
        _, zs, _ = m.encode(x)
        # nested dropout: tilfeldig kutt-nivå (p=0.5 fullt hierarki)
        if a.allk:  # tap ved alle kutt-nivåer hvert steg -> grove nivåer får gradient hele tiden
            loss = sum(F.cross_entropy(m.decode(zk).reshape(-1, N + 1), x.reshape(-1)) for zk in zs) / len(zs)
        else:
            k = len(LEVELS) - 1 if torch.rand(1, generator=rng).item() < a.pfull else int(torch.randint(len(LEVELS), (1,), generator=rng))
            loss = F.cross_entropy(m.decode(zs[k]).reshape(-1, N + 1), x.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            log.append({"step": step, "loss": loss.item(), "min": (time.time() - t0) / 60})
            print(name, log[-1], flush=True)
    # BN-rekalibrering: løpende statistikk henger etter når trekkene endrer seg raskt -> beregn på nytt
    with torch.no_grad():
        for bn in m.qnorm:
            bn.reset_running_stats()
            bn.momentum = None  # kumulativt snitt
        m.train()
        for _ in range(50):
            m.encode(augment(train[torch.randint(len(train), (256,), generator=rng)], rng).to(DEV))
    res = {"name": name, "amp": a.amp, "pool": a.pool, "pfull": a.pfull, "seed": a.seed, "steps": step, "log": log, "levels": {}}
    m.eval()
    with torch.no_grad():
        _, zs, codes = m.encode(test)
        for k, l in enumerate(LEVELS):
            pred = m.decode(zs[k]).argmax(-1)
            usage = codes[k].unique().numel()
            res["levels"][str(l)] = {"cell_acc": (pred == test).float().mean().item(),
                                     "grid_exact": (pred == test).all(1).float().mean().item(),
                                     "codes_used": usage}
    print(json.dumps(res["levels"]), flush=True)
    torch.save(m.state_dict(), f"{OUT}/{name}.pt")
    json.dump(res, open(f"{OUT}/{name}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- NCM-generator
class NCMGen(nn.Module):
    """Prefix-LM: oppgave (36 tokens) + én blokk per nivå. Blokk k ser oppgaven og seg selv (blokk-diagonal),
    input = (kumulativ rekonstruksjon fra grovere nivåer, skalert til l_k) + nivå/posisjons-embedding."""

    def __init__(self, d=D, n_layers=4):
        super().__init__()
        self.pemb = nn.Embedding(N + 1, d)
        self.ppos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.zin = nn.Linear(D, d)
        self.lvl = nn.Parameter(torch.randn(len(LEVELS), d) * 0.02)
        self.bpos = nn.ParameterList([nn.Parameter(torch.randn(l, d) * 0.02) for l in LEVELS])
        self.tr = blocks(d, n_layers)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, int(np.prod(FSQ))) for _ in LEVELS])
        self.digit_head = nn.Linear(d, N + 1)  # brukes når siste nivå predikerer sifre direkte (--final digits)

    def block_input(self, k, zprev, B):
        l = LEVELS[k]
        h = self.lvl[k] + self.bpos[k]
        if zprev is not None:
            h = h + self.zin(F.adaptive_avg_pool1d(zprev.transpose(1, 2), l).transpose(1, 2))
        return h.expand(B, -1, -1) if h.dim() == 2 else h

    def forward(self, puzzle, ks, zprevs, digits=False):
        """Kjør oppgave + valgte nivåblokker i ett pass. Returnerer logits per blokk."""
        B = puzzle.size(0)
        hs = [self.pemb(puzzle) + self.ppos] + [self.block_input(k, zp, B) for k, zp in zip(ks, zprevs)]
        sizes = [L] + [LEVELS[k] for k in ks]
        S = sum(sizes)
        mask = torch.ones(S, S, dtype=torch.bool, device=puzzle.device)  # True = blokkert
        mask[:, :L] = False
        mask[:L, :] = True
        mask[:L, :L] = False
        o = L
        for s in sizes[1:]:
            mask[o:o + s, o:o + s] = False
            o += s
        h = self.norm(self.tr(torch.cat(hs, 1), mask=mask))
        out, o = [], L
        for k, s in zip(ks, sizes[1:]):
            head = self.digit_head if (digits and k == len(LEVELS) - 1) else self.heads[k]
            out.append(head(h[:, o:o + s]))
            o += s
        return out


def load_tok(name):
    meta = json.load(open(f"{OUT}/{name}.json"))
    t = Tokenizer(A=meta["amp"], pool=meta.get("pool", "avg"))
    t.load_state_dict(torch.load(f"{OUT}/{name}.pt", map_location="cpu"))
    t = t.to(DEV)
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


@torch.no_grad()
def ncm_sample(gen, tok, puzzle, final="codes"):
    codes = []
    K = len(LEVELS)
    for k in range(K if final == "codes" else K - 1):
        zprev = tok.zhat_from_codes(codes) if codes else None
        logits = gen(puzzle, [k], [zprev])[0]
        codes.append(logits.argmax(-1))
    if final == "codes":
        return tok.decode(tok.zhat_from_codes(codes)).argmax(-1)
    # grov skisse (nivå 1..K-1) -> fyll inn alle 36 sifre parallelt i ett steg
    h = gen(puzzle, [K - 1], [tok.zhat_from_codes(codes)], digits=True)[0]
    return h.argmax(-1)


def evaluate(solve_fn, name, extra):
    T = np.load(f"{OUT}/test.npz")
    res = {"name": name, **extra, "solve_rate": {}}
    for diff in ("easy", "medium", "hard"):
        P = torch.from_numpy(T[diff][: 500])
        preds = []
        for i in range(0, len(P), 100):
            preds.append(solve_fn(P[i:i + 100].to(DEV)).cpu())
        pred = torch.cat(preds).numpy()
        res["solve_rate"][diff] = float(np.mean([valid(g, p) for g, p in zip(pred, P.numpy())]))
        sol = T["solutions"][: len(P)]
        res.setdefault("cell_acc_vs_reference", {})[diff] = float((pred == sol).mean())
    print(name, json.dumps(res["solve_rate"]), "celle-acc", json.dumps(res["cell_acc_vs_reference"]), flush=True)
    json.dump(res, open(f"{OUT}/{name}.json", "w"), indent=1)
    return res


def train_loop(model, loss_fn, a, name):
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    t0, step, log = time.time(), 0, []
    total = a.minutes * 60
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        for g in opt.param_groups:  # warmup + cosinus over veggklokketid
            g["lr"] = a.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            log.append({"step": step, "loss": loss.item(), "min": (time.time() - t0) / 60})
            print(name, log[-1], flush=True)
    return step, log


def rule_project_log(logits, puzzle, iters=10):
    """Differensierbar Jaynes/MaxEnt-projeksjon (IPF i log-rom) på sudoku-reglene.
    logits: [B,36,N+1] -> log q: [B,36,N] (siffer 1..N). Hver celle én verdi, hvert siffer én gang per rad/kol/boks."""
    B = logits.size(0)
    lq = logits[..., 1:].log_softmax(-1)
    giv = (puzzle > 0)[..., None]
    lgiv = torch.where(F.one_hot((puzzle - 1).clamp(min=0), N).bool(), 0.0, -30.0)
    lq = torch.where(giv, lgiv, lq)
    for _ in range(iters):
        lq = lq - lq.logsumexp(-1, keepdim=True)
        g = lq.view(B, 6, 6, N)
        g = g - g.logsumexp(2, keepdim=True)  # rader
        g = g - g.logsumexp(1, keepdim=True)  # kolonner
        bx = g.view(B, 3, 2, 2, 3, N)
        bx = bx - bx.logsumexp((2, 4), keepdim=True)  # bokser 2x3
        lq = torch.where(giv, lgiv, bx.reshape(B, 36, N))
    return lq - lq.logsumexp(-1, keepdim=True)


def cmd_gen(a):
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    train = torch.from_numpy(np.load(f"{OUT}/train.npy"))
    tok = load_tok(a.tok)
    gen = NCMGen().to(DEV)
    K = len(LEVELS)
    pk = torch.linspace(0.7, 0.3, K)  # kode-korrupsjon per nivå (snitt 0.5), etiketter forblir rene

    def loss_fn():
        sol = augment(train[torch.randint(len(train), (a.bs,), generator=rng)], rng)
        puz = make_puzzles(sol, rng).to(DEV)
        sol = sol.to(DEV)
        with torch.no_grad():
            _, _, codes = tok.encode(sol)
            noisy = []
            for k, c in enumerate(codes):
                r = (torch.rand(c.shape, generator=rng) < pk[k] * a.corrupt).to(DEV)
                noisy.append(torch.where(r, torch.randint(int(np.prod(FSQ)), c.shape, generator=rng).to(DEV), c))
            zprevs = [None] + [tok.zhat_from_codes(noisy[:k]) for k in range(1, K)]
        outs = gen(puz, list(range(K)), zprevs, digits=(a.final == "digits"))
        targets = list(codes[:-1]) + [sol if a.final == "digits" else codes[-1]]
        # alpha=0: lik vekt per posisjon
        loss = sum(F.cross_entropy(o.reshape(-1, o.size(-1)), c.reshape(-1), reduction="sum")
                   for o, c in zip(outs, targets)) / (a.bs * sum(LEVELS))
        if a.rule_loss > 0 and a.final == "digits":  # tenk i regler også under trening
            lq = rule_project_log(outs[-1], puz)
            loss = loss + a.rule_loss * F.nll_loss(lq.reshape(-1, N), (sol - 1).reshape(-1), reduction="sum") / (a.bs * sum(LEVELS))
        return loss

    name = f"ncm_{a.final}_{a.tok}_s{a.seed}" + (f"_rule{a.rule_loss:g}" if a.rule_loss > 0 else "")
    steps, log = train_loop(gen, loss_fn, a, name)
    gen.eval()
    torch.save(gen.state_dict(), f"{OUT}/{name}.pt")
    evaluate(lambda P: ncm_sample(gen, tok, P, a.final), name, {"steps": steps, "log": log, "nfe": K, "tok": a.tok, "final": a.final})


# ----------------------------------------------------------------------------- baselines
class Seq(nn.Module):
    """Felles ryggrad for AR (prefix-LM + kausal løsning) og flat (ett parallelt steg)."""

    def __init__(self, d=D, n_layers=4):
        super().__init__()
        self.emb = nn.Embedding(N + 2, d)  # 0=blank, 1..6, 7=BOS
        self.pos = nn.Parameter(torch.randn(2 * L + 1, d) * 0.02)
        self.seg = nn.Parameter(torch.randn(2, d) * 0.02)
        self.tr = blocks(d, n_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N + 1)


def ar_forward(m, puz, sol_in):
    B = puz.size(0)
    x = torch.cat([puz, torch.full((B, 1), N + 1, device=puz.device), sol_in], 1)
    S = x.size(1)
    h = m.emb(x) + m.pos[:S]
    h = h + torch.cat([m.seg[0].expand(L + 1, -1), m.seg[1].expand(S - L - 1, -1)])
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=puz.device), 1)
    mask[:L + 1, :L + 1] = False  # oppgaven er toveis (prefix-LM)
    return m.head(m.norm(m.tr(h, mask=mask)))[:, L:]  # posisjon L (BOS) predikerer celle 0 osv.


def cmd_ar(a):
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    train = torch.from_numpy(np.load(f"{OUT}/train.npy"))
    m = Seq().to(DEV)

    def loss_fn():
        sol = augment(train[torch.randint(len(train), (a.bs,), generator=rng)], rng)
        puz = make_puzzles(sol, rng).to(DEV)
        sol = sol.to(DEV)
        logits = ar_forward(m, puz, sol[:, :-1])
        return F.cross_entropy(logits.reshape(-1, N + 1), sol.reshape(-1))

    @torch.no_grad()
    def solve(P):
        out = torch.zeros(P.size(0), 0, dtype=torch.long, device=P.device)
        for i in range(L):
            nxt = ar_forward(m, P, out)[:, i].argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], 1)
        return out

    name = f"ar_s{a.seed}"
    steps, log = train_loop(m, loss_fn, a, name)
    m.eval()
    torch.save(m.state_dict(), f"{OUT}/{name}.pt")
    evaluate(solve, name, {"steps": steps, "log": log, "nfe": L})


def cmd_flat(a):
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    train = torch.from_numpy(np.load(f"{OUT}/train.npy"))
    m = Seq().to(DEV)

    def fwd(puz):
        h = m.emb(puz) + m.pos[:L] + m.seg[0]
        return m.head(m.norm(m.tr(h)))

    def loss_fn():
        sol = augment(train[torch.randint(len(train), (a.bs,), generator=rng)], rng)
        puz = make_puzzles(sol, rng).to(DEV)
        sol = sol.to(DEV)
        return F.cross_entropy(fwd(puz).reshape(-1, N + 1), sol.reshape(-1))

    name = f"flat_s{a.seed}"
    steps, log = train_loop(m, loss_fn, a, name)
    m.eval()
    evaluate(lambda P: torch.no_grad()(fwd)(P).argmax(-1), name, {"steps": steps, "log": log, "nfe": 1})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--amp", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tok", default="")
    p.add_argument("--corrupt", type=float, default=1.0)
    p.add_argument("--pfull", type=float, default=0.5)
    p.add_argument("--pool", default="hybrid")
    p.add_argument("--allk", type=int, default=1)
    p.add_argument("--final", default="codes", choices=["codes", "digits"])
    p.add_argument("--rule-loss", type=float, default=0.0)
    p.add_argument("--n_train", type=int, default=100000)
    p.add_argument("--n_test", type=int, default=1000)
    a = p.parse_args()
    {"data": cmd_data, "tok": cmd_tok, "gen": cmd_gen, "ar": cmd_ar, "flat": cmd_flat}[a.cmd](a)
