"""Generisk regel-løser: "tenk i regler" med Jaynes' minimum-kryss-entropi, uten problemspesifikk kode.

Problem = (variabler med domene K, liste av lineære tellebegrensninger over indikatorene [X_i = v]).
  Begrensning: sum_{(i,v) i S} [X_i = v]  (== | <= | >=)  b
Prior: sannsynligheter p[i, v] fra en hvilken som helst modell (nevralt nett, LLM, eller uniform).

Inferens (generisk):
  1. q = argmin KL(q || p) under alle begrensningene (I-projeksjon, Jaynes/MaxEnt). Løses med sykliske
     Bregman-projeksjoner (generalisert iterativ skalering, Darroch & Ratcliff 1972). Begrensningene deles
     automatisk i blokker med disjunkte støtter, så hver blokk oppdateres parallelt.
  2. Beslutt x = argmax q, verifiser alle begrensninger.
  3. Ved brudd: lås de sikreste variablene som ikke er i konflikt (nye evidens-begrensninger), spør
     modellen på nytt (valgfritt) og projiser igjen (beslutningstre via dekimering).
"""
from dataclasses import dataclass, field

import torch


@dataclass
class Problem:
    n: int  # antall variabler
    K: int  # domenestørrelse (verdier 0..K-1)
    cons: list = field(default_factory=list)  # (liste av (i, v), sense, b)

    def add(self, pairs, sense, b):
        self.cons.append((list(pairs), sense, float(b)))
        return self


def _blocks(cons, nK):
    """Grådig fargelegging: begrensninger med overlappende støtte havner i ulike blokker."""
    blocks = []  # (used_set, [indices])
    for ci, (pairs, _, _) in enumerate(cons):
        sup = {i * 0 + i for i in pairs}
        for used, members in blocks:
            if not (used & sup):
                used |= sup
                members.append(ci)
                break
        else:
            blocks.append((set(sup), [ci]))
    return [m for _, m in blocks]


class Compiled:
    def __init__(self, prob: Problem):
        self.prob = prob
        nK = prob.n * prob.K
        cons = [([i * prob.K + v for i, v in pairs], s, b) for pairs, s, b in prob.cons]
        # domene: hver variabel har nøyaktig én verdi (legges til automatisk)
        cons += [([i * prob.K + v for v in range(prob.K)], "==", 1.0) for i in range(prob.n)]
        self.cons = cons
        self.blocks = []
        for members in _blocks([(set(c[0]), c[1], c[2]) for c in cons], nK):
            L = max(len(cons[m][0]) for m in members)
            idx = torch.full((len(members), L), nK, dtype=torch.long)  # nK = dummy-plass (verdi 0)
            for r, m in enumerate(members):
                idx[r, : len(cons[m][0])] = torch.tensor(cons[m][0])
            b = torch.tensor([cons[m][2] for m in members])
            sense = [cons[m][1] for m in members]
            self.blocks.append((idx, b, torch.tensor([s == "==" for s in sense]), torch.tensor([s == "<=" for s in sense])))
        # for verifisering: tett matrise A (m x nK)
        self.A = torch.zeros(len(cons), nK)
        for r, (ix, _, _) in enumerate(cons):
            self.A[r, ix] = 1.0
        self.b = torch.tensor([c[2] for c in cons])
        self.sense = [c[1] for c in cons]

    def project(self, p, evidence=None, iters=50):
        """p: [B, n, K] prior. evidence: [B, n] med -1 = fri, ellers låst verdi. -> q: [B, n, K]."""
        B, n, K = p.shape
        q = p.clamp_min(1e-6).reshape(B, n * K)
        if evidence is not None:
            ev = torch.nn.functional.one_hot(evidence.clamp(min=0), K).float().reshape(B, n * K)
            lock = (evidence >= 0).repeat_interleave(K, 1)
            q = torch.where(lock, ev + 1e-9, q)
        q = torch.cat([q, torch.zeros(B, 1)], 1)  # dummy
        for _ in range(iters):
            for idx, b, eq, le in self.blocks:
                s = q[:, idx].sum(-1).clamp_min(1e-12)  # [B, m]
                f = b / s
                f = torch.where(eq, f, torch.where(le, f.clamp(max=1.0), f.clamp(min=1.0)))
                q = q.scatter(1, idx.reshape(1, -1).expand(B, -1),
                              (q[:, idx] * f[..., None]).reshape(B, -1))
                q[:, -1] = 0
        q = q[:, :-1].reshape(B, n, K)
        return q / q.sum(-1, keepdim=True)

    def violations(self, x):
        """x: [B, n] hard tilordning -> antall brutte begrensninger og per-variabel konflikttelling."""
        B = x.size(0)
        oh = torch.nn.functional.one_hot(x, self.prob.K).float().reshape(B, -1)
        lhs = oh @ self.A.T  # [B, m]
        bad = torch.zeros_like(lhs, dtype=torch.bool)
        for r, s in enumerate(self.sense):
            bad[:, r] = (lhs[:, r] != self.b[r]) if s == "==" else ((lhs[:, r] > self.b[r]) if s == "<=" else (lhs[:, r] < self.b[r]))
        # variabel i konflikt = dens valgte indikator inngår i en brutt begrensning
        per_var = ((bad.float() @ self.A) * oh).reshape(B, self.prob.n, self.prob.K).sum(-1)
        return bad.sum(-1), per_var

    def solve(self, prior_fn, evidence, rounds=4, per_round=None, iters=50):
        """Generisk løkke: prior (modell) -> MaxEnt-projeksjon -> beslutt -> verifiser -> lås sikreste -> gjenta.
        prior_fn(evidence) -> [B, n, K]."""
        per_round = per_round or max(1, self.prob.n // 6)
        ev = evidence.clone()
        q = self.project(prior_fn(ev), ev, iters)
        x = q.argmax(-1)
        for _ in range(rounds):
            nbad, conflict = self.violations(x)
            bad = nbad > 0
            if not bad.any():
                break
            conf = q.max(-1).values
            conf = torch.where((ev >= 0) | (conflict > 0), torch.full_like(conf, -1), conf)
            top = conf.topk(per_round, -1).indices
            ev2 = ev.clone()
            ev2.scatter_(1, top, x.gather(1, top))
            ev = torch.where(bad[:, None], ev2, ev)
            q2 = self.project(prior_fn(ev), ev, iters)
            x = torch.where(bad[:, None], q2.argmax(-1), x)
            q = torch.where(bad[:, None, None], q2, q)
        return x, self.violations(x)[0]


    def dead(self, ev):
        """Generisk forward checking for delvis tilordning ev [n] (-1 = fri): kan noen begrensning ikke lenger oppfylles?"""
        K = self.prob.K
        locked = torch.zeros(self.prob.n * K)
        free = (ev < 0).float().repeat_interleave(K)
        idx = torch.nonzero(ev >= 0).flatten()
        locked[idx * K + ev[idx]] = 1.0
        lo = self.A @ locked
        # maks mulig bidrag fra frie variabler: min(antall frie variabler i støtten, ...) ~ antall frie indikator-variabler,
        # men hver variabel bidrar maks 1 -> tell distinkte frie variabler i støtten
        hi = lo + (self.A * free).reshape(len(self.cons), self.prob.n, K).amax(-1).sum(-1)
        for r, s_ in enumerate(self.sense):
            if s_ in ("==", "<=") and lo[r] > self.b[r]:
                return True
            if s_ in ("==", ">=") and hi[r] < self.b[r]:
                return True
        return False

    def search(self, prior_fn, evidence, max_nodes=5000, iters=30):
        """Beslutningstre (probabilistisk DPLL) for én instans: MaxEnt-projeksjon gir verdi-/variabelrekkefølge,
        generisk forward checking beskjærer, tilbakesporing ved motsigelse. Returnerer (x | None, noder)."""
        nodes = 0
        stack = [evidence.clone()]
        while stack and nodes < max_nodes:
            ev = stack.pop()
            nodes += 1
            if self.dead(ev):
                continue
            q = self.project(prior_fn(ev[None]), ev[None], iters)[0]
            x = q.argmax(-1)
            if self.violations(x[None])[0].item() == 0:
                return x, nodes
            free = torch.nonzero(ev < 0).flatten()
            if len(free) == 0:
                continue
            ent = -(q[free] * q[free].clamp_min(1e-12).log()).sum(-1)
            var = free[ent.argmin()].item()  # mest bestemte variabel først
            order = q[var].argsort(descending=True).tolist()
            for v in reversed(order):  # stakk: mest sannsynlige verdi poppes først
                if q[var, v] < 1e-4:
                    continue
                child = ev.clone()
                child[var] = v
                stack.append(child)
        return None, nodes


# ------------------------------------------------------------------ problemer som ren data (ingen spesialkode i løseren)
def sudoku_problem(N=6, br=2, bc=3):
    P = Problem(N * N, N)
    cells = lambda pred: [r * N + c for r in range(N) for c in range(N) if pred(r, c)]
    groups = [cells(lambda r, c, i=i: r == i) for i in range(N)] + [cells(lambda r, c, i=i: c == i) for i in range(N)]
    groups += [cells(lambda r, c, i=i: (r // br) * (N // bc) + c // bc == i) for i in range(N)]
    for g in groups:
        for v in range(N):
            P.add([(i, v) for i in g], "==", 1)
    return P


def coloring_problem(edges, n, K):
    P = Problem(n, K)
    for a, b in edges:
        for v in range(K):
            P.add([(a, v), (b, v)], "<=", 1)
    return P


def queens_problem(N):
    """Variabel = rad, verdi = kolonne. Kolonner: nøyaktig én; diagonaler: maks én."""
    P = Problem(N, N)
    for c in range(N):
        P.add([(r, c) for r in range(N)], "==", 1)
    for d in range(-N + 1, N):
        P.add([(r, r + d) for r in range(N) if 0 <= r + d < N], "<=", 1)
        P.add([(r, d + N - 1 - r) for r in range(N) if 0 <= d + N - 1 - r < N], "<=", 1)
    return P
