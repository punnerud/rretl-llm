"""Reverserbar fysikksimulator med rRETL-residualer, koblet til Lean-bevisene i movement-lean.

Modell: N partikler på en ring (1D), heltallsposisjoner og -hastigheter (fastkomma), to masseslag.
Hvert tidssteg: (1) elastiske støt mellom naboer som nærmer seg (sjakkbrett-paring), (2) x += v.

Støtet er et rRETL-par:
  forward  : (u1, u2) -> (v1, v2) + residual (r1, r2), der v = floor(eksakt rasjonal), r = rest (0 <= r < m1+m2)
  inverse  : eksakte rasjonale hastigheter v + r/M; det elastiske støtet er sin egen invers (involusjon), så
             å bruke det igjen gir (u1, u2) eksakt.
Lean (movement-lean, Movement/Basic.lean): elastic_formulas (formlene), equal_masses_swap (like masser bytter
hastighet -> residual 0), energy_transfer_fraction (4 m1 m2 / (m1+m2)^2). Den eksakte rasjonale banen
sjekkes mot disse og mot bevaring av bevegelsesmengde og energi (antagelsene i ElasticCollision).

API for en AI (verktøy):
  sim.now()        -> tilstanden nå (posisjoner, hastigheter, energi per slag, siste støt)
  sim.step(n)      -> n steg frem (residualene logges)
  sim.rewind(n)    -> n steg tilbake, eksakt (bruker residualene)
  sim.at(t)        -> tilstanden ved tidspunkt t <= nå (spoler tilbake, leser, spoler frem igjen)

  .venv/bin/python rev_sim.py
"""
import json
import random
import time
from fractions import Fraction

SCALE = 1 << 20       # fastkomma for hastighet: 1.0 = 2^20
L = 1 << 30           # ringens lengde (heltall): snittavstand 2^24, en partikkel flytter ~2^20 per steg


# ---------- rRETL-paret for ett elastisk støt ----------
def collide(u1, u2, m1, m2):
    M = m1 + m2
    n1 = (m1 - m2) * u1 + 2 * m2 * u2
    n2 = (m2 - m1) * u2 + 2 * m1 * u1
    return n1 // M, n2 // M, (n1 % M, n2 % M)


def uncollide(v1, v2, res, m1, m2):
    M = m1 + m2
    e1, e2 = Fraction(v1 * M + res[0], M), Fraction(v2 * M + res[1], M)   # eksakte rasjonale hastigheter
    w1 = ((m1 - m2) * e1 + 2 * m2 * e2) / M                               # involusjon: samme støt igjen
    w2 = ((m2 - m1) * e2 + 2 * m1 * e1) / M
    assert w1.denominator == 1 and w2.denominator == 1
    return int(w1), int(w2)


def recover_remainder(v1, v2, m1, m2):
    """Resten trengs ikke lagres. Relativ hastighet snur eksakt (e1 - e2 = u2 - u1, et heltall), så begge
    hastighetene har samme brøkdel r/M. At u1 = 2P/M - e1 er et heltall gir kongruensen
    r ≡ M*v1 - 2*(m1*v1 + m2*v2)  (mod M), med én løsning i [0, M)."""
    M = m1 + m2
    return (M * v1 - 2 * (m1 * v1 + m2 * v2)) % M


def uncollide_minimal(v1, v2, m1, m2):
    r = recover_remainder(v1, v2, m1, m2)
    return uncollide(v1, v2, (r, r), m1, m2)


def lean_checks(n=20000, seed=0):
    """Sjekk implementasjonen mot Lean-teoremene, med eksakte rasjonale tall."""
    rng = random.Random(seed)
    rt = mom = en = form = swap = frac = 0
    for _ in range(n):
        m1, m2 = rng.randint(1, 50), rng.randint(1, 50)
        u1, u2 = rng.randint(-10 * SCALE, 10 * SCALE), rng.randint(-10 * SCALE, 10 * SCALE)
        v1, v2, r = collide(u1, u2, m1, m2)
        rt += uncollide(v1, v2, r, m1, m2) == (u1, u2) and uncollide_minimal(v1, v2, m1, m2) == (u1, u2) and r[0] == r[1]
        M = m1 + m2
        e1, e2 = Fraction(v1 * M + r[0], M), Fraction(v2 * M + r[1], M)
        mom += m1 * u1 + m2 * u2 == m1 * e1 + m2 * e2                                   # hp
        en += m1 * u1 ** 2 + m2 * u2 ** 2 == m1 * e1 ** 2 + m2 * e2 ** 2                # he
        form += e1 == Fraction((m1 - m2) * u1 + 2 * m2 * u2, M) and e2 == Fraction((m2 - m1) * u2 + 2 * m1 * u1, M)  # elastic_formulas
        a, b, rr = collide(u1, u2, m1, m1)
        swap += (a, b) == (u2, u1) and rr == (0, 0)                                     # equal_masses_swap, residual 0
        if u1:
            _, _, r0 = collide(u1, 0, m1, m2)
            e2_0 = Fraction(collide(u1, 0, m1, m2)[1] * M + r0[1], M)
            frac += Fraction(m2) * e2_0 ** 2 / (m1 * u1 ** 2) == Fraction(4 * m1 * m2, M ** 2)   # energy_transfer_fraction
    return {"støt": n, "eksakt rundtur (også med utregnet rest, r1 = r2)": rt, "bevegelsesmengde bevart (eksakt)": mom, "energi bevart (eksakt)": en,
            "elastic_formulas": form, "equal_masses_swap (residual 0)": swap, "energy_transfer_fraction": frac}


# ---------- simulatoren ----------
class Sim:
    def __init__(self, n=64, masses=(1, 4), speed=1.0, seed=0, dmin=None, heavy_speed=0.25):
        rng = random.Random(seed)
        self.n = n
        self.m = [masses[i % 2] for i in range(n)]
        self.x = sorted(rng.randrange(L) for _ in range(n))
        # ulike startenergier: lette 0.5*1*1^2 = 0.5, tunge 0.5*4*0.25^2 = 0.125 -> energi skal flyte fra lett til tung
        self.v = [int(rng.choice([-1, 1]) * SCALE * (speed if self.m[i] == masses[0] else heavy_speed)) for i in range(n)]
        self.dmin = dmin or 64 * SCALE
        self.t = 0
        self.log = []       # full residual per steg: liste av (i, j, r) for støtene i steget
        self.bits = []      # minimal residual per steg: 1 bit per tvetydig par (kunne ha støtt eller ikke)
        self.n_coll = 0

    def _gap(self, i, j):
        return (self.x[j] - self.x[i]) % L

    def _step1(self):
        par = self.t % 2
        events = []
        for i in range(par, self.n - (1 - par) * 0, 2):
            j = (i + 1) % self.n
            if i == j or (par == 1 and i == self.n - 1 and self.n % 2 == 0 and False):
                continue
            rel = self.v[i] - self.v[j]
            if rel > 0 and self._gap(i, j) - 2 * rel < self.dmin:     # nærmer seg og vil komme innenfor dmin
                v1, v2, r = collide(self.v[i], self.v[j], self.m[i], self.m[j])
                self.v[i], self.v[j] = v1, v2
                events.append((i, j, r))
        # minimal residual: for hvert par som ETTER steget ser tvetydig ut, lagre om det faktisk støtte
        hit = {(i, j) for i, j, _ in events}
        bits = []
        for i in range(par, self.n, 2):
            j = (i + 1) % self.n
            if self._ambiguous(i, j):
                bits.append((i, j) in hit)
        for k in range(self.n):
            self.x[k] = (self.x[k] + self.v[k]) % L
        self.log.append(events)
        self.bits.append(bits)
        self.n_coll += len(events)
        self.t += 1

    def _ambiguous(self, i, j):
        """Etter et mulig støt (før strømming): fjerner seg fra hverandre og nær nok til at et støt kan ha skjedd."""
        rel = self.v[i] - self.v[j]
        return rel < 0 and self._gap(i, j) + 2 * rel < self.dmin

    def _unstep1_minimal(self):
        """Tilbake ett steg med bare den minimale residualen (bitene), uten rester og uten støtliste."""
        bits = self.bits.pop(); self.log.pop()
        for k in range(self.n):
            self.x[k] = (self.x[k] - self.v[k]) % L
        self.t -= 1
        par = self.t % 2; b = iter(bits)
        for i in range(par, self.n, 2):
            j = (i + 1) % self.n
            if self._ambiguous(i, j) and next(b, False):
                self.v[i], self.v[j] = uncollide_minimal(self.v[i], self.v[j], self.m[i], self.m[j])
                self.n_coll -= 1

    def _unstep1(self):
        self.bits.pop()
        events = self.log.pop()
        for k in range(self.n):
            self.x[k] = (self.x[k] - self.v[k]) % L
        for i, j, r in reversed(events):
            self.v[i], self.v[j] = uncollide(self.v[i], self.v[j], r, self.m[i], self.m[j])
        self.n_coll -= len(events)
        self.t -= 1

    # --- API ---
    def step(self, n=1):
        for _ in range(n):
            self._step1()
        return self.now()

    def rewind(self, n=1):
        n = min(n, self.t)
        for _ in range(n):
            self._unstep1()
        return self.now()

    def now(self):
        E = {}
        for m, v in zip(self.m, self.v):
            E.setdefault(m, []).append(0.5 * m * (v / SCALE) ** 2)
        last = self.log[-1] if self.log else []
        return {"t": self.t, "x": list(self.x), "v": list(self.v),
                "mean_energy_per_mass": {m: sum(e) / len(e) for m, e in E.items()},
                "momentum": sum(m * v for m, v in zip(self.m, self.v)) / SCALE,
                "last_collisions": [(i, j) for i, j, _ in last], "collisions_total": self.n_coll}

    def rewind_minimal(self, n=1):
        for _ in range(min(n, self.t)):
            self._unstep1_minimal()
        return self.now()

    def at(self, t):
        assert 0 <= t <= self.t
        k = self.t - t
        saved = self.log[-k:] if k else []
        self.rewind(k)
        s = self.now()
        self.step(k)              # deterministisk: samme baner og samme residualer igjen
        assert not k or self.log[-k:] == saved
        return s

    def residual_bits(self):
        """(bit for restene, bit for hvilke par som støtte). Restene er det som går tapt ved avrunding."""
        import math
        rem = sum(2 * math.log2(self.m[i] + self.m[j]) for ev in self.log for i, j, r in ev)
        which = sum(math.log2(self.n / 2 + 1) * max(1, len(ev)) for ev in self.log)
        minimal = sum(len(b) for b in self.bits)
        return rem, which, minimal


def rewind_without_remainders(sim, k, guess="mid"):
    """Spol k steg tilbake fra nå med den eksakte inversen og kjente støtpar, men UTEN restene (gjettet).
    Måler hva restene (residualen) er verdt. Endrer ikke sim."""
    x, v = list(sim.x), list(sim.v)
    for events in reversed(sim.log[-k:]):
        for q in range(sim.n):
            x[q] = (x[q] - v[q]) % L
        for i, j, _ in reversed(events):
            m1, m2 = sim.m[i], sim.m[j]; M = m1 + m2
            g = M // 2 if guess == "mid" else 0
            e1, e2 = Fraction(v[i] * M + g, M), Fraction(v[j] * M + g, M)
            w1 = ((m1 - m2) * e1 + 2 * m2 * e2) / M; w2 = ((m2 - m1) * e2 + 2 * m1 * e1) / M
            v[i], v[j] = round(w1), round(w2)
    return x, v


def main():
    t0 = time.time()
    print("Lean-sjekker (eksakt rasjonalt):", json.dumps(lean_checks(), ensure_ascii=False))

    params = dict(n=64, masses=(1, 4), speed=1.0, seed=0)
    sim = Sim(**params)
    x0, v0 = list(sim.x), list(sim.v)
    T = 20000
    e_start = sim.now()["mean_energy_per_mass"]
    sim.step(T)
    s_now = sim.now()
    print(f"\n{T} steg, {s_now['collisions_total']} støt. Snittenergi per masseslag: start {e_start} -> nå "
          f"{ {m: round(e, 4) for m, e in s_now['mean_energy_per_mass'].items()} }")
    rem, which, minimal = sim.residual_bits()
    print(f"residual, full logg: rester {rem / 8 / 1024:.1f} KiB + hvilke par {which / 8 / 1024:.1f} KiB | "
          f"minimal residual: {minimal} bit = {minimal / 8 / 1024:.2f} KiB ({minimal / s_now['collisions_total']:.2f} bit per støt, "
          f"{minimal / T:.3f} bit per steg)")

    # AI-spørsmål: hva var tilstanden for k steg siden? Eksakt via residualer vs. uten residualer (snu hastighetene).
    print("\ntilbakeregning fra «nå» (AI-en har now() og eventuelt residualen):")
    import copy
    for k in (1, 10, 100, 1000, 5000, 20000):
        exact = sim.at(T - k)
        mini = copy.deepcopy(sim); mini.rewind_minimal(k)
        none = copy.deepcopy(sim); none.bits = [[False] * len(b) for b in none.bits]; none.rewind_minimal(k)
        bad = lambda s_: sum(a != b for a, b in zip(s_.v, exact["v"])) + sum(a != b for a, b in zip(s_.x, exact["x"]))
        print(f"  {k:5d} steg tilbake: full residual 0 feil | minimal residual ({sum(map(len, sim.bits[-k:]))} bit) "
              f"{bad(mini)} feil | ingen residual {bad(none)}/{2 * sim.n} posisjoner+hastigheter feil")
    sim.rewind(T)
    print(f"\nspolt helt tilbake til t=0 med full logg: posisjoner like {sim.x == x0}, hastigheter like {sim.v == v0}")
    sim.step(T)
    sim.rewind_minimal(T)
    print(f"spolt helt tilbake til t=0 med bare minimal residual (uten rester, uten støtliste): "
          f"posisjoner like {sim.x == x0}, hastigheter like {sim.v == v0}")
    sim2 = Sim(**params); sim2.step(T)
    sim2.bits = [[False] * len(b) for b in sim2.bits]   # uten noen residual: anta at ingen tvetydige par støtte
    sim2.rewind_minimal(T)
    print(f"uten residual i det hele tatt (gjetter «ikke støt» i tvetydige tilfeller): hastigheter like {sim2.v == v0}, "
          f"{sum(a != b for a, b in zip(sim2.v, v0))}/{sim2.n} feil")

    # data for AI-tester: spørsmål med fasit fra simulatoren
    rng = random.Random(1)
    sim.step(T)
    qs = []
    for _ in range(200):
        k = rng.choice([10, 100, 1000, 5000]); i = rng.randrange(sim.n)
        past = sim.at(T - k)
        qs.append({"question": f"Particle {i} (mass {sim.m[i]}) has velocity {sim.v[i] / SCALE:.6f} now (t={T}). "
                               f"What was its velocity {k} steps ago?", "particle": i, "k": k,
                   "answer": past["v"][i] / SCALE, "now_state_t": T})
    path = "/mnt/HC_Volume_106406885/modell2/data/sim_questions.jsonl"
    with open(path, "w") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")
    print(f"\n200 spørsmål med fasit -> {path}   ({time.time() - t0:.0f}s CPU)")


if __name__ == "__main__":
    main()
