"""Reverserbar 2D-støtsimulator med heltall (fortsettelse av rev_sim.py).

Partikler på en torus (2D), heltallsposisjoner og -hastigheter, masser 1 og 4. Støt skjer langs en av fire
heltallsretninger e ∈ {(1,0), (0,1), (1,1), (1,-1)}: den som ligger nærmest linjen mellom sentrene.
Langs e er støtet det vanlige 1D-støtet på projeksjonene p = u·e:
    u_i' = u_i + c_i e,  c_i = floor(2 m_j (p_j - p_i) / (M k)),  k = |e|^2 (1 eller 2).
For aksene (k = 1) er dette nøyaktig heltallsstøtet som er bevist injektivt i Lean (movement-lean, seksjon 13).
For diagonalene (k = 2) er ikke injektiviteten bevist; den testes her ved uttømmende søk etter forhistorier.

  .venv/bin/python rev_sim2d.py
"""
import random
import time
from fractions import Fraction

SCALE = 1 << 16
L = 1 << 26
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def collide2(ui, uj, mi, mj, e):
    k = e[0] * e[0] + e[1] * e[1]; M = mi + mj
    pi_, pj = ui[0] * e[0] + ui[1] * e[1], uj[0] * e[0] + uj[1] * e[1]
    ci, cj = (2 * mj * (pj - pi_)) // (M * k), (2 * mi * (pi_ - pj)) // (M * k)
    return (ui[0] + ci * e[0], ui[1] + ci * e[1]), (uj[0] + cj * e[0], uj[1] + cj * e[1])


def preimages2(vi, vj, mi, mj, e, window=None):
    """Alle heltallige forhistorier (u_i, u_j) som gir (v_i, v_j) ved støt langs e (uttømmende i et vindu)."""
    k = e[0] * e[0] + e[1] * e[1]; M = mi + mj
    window = window or 2 * (M * k + 2)
    out = []
    # u_i = v_i - c_i e, u_j = v_j - c_j e; c_i, c_j ligger nær de eksakte verdiene
    pi_, pj = vi[0] * e[0] + vi[1] * e[1], vj[0] * e[0] + vj[1] * e[1]
    D = pj - pi_
    ci0, cj0 = Fraction(-2 * mj * D, M * k) // 1, Fraction(2 * mi * D, M * k) // 1  # grovt anslag (fortegn snudd)
    for ci in range(int(ci0) - window, int(ci0) + window + 1):
        ui = (vi[0] - ci * e[0], vi[1] - ci * e[1])
        # bevegelsesmengde langs e: mi*ci + mj*cj ≈ 0  ->  cj nær -mi*ci/mj
        cjc = -mi * ci // mj
        for cj in range(cjc - window, cjc + window + 1):
            uj = (vj[0] - cj * e[0], vj[1] - cj * e[1])
            if collide2(ui, uj, mi, mj, e) == (vi, vj):
                out.append((ui, uj))
    return out


def exact_checks(n=3000, seed=0):
    """Eksakt rasjonalt (før avrunding): bevegelsesmengde (vektor) og energi bevart langs alle fire retninger."""
    rng = random.Random(seed); ok = 0
    for _ in range(n):
        mi, mj = rng.randint(1, 20), rng.randint(1, 20); e = rng.choice(DIRS); k = e[0] ** 2 + e[1] ** 2; M = mi + mj
        ui = (rng.randint(-99, 99), rng.randint(-99, 99)); uj = (rng.randint(-99, 99), rng.randint(-99, 99))
        pi_, pj = ui[0] * e[0] + ui[1] * e[1], uj[0] * e[0] + uj[1] * e[1]
        ci, cj = Fraction(2 * mj * (pj - pi_), M * k), Fraction(2 * mi * (pi_ - pj), M * k)
        vi = (ui[0] + ci * e[0], ui[1] + ci * e[1]); vj = (uj[0] + cj * e[0], uj[1] + cj * e[1])
        mom = all(mi * ui[a] + mj * uj[a] == mi * vi[a] + mj * vj[a] for a in (0, 1))
        en = mi * (ui[0] ** 2 + ui[1] ** 2) + mj * (uj[0] ** 2 + uj[1] ** 2) == mi * (vi[0] ** 2 + vi[1] ** 2) + mj * (vj[0] ** 2 + vj[1] ** 2)
        ok += mom and en
    return ok, n


class Sim2D:
    def __init__(self, n=32, masses=(1, 4), seed=0, dmin=None):
        rng = random.Random(seed)
        self.n = n; self.m = [masses[i % 2] for i in range(n)]
        self.x = [(rng.randrange(L), rng.randrange(L)) for _ in range(n)]
        # all energi i x-retning hos de lette, ingenting hos de tunge: skal fordele seg på slag og retninger
        self.v = [((rng.choice([-1, 1]) * SCALE if self.m[i] == masses[0] else 0), 0) for i in range(n)]
        self.dmin = dmin or L // 24
        self.t = 0; self.log = []; self.n_coll = 0

    def _sep(self, i, j):
        d = []
        for a in (0, 1):
            z = (self.x[j][a] - self.x[i][a]) % L
            d.append(z - L if z > L // 2 else z)
        return d

    def step(self, n=1):
        for _ in range(n):
            events = []
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    d = self._sep(i, j)
                    if abs(d[0]) > 2 * self.dmin or abs(d[1]) > 2 * self.dmin:
                        continue
                    e = max(DIRS, key=lambda e: abs(d[0] * e[0] + d[1] * e[1]) / (e[0] ** 2 + e[1] ** 2) ** 0.5)
                    proj = d[0] * e[0] + d[1] * e[1]
                    s = 1 if proj > 0 else -1
                    rel = ((self.v[i][0] - self.v[j][0]) * e[0] + (self.v[i][1] - self.v[j][1]) * e[1]) * s
                    dist = (d[0] ** 2 + d[1] ** 2) ** 0.5
                    if rel > 0 and dist - 2 * rel / (e[0] ** 2 + e[1] ** 2) ** 0.5 < self.dmin:
                        self.v[i], self.v[j] = collide2(self.v[i], self.v[j], self.m[i], self.m[j], e)
                        events.append((i, j, e))
            self.x = [((x + v[0]) % L, (y + v[1]) % L) for (x, y), v in zip(self.x, self.v)]
            self.log.append(events); self.n_coll += len(events); self.t += 1

    def rewind(self, n=1, recover=True):
        """Tilbake: flytt tilbake, og angre støtene i omvendt rekkefølge. Restene lagres ikke: forhistorien finnes ved søk."""
        bad = 0
        for _ in range(min(n, self.t)):
            events = self.log.pop()
            self.x = [((x - v[0]) % L, (y - v[1]) % L) for (x, y), v in zip(self.x, self.v)]
            for i, j, e in reversed(events):
                pre = preimages2(self.v[i], self.v[j], self.m[i], self.m[j], e)
                if len(pre) != 1:
                    bad += 1
                if pre:
                    self.v[i], self.v[j] = pre[0]
                self.n_coll -= 1
            self.t -= 1
        return bad

    def energies(self):
        out = {}
        for m, v in zip(self.m, self.v):
            for a, name in ((0, "x"), (1, "y")):
                out.setdefault((m, name), []).append(0.5 * m * (v[a] / SCALE) ** 2)
        return {f"m={m} {d}": round(sum(e) / len(e), 4) for (m, d), e in sorted(out.items())}


def main():
    t0 = time.time()
    ok, n = exact_checks()
    print(f"eksakt (rasjonalt, før avrunding): bevegelsesmengde og energi bevart i {ok}/{n} støt (alle fire retninger)")

    rng = random.Random(3)
    for e in DIRS:
        counts = {}
        for _ in range(300):
            mi, mj = rng.choice([(1, 4), (1, 1), (3, 7), (1, 10)])
            ui = (rng.randint(-SCALE, SCALE), rng.randint(-SCALE, SCALE)); uj = (rng.randint(-SCALE, SCALE), rng.randint(-SCALE, SCALE))
            vi, vj = collide2(ui, uj, mi, mj, e)
            c = len(preimages2(vi, vj, mi, mj, e)); counts[c] = counts.get(c, 0) + 1
        print(f"retning {e}: antall heltallige forhistorier per støt {counts}")

    sim = Sim2D()
    x0, v0 = list(sim.x), list(sim.v)
    print(f"\nstart: {sim.energies()}")
    T = 12000
    sim.step(T)
    print(f"etter {T} steg, {sim.n_coll} støt: {sim.energies()}")
    bad = sim.rewind(T)
    print(f"spolt tilbake {T} steg (residual: bare listen over støt, ingen rester): posisjoner like {sim.x == x0}, "
          f"hastigheter like {sim.v == v0}, tvetydige støt {bad}   ({time.time() - t0:.0f}s CPU)")


if __name__ == "__main__":
    main()
