"""physlib — fysikklover som rRETL-par. Lovene er DATA (likninger som tekst); motoren er generisk.

Hver lov er én likning, f.eks. "F = m * a". Motoren:
  - sjekker dimensjoner ved innlasting (feil dimensjon -> loven nektes),
  - løser numerisk for HVILKEN SOM HELST variabel (ingen håndskrevne inverser),
  - lager rRETL-par per (lov, eliminert variabel u):
        forward(tilstand)            -> (tilstand uten u, residual)
        residual = (gren, korreksjon): hvilken rot u var (f.eks. fortegn ved v**2) + flyttallsavviket
        revert(redusert, residual)   -> eksakt original tilstand (nekter hvis redusert er redigert)
        putback(redigert, residual)  -> u regnes om fra loven for de redigerte verdiene, samme gren
  - løser kjeder generisk: gjentatt «finn en lov med nøyaktig én ukjent, løs den» (som rulesolve),
  - validerer et svar UTEN fasit: sett svaret inn og sjekk at alle lovene i kjeden holder.

  python physlib.py            # selvtester + 2000 genererte oppgaver -> data/physics_rretl.jsonl
"""
import ast
import json
import math
import os
import random

# ----------------------------------------------------------------------------- enheter og dimensjoner
BASE = ("M", "L", "T", "I", "Th", "N")  # masse, lengde, tid, strøm, temperatur, stoffmengde


def dim(**k):
    return tuple(k.get(b, 0) for b in BASE)


UNITS = {
    "1": dim(), "kg": dim(M=1), "m": dim(L=1), "s": dim(T=1), "A": dim(I=1), "K": dim(Th=1), "mol": dim(N=1),
    "m/s": dim(L=1, T=-1), "m/s^2": dim(L=1, T=-2), "N": dim(M=1, L=1, T=-2), "J": dim(M=1, L=2, T=-2),
    "W": dim(M=1, L=2, T=-3), "C": dim(I=1, T=1), "V": dim(M=1, L=2, T=-3, I=-1), "Ohm": dim(M=1, L=2, T=-3, I=-2),
    "Pa": dim(M=1, L=-1, T=-2), "m^3": dim(L=3), "m^2": dim(L=2), "kg/m^3": dim(M=1, L=-3), "Hz": dim(T=-1),
    "kg*m/s": dim(M=1, L=1, T=-1), "N/m": dim(M=1, T=-2), "J/(kg*K)": dim(L=2, T=-2, Th=-1), "rad": dim(),
}

# symbol: (beskrivelse, enhet, (lo, hi) for generering og rotsøk)
VARS = {
    "F": ("the force", "N", (0.1, 1e4)), "m": ("the mass", "kg", (0.01, 1e3)), "a": ("the acceleration", "m/s^2", (0.01, 100)),
    "W": ("the weight", "N", (0.1, 1e4)), "K": ("the kinetic energy", "J", (0.01, 1e6)), "v": ("the final speed", "m/s", (0.01, 1e3)),
    "U": ("the potential energy", "J", (0.01, 1e6)), "h": ("the height", "m", (0.01, 1e3)), "p": ("the momentum", "kg*m/s", (0.01, 1e5)),
    "v0": ("the initial speed", "m/s", (0.01, 1e3)), "t": ("the time", "s", (0.01, 1e3)), "d": ("the distance", "m", (0.01, 1e5)),
    "Wk": ("the work done", "J", (0.01, 1e7)), "P": ("the power", "W", (0.01, 1e6)), "Vv": ("the voltage", "V", (0.01, 1e4)),
    "I": ("the current", "A", (0.001, 100)), "R": ("the resistance", "Ohm", (0.1, 1e5)), "Q": ("the charge", "C", (1e-6, 1e3)),
    "q1": ("the first charge", "C", (1e-9, 1e-3)), "q2": ("the second charge", "C", (1e-9, 1e-3)), "r": ("the separation", "m", (0.001, 1e3)),
    "m1": ("the first mass", "kg", (1, 1e25)), "m2": ("the second mass", "kg", (1, 1e25)),
    "pr": ("the pressure", "Pa", (1, 1e7)), "Vol": ("the volume", "m^3", (1e-6, 1e3)), "n": ("the amount of gas", "mol", (0.001, 1e3)),
    "Tk": ("the absolute temperature", "K", (1, 5000)), "rho": ("the density", "kg/m^3", (0.1, 2e4)),
    "Tp": ("the period", "s", (0.01, 1e3)), "Lp": ("the pendulum length", "m", (0.01, 100)), "f": ("the frequency", "Hz", (0.001, 1e6)),
    "cw": ("the wave speed", "m/s", (0.1, 1e8)), "lam": ("the wavelength", "m", (1e-6, 1e4)), "ac": ("the centripetal acceleration", "m/s^2", (0.01, 1e4)),
    "ks": ("the spring constant", "N/m", (0.1, 1e5)), "xs": ("the spring extension", "m", (0.001, 10)), "Es": ("the elastic energy", "J", (1e-4, 1e5)),
    "Ar": ("the area", "m^2", (1e-4, 1e3)), "Qh": ("the heat", "J", (0.1, 1e8)), "ch": ("the specific heat capacity", "J/(kg*K)", (100, 5000)),
    "dT": ("the temperature change", "K", (0.1, 500)),
}
CONST = {"g": (9.81, "m/s^2"), "ke": (8.9875517923e9, None), "G": (6.674e-11, None), "Rg": (8.314, None), "pi": (math.pi, "1")}
CONST_DIM = {"g": UNITS["m/s^2"], "ke": dim(M=1, L=3, T=-4, I=-2), "G": dim(M=-1, L=3, T=-2),
             "Rg": dim(M=1, L=2, T=-2, Th=-1, N=-1), "pi": dim()}

LAWS = {  # navn: likning — ALT fysikkinnhold ligger her, som data
    "newton2": "F = m * a", "weight": "W = m * g", "kinetic": "K = 0.5 * m * v**2", "potential": "U = m * g * h",
    "momentum": "p = m * v", "vel_acc": "v = v0 + a * t", "displacement": "d = v0 * t + 0.5 * a * t**2",
    "torricelli": "v**2 = v0**2 + 2 * a * d", "work": "Wk = F * d", "power": "P = Wk / t", "ohm": "Vv = I * R",
    "elec_power": "P = Vv * I", "charge": "Q = I * t", "coulomb": "F = ke * q1 * q2 / r**2", "gravity": "F = G * m1 * m2 / r**2",
    "ideal_gas": "pr * Vol = n * Rg * Tk", "density": "rho = m / Vol", "pendulum": "Tp = 2 * pi * sqrt(Lp / g)",
    "frequency": "f = 1 / Tp", "wave": "cw = f * lam", "centripetal": "ac = v**2 / r", "hooke": "F = ks * xs",
    "spring_energy": "Es = 0.5 * ks * xs**2", "pressure": "pr = F / Ar", "heat": "Qh = m * ch * dT",
}


# ----------------------------------------------------------------------------- uttrykk: eval og dimensjoner
def _ev(node, env):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return CONST[node.id][0] if node.id in CONST else env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_ev(node.operand, env)
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left, env), _ev(node.right, env)
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}[type(node.op)]()
    if isinstance(node, ast.Call) and node.func.id in ("sqrt", "sin", "cos"):
        x = _ev(node.args[0], env)
        return {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos}[node.func.id](x) if x >= 0 or node.func.id != "sqrt" else float("nan")
    raise ValueError(f"ikke tillatt i lov: {ast.dump(node)[:60]}")


def _dim(node):
    if isinstance(node, ast.Constant):
        return dim()
    if isinstance(node, ast.Name):
        return CONST_DIM[node.id] if node.id in CONST else UNITS[VARS[node.id][1]]
    if isinstance(node, ast.UnaryOp):
        return _dim(node.operand)
    if isinstance(node, ast.BinOp):
        a, b = _dim(node.left), _dim(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if a != b:
                raise ValueError(f"legger sammen ulike dimensjoner {a} og {b}")
            return a
        if isinstance(node.op, ast.Mult):
            return tuple(x + y for x, y in zip(a, b))
        if isinstance(node.op, ast.Div):
            return tuple(x - y for x, y in zip(a, b))
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            return tuple(x * node.right.value for x in a)
    if isinstance(node, ast.Call):
        a = _dim(node.args[0])
        if node.func.id == "sqrt":
            return tuple(x / 2 for x in a)
        if a != dim():
            raise ValueError("trig-argument må være dimensjonsløst")
        return dim()
    raise ValueError("ukjent node i dimensjonsanalyse")


class Law:
    def __init__(self, name, eq):
        lhs, rhs = eq.split("=")
        self.name, self.eq = name, eq
        self.lhs, self.rhs = ast.parse(lhs.strip(), mode="eval").body, ast.parse(rhs.strip(), mode="eval").body
        if _dim(self.lhs) != _dim(self.rhs):
            raise ValueError(f"{name}: dimensjonsfeil {_dim(self.lhs)} != {_dim(self.rhs)}")
        self.vars = sorted({n.id for side in (self.lhs, self.rhs) for n in ast.walk(side)
                            if isinstance(n, ast.Name) and n.id not in CONST and n.id not in ("sqrt", "sin", "cos")})

    def resid(self, env):
        l, r = _ev(self.lhs, env), _ev(self.rhs, env)
        return (l - r) / max(abs(l), abs(r), 1e-300)

    def roots(self, u, env, n=4000):
        """Alle røtter for variabel u i dens område: log-gitter, fortegnsskifte, bisection + Newton-polering."""
        lo, hi = VARS[u][2]
        lo, hi = lo / 100, hi * 100
        xs = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]

        def g(x):
            e = dict(env); e[u] = x
            try:
                return _ev(self.lhs, e) - _ev(self.rhs, e)
            except (ZeroDivisionError, OverflowError, ValueError):
                return float("nan")

        out, prev = [], (xs[0], g(xs[0]))
        for x in xs[1:]:
            gx = g(x)
            if prev[1] == 0:
                out.append(prev[0])
            elif not (math.isnan(gx) or math.isnan(prev[1])) and (gx > 0) != (prev[1] > 0):
                a, b, ga = prev[0], x, prev[1]
                for _ in range(200):
                    mid = 0.5 * (a + b); gm = g(mid)
                    if (gm > 0) == (ga > 0):
                        a, ga = mid, gm
                    else:
                        b = mid
                    if b - a <= 1e-15 * b:
                        break
                out.append(0.5 * (a + b))
            prev = (x, gx)
        return sorted(set(out))


LIB = {name: Law(name, eq) for name, eq in LAWS.items()}


# ----------------------------------------------------------------------------- rRETL-paret per (lov, u)
class Refused(Exception):
    pass


def forward(law, u, state):
    rs = law.roots(u, {k: v for k, v in state.items() if k != u})
    if not rs:
        raise Refused(f"{law.name}: ingen rot for {u}")
    branch = min(range(len(rs)), key=lambda i: abs(rs[i] - state[u]))
    if abs(rs[branch] - state[u]) > 1e-6 * abs(state[u]):
        raise Refused(f"{law.name}: tilstanden oppfyller ikke loven")
    reduced = {k: v for k, v in state.items() if k != u}
    return reduced, {"u": u, "branch": branch, "n_roots": len(rs), "corr": state[u] - rs[branch], "reduced": dict(reduced)}


def revert(law, reduced, res):
    if reduced != res["reduced"]:
        raise Refused("redusert tilstand er redigert — bruk putback")
    rs = law.roots(res["u"], reduced)
    return {**reduced, res["u"]: rs[res["branch"]] + res["corr"]}


def putback(law, edited, res):
    rs = law.roots(res["u"], edited)
    if not rs:
        raise Refused("redigeringen gir ingen løsning (utenfor lovens domene)")
    return {**edited, res["u"]: rs[min(res["branch"], len(rs) - 1)]}


# ----------------------------------------------------------------------------- generisk kjede-løser og validator
def solve(known, target, laws=None):
    """Propagering: bruk en lov med nøyaktig én ukjent til målet er kjent. Returnerer verdi og stegene."""
    laws = laws or list(LIB.values())
    env, steps = dict(known), []
    while target not in env:
        for L in laws:
            unk = [v for v in L.vars if v not in env]
            if len(unk) == 1 and L not in [s[0] for s in steps]:
                rs = L.roots(unk[0], env)
                if len(rs) == 1:
                    env[unk[0]] = rs[0]; steps.append((L, unk[0])); break
        else:
            return None, steps
    return env[target], steps


def validate(known, target, answer, steps, tol=2e-3):
    """Uten fasit: kjør stegene med svaret satt inn og sjekk at hver lov holder (relativ toleranse)."""
    env = dict(known)
    for L, u in steps[:-1]:
        env[u] = solve(env, u, [L])[0]
    env[target] = answer
    L, u = steps[-1]
    if u != target:
        return False
    return abs(L.resid(env)) <= tol


# ----------------------------------------------------------------------------- oppgavegenerator
def nice(lo, hi, rng):
    x = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return float(f"{x:.2g}")


def fmt(x):
    return f"{x:.4g}"


def make_problem(rng, max_steps=3):
    """Tilfeldig kjede fra data: hver ny lov deler nøyaktig én variabel (lenken) med kjeden så langt.
    Gitt = alle variabler unntatt målet og lenkene; lenkene og målet regnes ut av den generiske løseren."""
    for _ in range(500):
        chain = [rng.choice(list(LIB.values()))]
        vars_, links = set(chain[0].vars), []
        for _ in range(rng.randint(0, max_steps - 1)):
            nxt = [L for L in LIB.values() if L not in chain and len(set(L.vars) & vars_) == 1]
            if not nxt:
                break
            L = rng.choice(nxt)
            links.append((set(L.vars) & vars_).pop()); chain.append(L); vars_ |= set(L.vars)
        tcands = sorted(set(chain[-1].vars) - set(links) - (set().union(*[set(c.vars) for c in chain[:-1]]) if len(chain) > 1 else set()))
        if not tcands:
            continue
        target = rng.choice(tcands)
        given = {v: nice(*VARS[v][2], rng) for v in sorted(vars_ - {target} - set(links))}
        val, steps = solve(given, target, chain)
        if val is None or len(steps) != len(chain) or steps[-1][1] != target:
            continue
        env = dict(given)
        for L, u in steps:
            env[u] = solve(env, u, [L])[0]
        if any(not (VARS[u][2][0] / 1e3 <= env[u] <= VARS[u][2][1] * 1e3) for _, u in steps):
            continue
        cs = sorted({n.id for L in chain for side in (L.lhs, L.rhs) for n in ast.walk(side)
                     if isinstance(n, ast.Name) and n.id in CONST and n.id != "pi"})
        cs_txt = "".join(f" Use {c} = {CONST[c][0]:g}." for c in cs)
        parts = ", ".join(f"{VARS[k][0]} is {fmt(v)} {VARS[k][1]}" for k, v in given.items())
        q = f"In a physics problem, {parts}.{cs_txt} What is {VARS[target][0]} in {VARS[target][1]}?"
        return {"q": q, "given": given, "target": target, "answer": val, "unit": VARS[target][1],
                "laws": [L.name for L, _ in steps], "solve_order": [u for _, u in steps]}
    raise RuntimeError("fant ingen oppgave")


# ----------------------------------------------------------------------------- selvtester
def main():
    rng = random.Random(0)
    print(f"{len(LIB)} lover lastet, alle dimensjonskontrollert.")
    try:
        Law("bad", "F = m * v")
    except ValueError as e:
        print("feil lov nektes:", e)

    # 1) rRETL-rundtur: hver lov x hver variabel x tilfeldige gyldige tilstander
    tot = exact = no_corr_exact = multi = 0
    worst = 0.0
    for L in LIB.values():
        for u in L.vars:
            for _ in range(20):
                st = {v: nice(*VARS[v][2], rng) for v in L.vars if v != u}
                rs = L.roots(u, st)
                if not rs:
                    continue
                st[u] = rng.choice(rs)
                try:
                    red, res = forward(L, u, st)
                except Refused:
                    continue
                back = revert(L, red, res)
                tot += 1; exact += back == st; multi += res["n_roots"] > 1
                no_corr = L.roots(u, red)[res["branch"]]
                no_corr_exact += no_corr == st[u]
                worst = max(worst, abs(no_corr - st[u]) / abs(st[u]))
    print(f"rundtur: {exact}/{tot} bit-eksakte med residual | uten korreksjon {no_corr_exact}/{tot} "
          f"(verste rel. avvik {worst:.1e}) | {multi} tilstander trengte gren-residual (flere røtter)")

    # 2) putback: redigering bæres gjennom loven
    L = LIB["kinetic"]
    st = {"m": 2.0, "v": 3.0, "K": 9.0}
    red, res = forward(L, "K", st)
    print("putback: K=0.5*m*v^2, m 2->4 kg gir", putback(L, {**red, "m": 4.0}, res), "| revert:", revert(L, red, res))
    L = LIB["torricelli"]
    st = {"v0": 1.0, "a": 2.0, "d": 6.0}
    st["v"] = -L.roots("v", st)[0] if L.roots("v", st)[0] > 0 else L.roots("v", st)[0]
    rs = L.roots("v", {k: v for k, v in st.items() if k != "v"})
    print(f"gren-residual (v^2 = v0^2 + 2ad): røtter i domenet {[round(x, 3) for x in rs]}")

    # 3) oppgaver: generer, løs generisk, valider uten fasit, og sjekk at validatoren avviser gale svar
    probs, acc, rej = [], 0, {"x1.05": 0, "x1000": 0, "x0.5": 0, "+1": 0}
    for _ in range(2000):
        p = make_problem(rng)
        steps = [(LIB[n], u) for n, u in zip(p["laws"], p["solve_order"])]
        acc += validate(p["given"], p["target"], p["answer"], steps)
        for k, f in (("x1.05", lambda x: x * 1.05), ("x1000", lambda x: x * 1000), ("x0.5", lambda x: x * 0.5), ("+1", lambda x: x + 1)):
            rej[k] += not validate(p["given"], p["target"], f(p["answer"]), steps)
        probs.append(p)
    hist = {}
    for p in probs:
        hist[len(p["laws"])] = hist.get(len(p["laws"]), 0) + 1
    print(f"2000 oppgaver (antall lover i kjeden: {dict(sorted(hist.items()))}); validator godtar fasit {acc}/2000; "
          f"avviser gale svar: " + ", ".join(f"{k} {v}/2000" for k, v in rej.items()))
    for p in probs[:3]:
        print(" -", p["q"], "->", fmt(p["answer"]), p["unit"], p["laws"])
    out = "/mnt/HC_Volume_106406885/modell2/data/physics_rretl.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for p in probs:
            fh.write(json.dumps(p) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
