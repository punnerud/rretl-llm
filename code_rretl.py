"""code_rretl — kode <-> normalisert AST som et reversibelt rRETL-par (prototype).

  forward(kode)            -> (norm, residual)
      norm     = kanonisk kode: ast.unparse etter alfa-normalisering (egne navn -> f0, v0, ...),
                 uten kommentarer, docstrings beholdes, standard formatering
      residual = det forward kaster: navnekartet, originalteksten per toppnivå-setning og
                 «mellomrommene» mellom dem (kommentarer, blanke linjer)
  revert(norm, residual)   -> eksakt originalkode; NEKTER hvis norm er redigert
  putback(norm', residual) -> redigert kode: endringene beholdes, egne navn settes tilbake, og
                              toppnivå-setninger som er uendret får tilbake originalteksten byte for byte
                              (formatering og kommentarer inni dem). Endrede setninger skrives med ast.unparse.

Normaliseringen er verifisert per program: navnekartet er injektivt, kanoniske navn kolliderer ikke med
frie navn (builtins/importer/attributter røres ikke), og denormalize(normalize(AST)) == AST (ast.dump).
Program som ikke består verifiseringen blir nektet (som rRETL nekter verdier utenfor domenet).

  python code_rretl.py demo            # forward / edit / putback / revert på et lite eksempel
  python code_rretl.py eval            # rundtur + AST-flertall over v7-forslagene fra evalene
"""
import ast
import builtins
import copy
import glob
import json
import sys
from collections import Counter, defaultdict

RESULTS = "/mnt/HC_Volume_106406885/modell2/results"


class Refused(Exception):
    pass


# ----------------------------------------------------------------------------- alfa-normalisering
def bound_names(tree):
    """Navn programmet selv binder: def/class-navn, parametre, tilordnede variabler, løkke-/except-/with-mål."""
    funcs, other = [], []
    for node in walk_ordered(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            funcs.append(node.name)
        elif isinstance(node, ast.arg):
            other.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            other.append(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            other.append(node.name)
    imported = {(a.asname or a.name).split(".")[0] for n in ast.walk(tree)
                if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    seen, order = set(), []
    for kind, names in (("f", funcs), ("v", other)):
        for n in names:
            if n not in seen and n not in imported and not n.startswith("__"):
                seen.add(n); order.append((kind, n))
    return order


def walk_ordered(node):
    """Deterministisk DFS i kilderekkefølge (ast.walk er BFS og gir mindre stabil nummerering)."""
    yield node
    for child in ast.iter_child_nodes(node):
        yield from walk_ordered(child)


def all_identifiers(tree):
    ids = set()
    for n in ast.walk(tree):
        for f in ("id", "name", "arg", "attr", "asname"):
            v = getattr(n, f, None)
            if isinstance(v, str):
                ids.add(v)
        if isinstance(n, ast.keyword) and n.arg:
            ids.add(n.arg)
    return ids


class Renamer(ast.NodeTransformer):
    def __init__(self, mapping, user_funcs):
        self.m, self.user_funcs = mapping, user_funcs

    def visit_Name(self, node):
        node.id = self.m.get(node.id, node.id); return node

    def visit_arg(self, node):
        node.arg = self.m.get(node.arg, node.arg); self.generic_visit(node); return node

    def _def(self, node):
        node.name = self.m.get(node.name, node.name); self.generic_visit(node); return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _def

    def visit_ExceptHandler(self, node):
        if node.name:
            node.name = self.m.get(node.name, node.name)
        self.generic_visit(node); return node

    def visit_Call(self, node):
        # nøkkelord-argumenter til EGNE funksjoner må følge parameternavnene; til eksterne funksjoner aldri
        if isinstance(node.func, ast.Name) and node.func.id in self.user_funcs:
            for kw in node.keywords:
                if kw.arg:
                    kw.arg = self.m.get(kw.arg, kw.arg)
        self.generic_visit(node); return node


def normalize_tree(tree):
    order = bound_names(tree)
    used = all_identifiers(tree)
    fwd, i = {}, Counter()
    for kind, name in order:
        while f"{kind}{i[kind]}" in used:  # kanoniske navn må ikke kollidere med noe som finnes
            i[kind] += 1
        fwd[name] = f"{kind}{i[kind]}"; i[kind] += 1
    funcs = {n for k, n in order if k == "f"}
    t = Renamer(fwd, funcs).visit(copy.deepcopy(tree))
    return t, fwd


def denormalize_tree(tree, fwd):
    inv = {v: k for k, v in fwd.items()}
    return Renamer(inv, {fwd[n] for n in fwd if fwd[n].startswith("f")}).visit(copy.deepcopy(tree))


def verify_normalization(tree, ntree, fwd):
    if len(set(fwd.values())) != len(fwd):
        raise Refused("navnekartet er ikke injektivt")
    free = all_identifiers(tree) - set(fwd) - set(dir(builtins))
    clash = free & set(fwd.values())
    if clash:
        raise Refused(f"kanoniske navn kolliderer med frie navn: {sorted(clash)[:3]}")
    if ast.dump(denormalize_tree(ntree, fwd)) != ast.dump(tree):
        raise Refused("denormalize(normalize(AST)) != AST")


# ----------------------------------------------------------------------------- rRETL-paret
def forward(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise Refused(f"syntaksfeil: {e.msg}")
    ntree, fwd = normalize_tree(tree)
    verify_normalization(tree, ntree, fwd)
    lines = src.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    spans, gaps, prev = [], [], 0
    for st in tree.body:
        start = offs[st.lineno - 1] + len(lines[st.lineno - 1].encode("utf-8")[: st.col_offset].decode("utf-8", "ignore"))
        end = offs[st.end_lineno - 1] + len(lines[st.end_lineno - 1].encode("utf-8")[: st.end_col_offset].decode("utf-8", "ignore"))
        gaps.append(src[prev:start]); spans.append(src[start:end]); prev = end
    tail = src[prev:]
    norm = ast.unparse(ntree)
    residual = {"names": fwd, "source": src, "norm": norm, "gaps": gaps, "tail": tail,
                "stmts": [(ast.dump(nst), txt) for nst, txt in zip(ntree.body, spans)]}
    return norm, residual


def revert(norm, residual):
    if norm != residual["norm"]:
        raise Refused("norm er redigert — bruk putback (revert er bare for eksakt angring)")
    return residual["source"]


def putback(norm_edited, residual):
    ntree = ast.parse(norm_edited)
    orig = {}
    for i, (dump, txt) in enumerate(residual["stmts"]):
        orig.setdefault(dump, []).append(i)
    out, used = [], set()
    for k, nst in enumerate(ntree.body):
        d = ast.dump(nst)
        hit = next((i for i in orig.get(d, []) if i not in used), None)
        if hit is not None:  # uendret setning: originaltekst med kommentarer og formatering
            used.add(hit)
            out.append(residual["gaps"][hit] + residual["stmts"][hit][1])
        else:  # ny eller endret setning: unparse med originalnavn satt tilbake, ledende kommentarer fra samme plass
            mod = ast.Module(body=[denormalize_tree(nst, residual["names"])], type_ignores=[])
            free_gap = k < len(residual["gaps"]) and k not in used and residual["gaps"][k].strip()
            gap = residual["gaps"][k] if free_gap else ("\n\n" if out else "")
            if free_gap:
                used.add(k)
            out.append(gap + ast.unparse(mod))
    return "".join(out) + residual["tail"]


# ----------------------------------------------------------------------------- demo og eval
DEMO = '''import sys

# antall gode tall opp til n
def count_good(limit, base=2):
    total = 0          # teller
    p = 1
    while p <= limit:
        total += int((limit // p) ** 0.5)
        p *= base
    return total


def main():
    n = int(sys.stdin.readline())
    print(count_good(n, base=2))   # skriv svaret


main()
'''


def demo():
    norm, res = forward(DEMO)
    print("=== norm (det modellen ser/redigerer) ===\n" + norm)
    print("\n=== residual: navnekart ===", res["names"])
    assert revert(norm, res) == DEMO
    print("\nrevert(norm) == original: OK (byte for byte)")
    assert putback(norm, res) == DEMO
    print("putback(uendret norm) == original: OK")
    edited = norm.replace("v3 = 1", "v3 = 2", 1)  # «modellen» endrer startverdien i én funksjon
    print("\n=== putback etter redigering av f0 (p = 1 -> p = 2) ===")
    out = putback(edited, res)
    print(out)
    try:
        revert(edited, res)
    except Refused as e:
        print("revert(redigert) nektet:", e)


def cluster_key(code):
    try:
        return forward(code)[0]
    except Exception:
        return None


def evaluate():
    files = {"humaneval+/mbpp+": "*eval_code_sft7_all.json", "lcb (v6)": "*eval_lcb_sft7_all.json",
             "lcb medium (66)": "*_lcbm_v7_t4k.json"}
    stats = {}
    for label, pat in files.items():
        d = json.load(open(sorted(glob.glob(f"{RESULTS}/{pat}"))[-1]))
        k, rows = d["n_samples"], d["rows"]
        per = defaultdict(lambda: Counter())
        for s in range(0, len(rows), k):
            grp = rows[s:s + k]
            task = grp[0]["task"]
            codes = [r["pred"] for r in grp]
            # rundtur på alle komplette forslag (pred er kuttet til siste 800 tegn -> bare korte er komplette)
            for c in codes:
                if c is None or len(c) >= 800:
                    continue
                try:
                    norm, res = forward(c)
                    per[task]["rundtur_ok"] += revert(norm, res) == c and putback(norm, res) == c
                    per[task]["rundtur_n"] += 1
                except Refused:
                    per[task]["nektet"] += 1
            keys = [cluster_key(c) if c and len(c) < 800 else None for c in codes]
            per[task]["problems"] += 1
            per[task]["raw_distinct"] += len({c for c in codes if c})
            per[task]["norm_distinct"] += len({x for x in keys if x})
            oks = [r["ok"] for r in grp]; pubs = [r["public_ok"] for r in grp]
            per[task]["first"] += oks[0]
            pick = next((j for j in range(k) if pubs[j]), 0)
            per[task]["public_first"] += oks[pick]
            # AST-flertall: blant forslag som består offentlige tester (ellers alle), velg største norm-klynge
            cand = [j for j in range(k) if pubs[j]] or list(range(k))
            cnt = Counter(keys[j] for j in cand if keys[j])
            if cnt:
                best = cnt.most_common(1)[0][0]
                pick2 = next(j for j in cand if keys[j] == best)
            else:
                pick2 = cand[0]
            per[task]["public_ast_vote"] += oks[pick2]
        for task, c in per.items():
            n = c["problems"]
            stats[task] = {"problems": n, "rundtur_ok": f"{c['rundtur_ok']}/{c['rundtur_n']}", "nektet": c["nektet"],
                           "raw_distinct_per_problem": round(c["raw_distinct"] / n, 2),
                           "norm_distinct_per_problem": round(c["norm_distinct"] / n, 2),
                           "first": round(c["first"] / n, 3), "public_first": round(c["public_first"] / n, 3),
                           "public_ast_vote": round(c["public_ast_vote"] / n, 3)}
            print(f"{label:16s} {task:12s} {json.dumps(stats[task])}")
    json.dump(stats, open(f"{RESULTS}/code_rretl_eval.json", "w"), indent=1)


def vote(pattern="*_lcbm_v7_k16.json", trials=200):
    """k-skalering for valg-strategier: trekk k av n forslag per oppgave (tilfeldig, mange ganger)."""
    import random
    f = sorted(glob.glob(f"{RESULTS}/{pattern}"))[-1]
    d = json.load(open(f))
    n, rows = d["n_samples"], d["rows"]
    probs = []
    refused = 0
    for s in range(0, len(rows), n):
        grp = rows[s:s + n]
        keys = []
        for r in grp:
            k = cluster_key(r["pred"]) if r["pred"] else None
            refused += r["pred"] is not None and k is None
            keys.append(k)
        probs.append({"ok": [r["ok"] for r in grp], "pub": [r["public_ok"] for r in grp], "key": keys})
    print(f"{f.split('/')[-1]}: {len(probs)} oppgaver x {n} forslag, nektet/syntaksfeil {refused}")
    print(f"  ulike forslag per oppgave: rå {sum(len(set(r['pred'] for r in rows[i*n:(i+1)*n] if r['pred'])) for i in range(len(probs)))/len(probs):.2f}"
          f", normalisert AST {sum(len({x for x in p['key'] if x}) for p in probs)/len(probs):.2f}")
    rng = random.Random(0)
    out = {}
    for k in (1, 2, 4, 8, 16):
        if k > n:
            break
        acc = Counter()
        for _ in range(trials if k < n else 1):
            for p in probs:
                idx = rng.sample(range(n), k)
                ok = [p["ok"][j] for j in idx]; pub = [p["pub"][j] for j in idx]; key = [p["key"][j] for j in idx]
                acc["pass@1(første)"] += ok[0]
                acc[f"pass@k(orakel)"] += any(ok)
                pp = [j for j in range(k) if pub[j]]
                acc["offentlig-første"] += ok[pp[0] if pp else 0]
                cand = pp or list(range(k))
                cnt = Counter(key[j] for j in cand if key[j])
                pick = next(j for j in cand if key[j] == cnt.most_common(1)[0][0]) if cnt else cand[0]
                acc["offentlig+AST-flertall"] += ok[pick]
                cnt_all = Counter(x for x in key if x)
                pick2 = key.index(cnt_all.most_common(1)[0][0]) if cnt_all else 0
                acc["AST-flertall(uten tester)"] += ok[pick2]
        tot = len(probs) * (trials if k < n else 1)
        out[k] = {m: round(100 * v / tot, 1) for m, v in acc.items()}
        print(f"  k={k:2d}: " + "  ".join(f"{m} {v}" for m, v in out[k].items()))
    json.dump(out, open(f"{RESULTS}/code_rretl_vote_k{n}.json", "w"), indent=1)


if __name__ == "__main__":
    {"demo": demo, "eval": evaluate, "vote": vote}[sys.argv[1] if len(sys.argv) > 1 else "demo"](*sys.argv[2:])
