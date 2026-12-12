"""Rett rå matte-generering lokalt (samme regler som eval2: siste \\boxed{} + math_verify; flertall av k)."""
import collections, glob, json, sys
from math_verify import parse, verify

def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7: j - 1] if d == 0 else None

def eq(a, b):
    try: return bool(verify(parse("$" + a + "$"), parse("$" + b + "$")))
    except Exception: return False

for tag in sys.argv[1:]:
    d = json.load(open(sorted(glob.glob(f"/mnt/HC_Volume_106406885/modell2/results/*_rawgen_math_{tag}.json"))[-1]))
    k, tasks, texts = d["k"], d["tasks"], d["texts"]
    st = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    for ti, t in enumerate(tasks):
        preds = [boxed(texts[ti * k + j].split("</think>")[-1]) for j in range(k)]
        oks = [p is not None and eq(t["gold"], p) for p in preds]
        clusters = []
        for p, ok in zip(preds, oks):
            if p is None: continue
            for c in clusters:
                if c[0] == p or eq(c[0], p): c[1] += 1; break
            else: clusters.append([p, 1, ok])
        a = st[t["task"]]
        a[0] += 1; a[1] += sum(oks) / k; a[2] += (max(clusters, key=lambda c: c[1])[2] if clusters else False); a[3] += any(oks)
        a[4] += sum(d["ntok"][ti * k + j] for j in range(k)) / k
    for task, (n, p1, v, pk, nt) in sorted(st.items()):
        print(f"{tag} {task:8s} pass@1 {p1/n:.3f}  flertall@{k} {v/n:.3f}  pass@{k} {pk/n:.3f}  snitt {nt/n:.0f} tok")
