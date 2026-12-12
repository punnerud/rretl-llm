import json, glob, sys, collections
from math_verify import parse, verify
R = "/mnt/HC_Volume_106406885/modell2/results"
def same(a, b):
    try: return bool(verify(parse("$" + a + "$"), parse("$" + b + "$")))
    except Exception: return a.strip() == b.strip()
for tag in sys.argv[1:]:
    d = json.load(open(sorted(glob.glob(f"{R}/*_eval_math_{tag}.json"))[-1])); k = d["n_samples"]; rows = d["rows"]
    st = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, pass@1-sum, vote, pass@k
    for s in range(0, len(rows), k):
        grp = rows[s:s + k]; t = grp[0]["task"]
        preds = [r["pred"] for r in grp]
        clusters = []  # [representant, stemmer, ok]
        for r in grp:
            if r["pred"] is None: continue
            for c in clusters:
                if same(c[0], r["pred"]): c[1] += 1; break
            else: clusters.append([r["pred"], 1, r["ok"]])
        v = max(clusters, key=lambda c: c[1])[2] if clusters else False
        a = st[t]; a[0] += 1; a[1] += sum(r["ok"] for r in grp) / k; a[2] += v; a[3] += any(r["ok"] for r in grp)
    for t, (n, p1, v, pk) in sorted(st.items()):
        print(f"{tag} {t:16s} pass@1 {p1/n:.3f}  flertall@{k} {v/n:.3f}  pass@{k} {pk/n:.3f}")
