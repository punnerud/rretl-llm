"""Samler resultat-JSON fra ekstern disk til markdown-tabeller."""
import glob
import json
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "/mnt/HC_Volume_106406885/modell2/results"
out = []

out.append("## 1. RFS vs STE: QAD av Qwen3-0.6B-Base (FineWeb-Edu, 400 steg, 6.5M tokens)\n")
out.append("| Kjøring | WikiText-2 PPL (RTN → trent) | FineWeb val PPL (RTN → trent) | Lærer (bf16) |")
out.append("|---|---|---|---|")
for f in sorted(glob.glob(f"{R}/*_w[23]_*.json")):
    r = json.load(open(f))
    if "evals" not in r:
        continue
    e0, e1, t = r["evals"][0], r["evals"][-1], r["teacher"]
    out.append(f"| {r['cfg']['name']} | {e0['wikitext2_ppl']:.1f} → **{e1['wikitext2_ppl']:.2f}** | "
               f"{e0['fineweb_val_ppl']:.1f} → **{e1['fineweb_val_ppl']:.2f}** | {t['wikitext2_ppl']:.2f} / {t['fineweb_val_ppl']:.2f} |")

out.append("\n## 2. Evaluering (pass@1 snittet over n prøver, temp 0.6, maks 4096 tokens; tre = gren→offentlig test→velg)\n")
out.append("| Modell | Oppgave | n | pass@1 | tre-valgt@k | pass@k (orakel) | snitt tokens | avkuttet % |")
out.append("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{R}/*_eval_*.json")):
    name = os.path.basename(f).split("_eval_")[1][:-5]  # suite_tag
    r = json.load(open(f))
    k = r.get("n_samples", 1)
    for task, d in sorted(r["per_task"].items()):
        tr = r.get("tree", {}).get(task)
        sel = f"{tr['selected_correct_rate']:.3f}" if tr else "–"
        pk = f"{tr['pass_at_k_rate']:.3f}" if tr else "–"
        out.append(f"| {name} | {task} | {k} | **{d['acc']:.3f}** | {sel} | {pk} | {d['mean_gen_tokens']:.0f} | {100 * d['trunc'] / d['n']:.1f} |")

qad = [f for f in sorted(glob.glob(f"{R}/*_qad_*.json")) if "smoke" not in f]
if qad:
    out.append("\n## 3. QAD av kodemodellen (held-out KL mot bf16-lærer)\n")
    out.append("| Kjøring | KL ved RTN | KL etter trening |")
    out.append("|---|---|---|")
    for f in qad:
        r = json.load(open(f))
        out.append(f"| {r['cfg']['name']} | {r['held_kl'][0][1]:.4f} | {r['held_kl'][-1][1]:.4f} |")

tr = sorted(glob.glob(f"{R}/*_train_*.json"))
if tr:
    out.append("\n## Treningskjøringer\n")
    out.append("| Navn | init | data | steg | tokens | tok/s | siste loss | GPU-t |")
    out.append("|---|---|---|---|---|---|---|---|")
    for f in tr:
        r = json.load(open(f))
        c = r["cfg"]
        out.append(f"| {c['name']} | {c['init']} | {c.get('data', '/cache/sft')} | {r['steps_done']} | {r['tokens']:,} | "
                   f"{r['tok_per_s']:,.0f} | {r['log'][-1]['loss']:.3f} | {r.get('gpu_hours', 0):.2f} |")
print("\n".join(out))
