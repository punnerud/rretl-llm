"""Regler som kode: program-of-thought på GSM8K (300) og MATH-500, med kjøring og validering.

v7 skriver et Python-program som skriver ut svaret (eksakt aritmetikk når mulig). Programmet kjøres i en
CPU-container (tidsgrense), og svarene grupperes som like med math_verify.
Sammenlignes med de 4 tekst-svarene (CoT) fra v7-evalen på de samme oppgavene:
  CoT pass@1 / flertall@4, PoT pass@1 / flertall@4, kombinert flertall@8 (4 CoT + 4 PoT),
  og «enighet»: når flertallet fra program og tekst er like (uavhengig validering, rRETL-tanken) — hvor ofte og hvor presist.

  modal run pot.py
"""
import glob
import json
import time

import modal

from eval2 import FORCE
from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, extract_code, load_math_tasks, vol

app = modal.App("pot")
img = eval_image.add_local_python_source("sft", "eval2")
STOP = dict(stop_token_ids=[151645, 151643], stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])
POT_INSTR = ("\n\nSolve this problem by writing a Python program. Reason step by step, then give a program in a single "
             "```python code block that prints only the final answer. Use exact arithmetic (fractions.Fraction or sympy) "
             "when the answer is not an integer, and print it in simplest form.")


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def generate(model_path, qs, k, think=2048, answer=512):
    from vllm import LLM, SamplingParams

    vol.reload()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 2048, gpu_memory_utilization=0.92,
              seed=0, max_num_seqs=512)
    prompts = [chatml(q) for q in qs for _ in range(k)]
    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=think, **STOP))
    texts = [o.outputs[0].text for o in outs]
    forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
    if forced:
        cont = []
        for i in forced:
            if "</think>" not in texts[i]:
                texts[i] += FORCE
            cont.append(prompts[i] + texts[i])
        for i, o in zip(forced, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=answer, **STOP))):
            texts[i] += o.outputs[0].text
    return {"texts": texts, "secs": time.time() - t0, "forced": len(forced)}


@app.function(image=img, cpu=2, memory=8192, timeout=1800)
def prep():
    return [t for t in load_math_tasks(n_gsm=300, n_mmlu=0) if t["task"] in ("math500", "gsm8k")]


@app.function(image=img, cpu=16, memory=16384, timeout=2 * 3600)
def grade(tasks, pot_texts, cot_preds, k):
    import os
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    from math_verify import parse, verify

    def run(code):
        if code is None:
            return None
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.py")
            open(p, "w").write(code)
            try:
                r = subprocess.run(["python", p], capture_output=True, text=True, timeout=10, cwd=d)
            except subprocess.TimeoutExpired:
                return None
            lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
            return lines[-1].strip() if r.returncode == 0 and lines else None

    with ThreadPoolExecutor(16) as ex:
        pot = list(ex.map(run, [extract_code(t) for t in pot_texts]))

    def P(s, latex):
        if s is None:
            return None
        try:
            v = parse("$" + s + "$") if latex else (parse(s) or parse("$" + s + "$"))
            return v or None
        except Exception:
            return None

    def same(a, b):
        try:
            return bool(verify(a, b))
        except Exception:
            return False

    def vote(parsed):
        groups = []  # [rep, count, first_index]
        for i, a in enumerate(parsed):
            if a is None:
                continue
            for g in groups:
                if same(g[0], a):
                    g[1] += 1; break
            else:
                groups.append([a, 1, i])
        if not groups:
            return None
        return max(groups, key=lambda g: (g[1], -g[2]))[0]

    stats = {}
    for ti, t in enumerate(tasks):
        gold = P(t["gold"], True)
        cot = [P(x, True) for x in cot_preds[ti]]
        po = [P(x, False) for x in pot[ti * k:(ti + 1) * k]]
        ok = lambda a: a is not None and gold is not None and same(gold, a)
        st = stats.setdefault(t["task"], {k_: 0 for k_ in ("n", "cot_p1", "cot_maj", "pot_p1", "pot_maj", "pot_exec_fail",
                                                         "comb_maj", "enige", "enige_riktig", "uenige_cot_riktig", "uenige_pot_riktig")})
        st["n"] += 1
        st["cot_p1"] += ok(cot[0]); st["pot_p1"] += ok(po[0])
        st["pot_exec_fail"] += sum(x is None for x in pot[ti * k:(ti + 1) * k])
        cm, pm = vote(cot), vote(po)
        st["cot_maj"] += ok(cm); st["pot_maj"] += ok(pm)
        st["comb_maj"] += ok(vote(cot + po))
        if cm is not None and pm is not None and same(cm, pm):
            st["enige"] += 1; st["enige_riktig"] += ok(cm)
        else:
            st["uenige_cot_riktig"] += ok(cm); st["uenige_pot_riktig"] += ok(pm)
    return {"stats": stats, "pot_out": pot}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft7_m50", k: int = 4, pattern: str = "*eval_math_sft7_all.json"):
    tasks = prep.remote()
    d = json.load(open(sorted(glob.glob(f"{RESULTS_DIR}/{pattern}"))[-1]))
    kc = d["n_samples"]
    by_q = {}
    for s in range(0, len(d["rows"]), kc):
        grp = d["rows"][s:s + kc]
        by_q[grp[0]["q"].strip()[:300]] = [r["pred"] for r in grp]
    cot = [by_q.get(t["q"].strip()[:300], [None] * kc) for t in tasks]
    print(f"{len(tasks)} oppgaver; CoT-svar funnet for {sum(any(c) for c in cot)}", flush=True)
    qs = [t["q"].replace(SYSTEM_SUFFIX, "") + POT_INSTR for t in tasks]
    g = generate.remote(model, qs, k)
    print(f"generert på {g['secs']:.0f}s, avkuttet {g['forced']}", flush=True)
    r = grade.remote(tasks, g["texts"], cot, k)
    out = {}
    for task, st in r["stats"].items():
        n = st["n"]
        out[task] = {"n": n, **{k_: round(100 * v / n, 1) for k_, v in st.items() if k_ in ("cot_p1", "cot_maj", "pot_p1", "pot_maj", "comb_maj")},
                     "pot kjørefeil per forsøk %": round(100 * st["pot_exec_fail"] / (n * k), 1),
                     "enige (andel)": round(100 * st["enige"] / n, 1),
                     "presisjon når enige": round(100 * st["enige_riktig"] / max(1, st["enige"]), 1),
                     "uenige: CoT riktig / PoT riktig": f"{st['uenige_cot_riktig']} / {st['uenige_pot_riktig']} av {n - st['enige']}"}
        print(task, json.dumps(out[task], ensure_ascii=False))
    json.dump({"stats": out}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_pot.json", "w"), indent=1)
