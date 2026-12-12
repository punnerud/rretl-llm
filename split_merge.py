"""Split -> parallelle sub-LLM-er -> merge, med rRETL-tankegang og validering per delsvar.

Oppgaver: tre-formede fysikkoppgaver fra physlib. Mål-loven trenger 2-3 mellomverdier, hver fra en uavhengig lov.
  split  (forward): motoren bygger avhengighetsgrafen og deler den i bølger; residual = lenke-variabler + rekkefølge
  sub-LLM-er      : v7 løser alle deloppgaver i en bølge samtidig (batchet = parallelt på GPU)
  validering      : delsvaret settes inn i loven; avvik > 1 % -> nektet -> ny sampling (maks 3 nye forsøk)
  merge  (inverse): delsvarene settes inn i neste bølge; sluttsvaret valideres mot mål-loven
Sammenlignes med monolittisk løsning av hele oppgaven (pass@1 og flertall@4).
Forsinkelse ~ tokens langs kritisk vei: monolittisk = svarlengden; split = sum over bølger av lengste delsvar.

  modal run split_merge.py --n 200
"""
import json
import random
import re
import time

import modal

from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, vol

app = modal.App("split-merge")
img = eval_image.add_local_python_source("sft", "physlib")
FORCE_MATH = "\n\nOkay, I have thought about this enough.\n</think>\n\nThe final answer is $\\boxed{"
STOP = dict(stop_token_ids=[151645, 151643], stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])
TOL = 0.01


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7: j - 1] if depth == 0 else s[i + 7:]


def parse_num(s):
    if s is None:
        return None
    s = re.sub(r"\\(text|mathrm)\{[^}]*\}", "", s).replace("$", "").replace("\\,", "").replace(" ", "").replace(",", "")
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:\*10\^\{?(-?\d+)\}?|[eE]([+-]?\d+))?[a-zA-Z/^*\d\-{}\\()]*", s)
    if m:
        base = float(m.group(1)); e = m.group(2) or m.group(3)
        return base * 10 ** int(e) if e else base
    m = re.fullmatch(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}", s)
    return float(m.group(1)) / float(m.group(2)) if m else None


def close(a, b, tol=TOL):
    return a is not None and b is not None and abs(a - b) <= tol * max(abs(b), 1e-300)


def question(values, target):
    from physlib import CONST, VARS, fmt
    parts = ", ".join(f"{VARS[k][0]} is {fmt(v)} {VARS[k][1]}" for k, v in values.items())
    return f"In a physics problem, {parts}. What is {VARS[target][0]} in {VARS[target][1]}?"


def consts_txt(laws):
    import ast
    from physlib import CONST, LIB
    cs = sorted({n.id for L in laws for side in (LIB[L].lhs, LIB[L].rhs) for n in ast.walk(side)
                 if isinstance(n, ast.Name) and n.id in CONST and n.id != "pi"})
    return "".join(f" Use {c} = {CONST[c][0]:g}." for c in cs)


def make_tree_problem(rng, width):
    from physlib import LIB, VARS, nice
    laws = list(LIB.values())
    for _ in range(2000):
        T = rng.choice(laws); target = rng.choice(T.vars)
        others = [v for v in T.vars if v != target]
        if len(others) < width:
            continue
        derived = rng.sample(others, width)
        nodes, used_l, used_v, ok = [], {T.name}, set(T.vars), True
        for dv in derived:
            c = [L for L in laws if L.name not in used_l and dv in L.vars and not (set(L.vars) - {dv}) & used_v]
            if not c:
                ok = False; break
            L = rng.choice(c); used_l.add(L.name); used_v |= set(L.vars); nodes.append((L.name, dv))
        if not ok:
            continue
        given = {v: nice(*VARS[v][2], rng) for v in sorted(used_v - {target} - set(derived))}
        env, good = dict(given), True
        for name, u in nodes + [(T.name, target)]:
            rs = LIB[name].roots(u, env)
            if len(rs) != 1 or not (VARS[u][2][0] / 1e3 <= rs[0] <= VARS[u][2][1] * 1e3):
                good = False; break
            env[u] = rs[0]
        if not good:
            continue
        allL = [n for n, _ in nodes] + [T.name]
        return {"given": given, "target": target, "answer": env[target], "truth": env,
                "waves": [nodes, [(T.name, target)]], "q": question(given, target) + consts_txt(allL)}
    raise RuntimeError("ingen oppgave")


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def pipeline(model_path, probs, k_mono=4, max_retry=3, think=2048, answer=256):
    from physlib import LIB
    from vllm import LLM, SamplingParams

    vol.reload()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 2048, gpu_memory_utilization=0.92,
              seed=0, max_num_seqs=512)
    t0 = time.time()

    def gen(qs):
        prompts = [chatml(q + SYSTEM_SUFFIX) for q in qs]
        outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=think, **STOP))
        texts = [o.outputs[0].text for o in outs]; ntok = [len(o.outputs[0].token_ids) for o in outs]
        forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
        if forced:
            cont = []
            for i in forced:
                if "</think>" not in texts[i]:
                    texts[i] += FORCE_MATH
                cont.append(prompts[i] + texts[i])
            for i, o in zip(forced, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=answer, **STOP))):
                texts[i] += o.outputs[0].text; ntok[i] += len(o.outputs[0].token_ids)
        return [parse_num(boxed(t)) for t in texts], ntok

    # 1) monolittisk: hele oppgaven, k_mono svar
    mono_vals, mono_tok = gen([p["q"] for p in probs for _ in range(k_mono)])

    # 2) split: bølge for bølge, alle deloppgaver i en bølge batchet sammen; to varianter (uten/med validering)
    res = {}
    for variant, retries in (("split", 0), ("split+validering", max_retry)):
        env = [dict(p["given"]) for p in probs]
        crit = [0] * len(probs)
        calls = [0] * len(probs)
        refused = [0] * len(probs)
        for w in range(2):
            todo = [(pi, name, u) for pi, p in enumerate(probs) for name, u in p["waves"][w]]
            node_tok = {t: 0 for t in todo}
            pending = list(todo)
            for attempt in range(retries + 1):
                if not pending:
                    break
                qs = [question({v: env[pi][v] for v in LIB[name].vars if v != u}, u) + consts_txt([name])
                      for pi, name, u in pending]
                vals, ntok = gen(qs)
                nxt = []
                for (pi, name, u), v, nt in zip(pending, vals, ntok):
                    node_tok[(pi, name, u)] += nt; calls[pi] += 1
                    e = dict(env[pi]); e[u] = v if v is not None else float("nan")
                    try:
                        ok = v is not None and abs(LIB[name].resid(e)) <= TOL
                    except Exception:
                        ok = False
                    env[pi][u] = v if v is not None else float("nan")
                    if not ok and attempt < retries:
                        nxt.append((pi, name, u)); refused[pi] += 1
                pending = nxt
            for pi in range(len(probs)):
                crit[pi] += max([nt for (q, _, _), nt in node_tok.items() if q == pi] or [0])
        res[variant] = {"final": [e.get(p["target"]) for e, p in zip(env, probs)], "crit_tok": crit,
                        "calls": calls, "refused": refused}
    return {"mono_vals": mono_vals, "mono_tok": mono_tok, "split": res, "secs": time.time() - t0}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft7_m50", n: int = 200, k_mono: int = 4, seed: int = 0):
    rng = random.Random(seed)
    probs = [make_tree_problem(rng, width=rng.choice([2, 3])) for _ in range(n)]
    print(f"{n} tre-oppgaver, eksempel:\n  {probs[0]['q']}\n  bølger: {probs[0]['waves']}  svar {probs[0]['answer']:.4g}", flush=True)
    r = pipeline.remote(model, probs, k_mono)
    print(f"GPU {r['secs']:.0f}s ({r['secs'] / 3600:.2f} GPU-t)", flush=True)
    gold = [p["answer"] for p in probs]
    mv, mt = r["mono_vals"], r["mono_tok"]
    first = sum(close(mv[i * k_mono], g) for i, g in enumerate(gold)) / n
    maj = 0
    for i, g in enumerate(gold):
        vs = [v for v in mv[i * k_mono:(i + 1) * k_mono] if v is not None]
        if vs:
            best = max(vs, key=lambda a: sum(close(b, a) for b in vs))
            maj += close(best, g)
    out = {"monolittisk pass@1": round(100 * first, 1), "monolittisk flertall@4": round(100 * maj / n, 1),
           "monolittisk tokens (kritisk vei, snitt)": round(sum(mt[::k_mono]) / n)}
    for variant, d in r["split"].items():
        out[f"{variant}"] = round(100 * sum(close(f, g) for f, g in zip(d["final"], gold)) / n, 1)
        out[f"{variant} tokens (kritisk vei, snitt)"] = round(sum(d["crit_tok"]) / n)
        out[f"{variant} LLM-kall per oppgave"] = round(sum(d["calls"]) / n, 2)
        out[f"{variant} nektede delsvar per oppgave"] = round(sum(d["refused"]) / n, 2)
    for k, v in out.items():
        print(f"  {k}: {v}")
    json.dump({"stats": out, "n": n}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_split_merge.json", "w"), indent=1)
