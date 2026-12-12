"""Bedre evaluering:
- én GPU-container genererer for alle suiter (modellen lastes én gang),
- budget forcing: avkuttede svar får "</think>\\n\\n```python\\n" og 1024 tokens til å skrive løsningen,
- kjøring av tester skjer i CPU-containere (GPU-en betales ikke mens tester kjører),
- valgbar GPU (h100 / l40s).

  modal run eval2.py --model /cache/ckpt/sft2 --tag sft2_bf4k --suites code,lcb --n-samples 4 --think 4096 --gpu h100
"""
import json
import os
import time

import modal

from sft import (RESULTS_DIR, chatml, eval_image, extract_code, load_code_tasks, load_lcb_tasks, load_math_tasks, run_io,
                 run_program, vol)

app = modal.App("eval2")
img = eval_image.add_local_python_source("sft")
FORCE = "\n\nOkay, I have thought about this enough. Let me write the final solution now.\n</think>\n\n```python\n"
FORCE_MATH = "\n\nOkay, I have thought about this enough.\n</think>\n\nThe final answer is $\\boxed{"
STOP = dict(stop_token_ids=[151645, 151643], stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])


def build_prompts(suites, n_samples):
    prompts, spans = [], {}
    for s in suites:
        ts = load_suite(s)
        spans[s] = (len(prompts), len(prompts) + len(ts) * n_samples)
        prompts += [chatml(t["q"]) for t in ts for _ in range(n_samples)]
    return prompts, spans


def _generate(model_path, suites, n_samples, think, answer, temperature=0.6):
    from vllm import LLM, SamplingParams

    vol.reload()
    prompts, spans = build_prompts(suites, n_samples)
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 1536, gpu_memory_utilization=0.92,
              seed=0, max_num_seqs=512)
    t_load = time.time() - t0
    outs = llm.generate(prompts, SamplingParams(temperature=temperature, top_p=0.95, max_tokens=think, **STOP))
    texts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
    if answer and forced:
        cont = []
        math_idx = set(range(*spans["math"])) if "math" in spans else set()
        for i in forced:
            if "</think>" not in texts[i]:
                texts[i] += FORCE_MATH if i in math_idx else FORCE
            cont.append(prompts[i] + texts[i])
        outs2 = llm.generate(cont, SamplingParams(temperature=temperature, top_p=0.95, max_tokens=answer, **STOP))
        for i, o in zip(forced, outs2):
            texts[i] += o.outputs[0].text
            ntok[i] += len(o.outputs[0].token_ids)
    return {"texts": texts, "ntok": ntok, "forced": forced, "spans": spans, "load_s": t_load, "gen_s": time.time() - t0 - t_load}


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3 * 3600)
def gen_h100(model_path, suites, n_samples, think, answer):
    return _generate(model_path, suites, n_samples, think, answer)


@app.function(image=img, volumes={"/cache": vol}, gpu="L40S", timeout=4 * 3600)
def gen_l40s(model_path, suites, n_samples, think, answer):
    return _generate(model_path, suites, n_samples, think, answer)


def load_suite(suite):
    if suite == "math":
        return load_math_tasks(n_gsm=300, n_mmlu=200)
    if suite == "lcbm":  # utvidet LCB medium: nyeste 150 stdin-oppgaver fra utgivelse 4-6 (mindre støy enn 26 oppgaver)
        ts = [t for t in load_lcb_tasks(files=("test4.jsonl", "test5.jsonl", "test6.jsonl")) if t["task"] == "lcb_medium"]
        return sorted(ts, key=lambda t: t["date"], reverse=True)[:150]
    return {"code": load_code_tasks, "lcb": load_lcb_tasks}[suite]()


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0)
        j += 1
    return s[i + 7: j - 1] if d == 0 else None


def grade_math(tasks, texts):
    import re

    from math_verify import parse, verify

    res = []
    for t, txt in zip(tasks, texts):  # math_verify bruker signal-timeouts -> hovedtråd
        pred = boxed(txt)
        if pred is None:
            res.append((False, False, None))
        elif t["task"] == "mmlupro_physics":
            m = re.search(r"[A-J]", pred)
            res.append((bool(m) and m.group(0) == t["gold"], False, pred))
        else:
            try:
                ok = bool(verify(parse("$" + t["gold"] + "$"), parse("$" + pred + "$")))
            except Exception:
                ok = False
            res.append((ok, False, pred))
    return res


@app.function(image=img, cpu=16, memory=16384, timeout=3 * 3600)
def grade(suite, texts, n_samples):
    from concurrent.futures import ThreadPoolExecutor

    tasks = [t for t in load_suite(suite) for _ in range(n_samples)]
    assert len(tasks) == len(texts)
    if suite == "math":
        t0 = time.time()
        res = grade_math(tasks, texts)
        return {"tasks": [{"task": t["task"], "q": t["q"][:400]} for t in tasks], "res": res, "grade_s": time.time() - t0}

    def one(i):
        t, txt = tasks[i], texts[i]
        code = extract_code(txt)
        if code is None:
            return False, False, None
        if suite.startswith("lcb"):
            return run_io(code, t["tests"]), run_io(code, t["public_tests"]), code
        if t["entry"] and f"def {t['entry']}" not in code:
            code = t["prompt"] + code
        ok = run_program("\n".join([t["imports"], code, "", t["test"]]))
        pub = run_program("\n".join([t["imports"], code, "", t["public"]]), timeout=10)
        return ok, pub, code

    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(one, range(len(tasks))))
    return {"tasks": [{"task": t["task"], "q": t["q"][:400]} for t in tasks], "res": res, "grade_s": time.time() - t0}


def aggregate(tasks, res, texts, ntok, forced_set, k):
    per, tree, rows = {}, {}, []
    for i, (t, (ok, pub, code)) in enumerate(zip(tasks, res)):
        d = per.setdefault(t["task"], {"n": 0, "correct": 0, "no_answer": 0, "trunc": 0, "gen_tokens": 0})
        d["n"] += 1; d["correct"] += bool(ok); d["no_answer"] += code is None
        d["trunc"] += i in forced_set; d["gen_tokens"] += ntok[i]
        rows.append({"task": t["task"], "q": t["q"], "pred": code if code else None, "ok": bool(ok),
                     "public_ok": bool(pub), "forced": i in forced_set, "out": texts[i][-1500:]})
    for d in per.values():
        d["acc"] = d["correct"] / d["n"]
        d["mean_gen_tokens"] = d.pop("gen_tokens") / d["n"]
    if k > 1:
        for s in range(0, len(tasks), k):
            oks = [bool(res[s + j][0]) for j in range(k)]
            pubs = [bool(res[s + j][1]) for j in range(k)]
            pick = next((j for j in range(k) if pubs[j]), 0)
            d = tree.setdefault(tasks[s]["task"], {"problems": 0, "pass_at_k": 0, "selected_correct": 0, "any_public_pass": 0})
            d["problems"] += 1; d["pass_at_k"] += any(oks); d["selected_correct"] += oks[pick]; d["any_public_pass"] += any(pubs)
        for d in tree.values():
            d.update({kk + "_rate": d[kk] / d["problems"] for kk in ("pass_at_k", "selected_correct", "any_public_pass")})
    return per, tree, rows


@app.local_entrypoint()
def main(model: str, tag: str, suites: str = "code,lcb", n_samples: int = 4, think: int = 4096, answer: int = 1024,
         gpu: str = "h100"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    g = {"h100": gen_h100, "l40s": gen_l40s}[gpu].remote(model, suites.split(","), n_samples, think, answer)
    spans = {k: tuple(v) for k, v in g["spans"].items()}
    n_prompts = len(g["texts"])
    gpu_h = (g["load_s"] + g["gen_s"]) / 3600
    print(f"generering: last {g['load_s']:.0f}s + gen {g['gen_s']:.0f}s, {sum(g['ntok']):,} tokens "
          f"({sum(g['ntok']) / g['gen_s']:,.0f} tok/s), forced {len(g['forced'])}, {gpu_h:.2f} GPU-timer", flush=True)
    calls = {s: grade.spawn(s, g["texts"][a:b], n_samples) for s, (a, b) in spans.items()}
    forced = set(g["forced"])
    for s, (a, b) in spans.items():
        gr = calls[s].get()
        per, tree, rows = aggregate(gr["tasks"], gr["res"], g["texts"][a:b], g["ntok"][a:b],
                                    {i - a for i in forced if a <= i < b}, n_samples)
        out = {"model": model, "suite": s, "n_samples": n_samples, "think": think, "answer": answer, "gpu": gpu,
               "per_task": per, "tree": tree, "rows": rows, "gen_s": g["gen_s"], "load_s": g["load_s"],
               "grade_s": gr["grade_s"], "gpu_hours": gpu_h * (b - a) / n_prompts}
        path = f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_eval_{s}_{tag}.json"
        json.dump(out, open(path, "w"), indent=1)
        for kname, d in sorted(per.items()):
            tr = tree.get(kname)
            extra = f" | tre-valgt {tr['selected_correct_rate']:.3f} pass@{n_samples} {tr['pass_at_k_rate']:.3f}" if tr else ""
            print(f"{tag} {kname}: pass@1 {d['acc']:.3f} (n={d['n']}, forced {d['trunc']}, snitt {d['mean_gen_tokens']:.0f} tok){extra}")
        print(f"  grading {gr['grade_s']:.0f}s (CPU) -> {path}")
