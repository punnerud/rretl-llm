"""Rejection-sampling fine-tuning (RFT / ekspert-iterasjon) = "gren → verifiser → beskjær" gjort om til læring.

1. Modellen genererer k løsninger per KodCode-oppgave (subsets som ikke var med i SFT), med budget forcing.
2. Hver løsning kjøres mot KodCode sine pytest-enhetstester (CPU-containere).
3. Per oppgave beholdes korteste korrekte spor → nye SFT-data (on-policy, lærer modellen å bli ferdig).

  modal run rft.py::sample_entry --model /cache/ckpt/sft2 --n-problems 2000 --k 4 --gpu h100
  modal run sft.py::train_entry --name sft4 --init /cache/ckpt/sft2 --data /cache/rft1 --lr 1e-5 --epochs 1

Matte (domene 2): --math-problems M legger til M oppgaver fra MATH-train (lighteval) + GSM8K-train, verifisert med
math_verify mot fasit (\\boxed{}). MATH-500/GSM8K-test brukes kun til eval, så dette er rent.
  modal run rft.py::sample_entry --model /cache/ckpt/sft5_rft2 --n-problems 1500 --skip 5500 --math-problems 1500 ...
  modal run rft.py::check_entry --n 32 --math 32
"""
import json
import os
import time

import modal

from eval2 import FORCE, FORCE_MATH, STOP, boxed
from sft import BASE, MAXLEN, RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, extract_code, vol

app = modal.App("rft")
img = eval_image.pip_install("pytest==8.3.4").add_local_python_source("sft", "eval2")
SUBSETS = ("Algorithm", "Data_Structure", "Evol", "Apps")  # ikke brukt i SFT-blandingen (der: Prefill/Filter/Leetcode/Taco)


def load_problems(n, seed=1, skip=0):
    import ast
    import random

    from datasets import load_dataset

    ds = load_dataset("KodCode/KodCode-V1-SFT-R1", split="train", streaming=True)
    ds = ds.filter(lambda ex: ex["subset"] in SUBSETS and ex["style"] in ("instruct", "complete"))
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    out, seen = [], 0
    for ex in ds:
        seen += 1
        if seen <= skip:  # hopp over oppgaver brukt i tidligere runder (samme strømrekkefølge for samme seed)
            continue
        q = ex["question"].strip()
        if ex["style"] == "complete":
            conv = ex["conversations"]
            if isinstance(conv, str):
                conv = ast.literal_eval(conv)
            q = ("Complete the following Python function.\n\n```python\n" + conv[0]["value"].strip() + "\n```\n\n"
                 "Reason step by step, then give the complete function (with its signature and any imports) "
                 "in a single ```python code block.")
        else:
            q = q + "\n\nReason step by step, then give the complete Python function in a single ```python code block."
        out.append({"id": ex["question_id"], "subset": ex["subset"], "q": q, "test": ex["test"], "solution": ex["solution"]})
        if len(out) >= n:
            break
    random.Random(seed).shuffle(out)
    return out


def load_math_problems(n, seed=1, skip=0):
    """Halvparten MATH-train (nivå 3-5, fasit fra \\boxed i løsningen), halvparten GSM8K-train.
    skip = antall matteoppgaver brukt i tidligere runder (samme rekkefølge for samme seed), hoppes over."""
    import random

    from datasets import load_dataset

    rng = random.Random(seed)
    m = [ex for ex in load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train") if ex["level"] in ("Level 3", "Level 4", "Level 5")]
    g = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(m); rng.shuffle(g)
    out, m_skip, g_skip = [], skip - skip // 2, skip // 2
    for ex in m:
        gold = boxed(ex["solution"])
        if gold and m_skip > 0:
            m_skip -= 1
            continue
        if gold:
            out.append({"id": f"math-{len(out)}", "subset": "math_" + ex["type"], "q": ex["problem"] + SYSTEM_SUFFIX,
                        "gold": gold, "solution": ex["solution"], "test": None})
        if len(out) >= n - n // 2:
            break
    for i, ex in enumerate(g[g_skip: g_skip + n // 2]):
        out.append({"id": f"gsm-{i}", "subset": "gsm8k", "q": ex["question"] + SYSTEM_SUFFIX, "test": None,
                    "gold": ex["answer"].split("####")[-1].strip().replace(",", ""), "solution": ex["answer"]})
    rng.shuffle(out)
    return out


@app.function(image=img, cpu=4, memory=16384, timeout=3600)
def fetch_problems(n_problems, skip=0, n_math=0, math_skip=0):
    code = load_problems(n_problems, skip=skip) if n_problems else []
    return code + (load_math_problems(n_math, skip=math_skip) if n_math else [])


def _sample(model_path, probs, k, think, answer):
    from vllm import LLM, SamplingParams

    vol.reload()
    prompts = [chatml(p["q"]) for p in probs for _ in range(k)]
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 2048, gpu_memory_utilization=0.92,
              seed=1, max_num_seqs=512)
    t_load = time.time() - t0
    outs = llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95, max_tokens=think, **STOP))
    texts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
    if forced:
        cont = []
        for i in forced:
            if "</think>" not in texts[i]:
                texts[i] += FORCE_MATH if probs[i // k].get("gold") else FORCE
            cont.append(prompts[i] + texts[i])
        for i, o in zip(forced, llm.generate(cont, SamplingParams(temperature=0.8, top_p=0.95, max_tokens=answer, **STOP))):
            texts[i] += o.outputs[0].text
            ntok[i] += len(o.outputs[0].token_ids)
    return {"probs": probs, "texts": texts, "ntok": ntok, "forced": forced, "load_s": t_load, "gen_s": time.time() - t0 - t_load}


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3 * 3600)
def sample_h100(model_path, probs, k, think, answer):
    return _sample(model_path, probs, k, think, answer)


@app.function(image=img, volumes={"/cache": vol}, gpu="L40S", timeout=4 * 3600)
def sample_l40s(model_path, probs, k, think, answer):
    return _sample(model_path, probs, k, think, answer)


def run_pytest(code: str, test: str, timeout: float = 30.0) -> bool:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/solution.py", "w").write(code)
        open(f"{d}/test_solution.py", "w").write(test)
        try:
            r = subprocess.run(["python", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "test_solution.py"],
                               cwd=d, capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


@app.function(image=img, cpu=16, memory=16384, timeout=3 * 3600)
def verify(items):
    from concurrent.futures import ThreadPoolExecutor

    from math_verify import parse
    from math_verify import verify as mv

    def one(it):
        code = extract_code(it["text"])
        return bool(code) and run_pytest(code, it["test"])

    res = [None] * len(items)
    for i, it in enumerate(items):  # matte: math_verify bruker signal-timeouts -> hovedtråd
        if it.get("gold") is not None:
            pred = boxed(it["text"].split("</think>")[-1])
            try:
                res[i] = pred is not None and bool(mv(parse("$" + it["gold"] + "$"), parse("$" + pred + "$")))
            except Exception:
                res[i] = False
    code_idx = [i for i, r in enumerate(res) if r is None]
    with ThreadPoolExecutor(32) as ex:
        for i, ok in zip(code_idx, ex.map(one, [items[i] for i in code_idx])):
            res[i] = ok
    return res


@app.function(image=img, volumes={"/cache": vol}, cpu=4, memory=16384, timeout=3600)
def build_sft(selected, out="/cache/rft1"):
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    rows = []
    for s in selected:
        p = tok(chatml(s["q"])).input_ids
        a = tok(s["text"] + "<|im_end|>").input_ids
        if len(p) + len(a) <= MAXLEN + 1024:
            rows.append((np.array(p + a, dtype=np.int32), len(p)))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([r[0] for r in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(r[0]), r[1]] for r in rows], dtype=np.int64))
    vol.commit()
    return {"n": len(rows), "tokens": int(sum(len(r[0]) for r in rows))}


@app.local_entrypoint()
def sample_entry(model: str = "/cache/ckpt/sft2", n_problems: int = 2000, k: int = 4, think: int = 4096,
                 answer: int = 1024, gpu: str = "h100", out: str = "/cache/rft1", skip: int = 0,
                 natural_only: int = 0, max_sel_tokens: int = 100000, math_problems: int = 0,
                 math_skip: int = 0):
    probs = fetch_problems.remote(n_problems, skip, math_problems, math_skip)
    print(f"{len(probs)} oppgaver hentet", flush=True)
    g = {"h100": sample_h100, "l40s": sample_l40s}[gpu].remote(model, probs, k, think, answer)
    gpu_h = (g["load_s"] + g["gen_s"]) / 3600
    print(f"generert {len(g['texts'])} spor, {sum(g['ntok']):,} tokens på {g['gen_s']:.0f}s "
          f"({sum(g['ntok']) / g['gen_s']:,.0f} tok/s), forced {len(g['forced'])}, {gpu_h:.2f} GPU-t", flush=True)
    items = [{"text": t, "test": g["probs"][i // k]["test"], "gold": g["probs"][i // k].get("gold")}
             for i, t in enumerate(g["texts"])]
    chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
    oks = [ok for part in verify.map(chunks) for ok in part]
    forced = set(g["forced"])
    selected, stats = [], {"problems": len(g["probs"]), "samples": len(items), "correct": sum(oks),
                           "problems_solved": 0, "correct_natural": 0, "correct_forced": 0}
    for p_i, prob in enumerate(g["probs"]):
        cands = [(int(i in forced), g["ntok"][i], i) for i in range(p_i * k, (p_i + 1) * k) if oks[i]]
        for f, _, _ in cands:
            stats["correct_natural" if not f else "correct_forced"] += 1
        cands = [c for c in cands if (not natural_only or c[0] == 0) and c[1] <= max_sel_tokens]
        if cands:
            stats["problems_solved"] += 1
            _, _, best = min(cands)  # foretrekk naturlig avsluttede, deretter korteste
            selected.append({"q": prob["q"], "text": g["texts"][best], "ntok": g["ntok"][best], "subset": prob["subset"]})
    stats["mean_selected_tokens"] = sum(s["ntok"] for s in selected) / max(1, len(selected))
    stats["mean_all_tokens"] = sum(g["ntok"]) / len(g["ntok"])
    stats.update(build_sft.remote(selected, out))
    stats["gpu_hours"] = gpu_h
    path = f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_rft_sample_{os.path.basename(out)}.json"
    json.dump({"stats": stats, "selected": selected[:200]}, open(path, "w"), indent=1)
    print(json.dumps(stats, indent=1), "->", path)


@app.local_entrypoint()
def check_entry(n: int = 64, math: int = 0):
    probs = fetch_problems.remote(n, 0, math)

    def good_text(p):
        if p.get("gold") is None:
            return "```python\n" + p["solution"] + "\n```"
        return p["solution"] if "\\boxed" in p["solution"] else p["solution"] + f"\n\\boxed{{{p['gold']}}}"

    good = verify.remote([{"text": good_text(p), "test": p["test"], "gold": p.get("gold")} for p in probs])
    bad = verify.remote([{"text": "```python\ndef _x():\n    pass\n```\n\\boxed{-987654}", "test": p["test"],
                          "gold": p.get("gold")} for p in probs])
    from collections import Counter
    print("subsets", Counter(p["subset"] for p in probs))
    for dom in ("code", "math"):
        ix = [i for i, p in enumerate(probs) if (p.get("gold") is not None) == (dom == "math")]
        if ix:
            print(f"{dom}: fasit består {sum(good[i] for i in ix)}/{len(ix)} | feil svar består {sum(bad[i] for i in ix)}/{len(ix)}")
