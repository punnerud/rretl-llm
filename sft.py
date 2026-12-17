"""Resonnerings-SFT (destillasjon fra store lærere via ferdige spor) + evaluering, på Modal.

Data:   nvidia/OpenCodeReasoning (DeepSeek-R1-spor med Python-løsninger); valgfritt matte fra Mixture-of-Thoughts.
Modell: Qwen/Qwen3-1.7B-Base, full fine-tuning, ChatML-format, tap kun på assistent-tokens.
Eval:   suite=code: HumanEval+ og MBPP+ (EvalPlus) med kjøring av tester; suite=lcb: LiveCodeBench v6 stdin; suite=math: MATH-500/GSM8K/MMLU-Pro-fysikk.

  modal run sft.py::prep_entry
  modal run sft.py::eval_entry --model Qwen/Qwen3-1.7B-Base --tag base
  modal run sft.py::train_entry
  modal run sft.py::eval_entry --model /cache/ckpt/sft1 --tag sft1
"""
import json
import math
import os
import time

import modal

BASE = "Qwen/Qwen3-1.7B-Base"
MAXLEN = 4096
RESULTS_DIR = "/mnt/HC_Volume_106406885/modell2/results"
SYSTEM_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

app = modal.App("reason-sft")
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers>=4.51,<5", "datasets==3.2.0", "numpy", "hf_transfer", "safetensors")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.8.5", "transformers==4.51.3", "datasets==3.2.0", "math-verify[antlr4_13_2]==0.7.0", "hf_transfer")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


def chatml(user: str) -> str:
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


# ----------------------------------------------------------------------------- data
CODE_INSTR = ("\n\nSolve this problem in Python. Reason step by step, then give the final solution "
              "in a single ```python code block.")


@app.function(image=train_image, volumes={"/cache": vol}, cpu=8, memory=32768, timeout=3600)
def prep(n_code: int = 20000, n_math: int = 0, seed: int = 0, out: str = "/cache/sft"):
    """Python-kode-resonnering: nvidia/OpenCodeReasoning split_0 (DeepSeek-R1-spor, Python-løsninger).
    Valgfritt litt matte fra open-r1/Mixture-of-Thoughts."""
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    rows, stats = [], {}

    def add(q, a, dom):
        p = tok(chatml(q)).input_ids
        t = tok(a + "<|im_end|>").input_ids
        if len(p) + len(t) > MAXLEN:
            return False
        rows.append((np.array(p + t, dtype=np.int32), len(p), dom))
        return True

    ds = load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=20000)
    kept = seen = 0
    ids_seen, srcs = set(), {}
    for ex in ds:
        seen += 1
        q, a = ex["input"] or "", ex["output"] or ""
        if len(q) < 30 or ex["id"] in ids_seen or "```python" not in a or "</think>" not in a:
            continue
        if len(a) > 4 * MAXLEN:  # rask forhåndsfilter (~4 tegn/token)
            continue
        if add(q + CODE_INSTR, a, "code"):
            ids_seen.add(ex["id"])
            srcs[ex["dataset"]] = srcs.get(ex["dataset"], 0) + 1
            kept += 1
            if kept >= n_code:
                break
    stats["code"] = {"kept": kept, "seen": seen, "sources": srcs}

    if n_math:
        ds = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True).shuffle(seed=seed, buffer_size=20000)
        kept = seen = 0
        for ex in ds:
            seen += 1
            m = ex["messages"]
            if ex["num_tokens"] > MAXLEN - 200 or len(m) != 2:
                continue
            if add(m[0]["content"] + SYSTEM_SUFFIX, m[1]["content"], "math"):
                kept += 1
                if kept >= n_math:
                    break
        stats["math"] = {"kept": kept, "seen": seen}

    lens = np.array([len(x[0]) for x in rows])
    stats.update(total_tokens=int(lens.sum()), mean_len=float(lens.mean()), n=len(rows))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([x[0] for x in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(x[0]), x[1]] for x in rows], dtype=np.int64))
    json.dump([x[2] for x in rows], open(f"{out}/domains.json", "w"))
    vol.commit()
    return stats


@app.function(image=train_image.pip_install("pyarrow"), volumes={"/cache": vol}, cpu=8, memory=49152, timeout=3 * 3600)
def prep_join(n_total: int = 30000, per_problem: int = 2, max_chars: int = 13000, seed: int = 0, out: str = "/cache/sft2"):
    """OpenCodeReasoning split_0 + split_1 med problemtekst hentet fra TACO/APPS der input == '-'."""
    import random

    import numpy as np
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    t0 = time.time()
    taco = {}
    for split, files in (("train", [f"ALL/train-0000{i}-of-00009.parquet" for i in range(9)]),
                         ("test", ["ALL/test-00000-of-00001.parquet"])):
        qs = []
        for f in files:
            qs += pq.read_table(hf_hub_download("BAAI/TACO", f, repo_type="dataset"), columns=["question"]).column("question").to_pylist()
        taco[split] = qs
    apps = {}
    for split in ("train", "test"):
        qs = []
        with open(hf_hub_download("codeparrot/apps", f"{split}.jsonl", repo_type="dataset")) as fh:
            for line in fh:
                qs.append(json.loads(line)["question"])
        apps[split] = qs
    print("oppslag lastet", {k: len(v) for k, v in taco.items()}, {k: len(v) for k, v in apps.items()},
          f"{time.time() - t0:.0f}s", flush=True)

    cands, per_id, stats = [], {}, {"seen": 0, "no_q": 0, "too_long": 0, "dup": 0}
    for cfg in ("split_0", "split_1"):
        for ex in load_dataset("nvidia/OpenCodeReasoning", cfg, split=cfg, streaming=True):
            stats["seen"] += 1
            a = ex["output"] or ""
            if len(a) > max_chars or "```python" not in a or "</think>" not in a:
                stats["too_long"] += 1
                continue
            q = ex["input"] or ""
            if q.strip() == "-":
                try:
                    q = {"taco": taco, "apps": apps}[ex["dataset"]][ex["split"]][int(ex["index"])]
                except Exception:
                    q = ""
            if len(q) < 30:
                stats["no_q"] += 1
                continue
            if per_id.get(ex["id"], 0) >= per_problem:
                stats["dup"] += 1
                continue
            per_id[ex["id"]] = per_id.get(ex["id"], 0) + 1
            cands.append((q, a, ex["dataset"]))
        print(cfg, "ferdig", stats, len(cands), f"{time.time() - t0:.0f}s", flush=True)

    random.Random(seed).shuffle(cands)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows, srcs = [], {}
    for q, a, src in cands:
        p = tok(chatml(q + CODE_INSTR)).input_ids
        t = tok(a + "<|im_end|>").input_ids
        if len(p) + len(t) > MAXLEN:
            continue
        rows.append((np.array(p + t, dtype=np.int32), len(p)))
        srcs[src] = srcs.get(src, 0) + 1
        if len(rows) >= n_total:
            break
    lens = np.array([len(x[0]) for x in rows])
    stats.update(candidates=len(cands), unique_problems=len(per_id), n=len(rows), sources=srcs,
                 total_tokens=int(lens.sum()), mean_len=float(lens.mean()))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([x[0] for x in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(x[0]), x[1]] for x in rows], dtype=np.int64))
    vol.commit()
    return stats


@app.function(image=train_image, volumes={"/cache": vol}, cpu=8, memory=32768, timeout=2 * 3600)
def prep_mix(n_kod: int = 12000, n_ocr: int = 8000, ocr_dir: str = "/cache/sft2", out: str = "/cache/sft3", seed: int = 0):
    """Blanding: KodCode-V1-SFT-R1 (funksjonsstil, R1-spor verifisert med enhetstester) + OCR/TACO/APPS (stdin-stil)."""
    import ast
    import random

    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    ids = np.load(f"{ocr_dir}/ids.npy")
    meta = np.load(f"{ocr_dir}/meta.npy")
    offs = np.concatenate([[0], np.cumsum(meta[:, 0])])
    rows = [(ids[offs[i] : offs[i] + meta[i, 0]].astype(np.int32), int(meta[i, 1]), "ocr") for i in range(min(n_ocr, len(meta)))]

    ds = load_dataset("KodCode/KodCode-V1-SFT-R1", split="train", streaming=True).shuffle(seed=seed, buffer_size=20000)
    stats = {"seen": 0, "kept": 0, "subsets": {}}
    for ex in ds:
        stats["seen"] += 1
        if ex["style"] not in ("instruct", "complete") or str(ex["r1_correctness"]) != "True":
            continue
        conv = ex["conversations"]
        if isinstance(conv, str):
            conv = ast.literal_eval(conv)
        if len(conv) != 2:
            continue
        q, a = conv[0]["value"], conv[1]["value"]
        if "</think>" not in a or "```python" not in a.split("</think>")[-1] or len(a) > 4 * MAXLEN:
            continue
        if ex["style"] == "complete":
            q = ("Complete the following Python function.\n\n```python\n" + q.strip() + "\n```\n\n"
                 "Reason step by step, then give the complete function (with its signature and any imports) "
                 "in a single ```python code block.")
        else:
            q = q.strip() + "\n\nReason step by step, then give the complete Python function in a single ```python code block."
        p = tok(chatml(q)).input_ids
        t = tok(a + "<|im_end|>").input_ids
        if len(p) + len(t) > MAXLEN:
            continue
        rows.append((np.array(p + t, dtype=np.int32), len(p), "kodcode"))
        stats["kept"] += 1
        stats["subsets"][ex["subset"]] = stats["subsets"].get(ex["subset"], 0) + 1
        if stats["kept"] >= n_kod:
            break
    random.Random(seed).shuffle(rows)
    lens = np.array([len(x[0]) for x in rows])
    stats.update(n=len(rows), n_ocr=sum(x[2] == "ocr" for x in rows), total_tokens=int(lens.sum()), mean_len=float(lens.mean()))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([x[0] for x in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(x[0]), x[1]] for x in rows], dtype=np.int64))
    vol.commit()
    return stats


@app.local_entrypoint()
def prep_mix_entry(n_kod: int = 12000, n_ocr: int = 8000):
    print(prep_mix.remote(n_kod, n_ocr))


# ----------------------------------------------------------------------------- train
@app.function(image=train_image, volumes={"/cache": vol}, gpu="H100", timeout=4 * 3600)
def train(cfg: dict):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    data_dir = cfg.get("data", "/cache/sft")
    ids = np.load(f"{data_dir}/ids.npy")
    meta = np.load(f"{data_dir}/meta.npy")
    offs = np.concatenate([[0], np.cumsum(meta[:, 0])])
    import os as _os
    mask = np.load(f"{data_dir}/mask.npy") if _os.path.exists(f"{data_dir}/mask.npy") else None  # 0 = ikke tren (f.eks. verktøysvar)
    n = len(meta)
    if cfg.get("max_examples"):
        n = min(n, cfg["max_examples"])

    # token-budsjett-batcher: sorter i lengde-bøtter, pakk opp til tok_per_micro (med padding)
    rng = np.random.default_rng(cfg["seed"])
    batches = []
    for ep in range(cfg["epochs"]):
        order = rng.permutation(n)
        chunks = [order[i : i + 512] for i in range(0, n, 512)]  # lokal sortering bevarer tilfeldighet
        for ch in chunks:
            ch = ch[np.argsort(meta[ch, 0])]
            cur = []
            for i in ch:
                L = meta[i, 0]
                if cur and (len(cur) + 1) * max(L, max(meta[j, 0] for j in cur)) > cfg["tok_per_micro"]:
                    batches.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                batches.append(cur)
    rng.shuffle(batches)
    accum = cfg["accum"]
    steps = len(batches) // accum
    print(f"{n} eksempler, {len(batches)} mikrobatcher, {steps} optimeringssteg", flush=True)

    model = AutoModelForCausalLM.from_pretrained(cfg["init"], torch_dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    W = model.lm_head.weight

    def chunk_loss(h, y):
        return F.cross_entropy(F.linear(h, W.to(h.dtype)).float(), y, reduction="sum")

    log, t0, ntok_total = [], time.time(), 0
    model.train()
    for step in range(steps):
        tot_loss, tot_tok = 0.0, 0
        mbs = batches[step * accum : (step + 1) * accum]
        n_lab = sum(int(meta[i, 0] - meta[i, 1]) for mb in mbs for i in mb)
        for mb in mbs:
            T = int(max(meta[i, 0] for i in mb))
            x = np.zeros((len(mb), T), dtype=np.int64)
            lab = np.full((len(mb), T), -100, dtype=np.int64)
            am = np.zeros((len(mb), T), dtype=np.int64)
            for r, i in enumerate(mb):
                L, P = meta[i]
                seq = ids[offs[i] : offs[i] + L]
                x[r, :L] = seq
                lab[r, P:L] = seq[P:L]
                if mask is not None:
                    lab[r, :L][mask[offs[i] : offs[i] + L] == 0] = -100
                am[r, :L] = 1
            x, lab, am = (torch.from_numpy(a).to(dev) for a in (x, lab, am))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=x, attention_mask=am).last_hidden_state
                h, y = h[:, :-1].reshape(-1, h.size(-1)), lab[:, 1:].reshape(-1)
                keep = y != -100
                h, y = h[keep], y[keep]
                loss = sum(checkpoint(chunk_loss, h[i : i + 4096], y[i : i + 4096], use_reentrant=False)
                           for i in range(0, len(y), 4096))
            (loss / n_lab).backward()
            tot_loss += loss.item()
            tot_tok += int(am.sum())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ntok_total += tot_tok
        log.append({"step": step, "loss": tot_loss / n_lab, "gnorm": gn, "lr": sched.get_last_lr()[0]})
        if step % 10 == 0:
            el = time.time() - t0
            print(f"step {step}/{steps} loss {tot_loss / n_lab:.4f} gn {gn:.2f} tok/s {ntok_total / el:,.0f} "
                  f"elapsed {el / 60:.1f} min", flush=True)
        if cfg.get("max_minutes") and (time.time() - t0) / 60 > cfg["max_minutes"]:
            print("tidsgrense nådd, stopper", flush=True)
            break

    outdir = f"/cache/ckpt/{cfg['name']}"
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(outdir, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["init"]).save_pretrained(outdir)
    vol.commit()
    wall = time.time() - t_start
    return {"cfg": cfg, "log": log, "steps_done": len(log), "tokens": ntok_total, "wall_s": wall,
            "tok_per_s": ntok_total / (time.time() - t0), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "gpu": torch.cuda.get_device_name(0), "gpu_hours": round(wall / 3600, 3), "ckpt": outdir}


# ----------------------------------------------------------------------------- eval
def load_math_tasks(n_gsm=500, n_mmlu=300, seed=0):
    import random

    from datasets import load_dataset

    tasks = []
    for ex in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        tasks.append({"task": "math500", "q": ex["problem"] + SYSTEM_SUFFIX, "gold": ex["answer"]})
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    random.Random(seed).shuffle(gsm)
    for ex in gsm[:n_gsm]:
        tasks.append({"task": "gsm8k", "q": ex["question"] + SYSTEM_SUFFIX,
                      "gold": ex["answer"].split("####")[-1].strip().replace(",", "")})
    mm = [ex for ex in load_dataset("TIGER-Lab/MMLU-Pro", split="test") if ex["category"] == "physics"]
    random.Random(seed).shuffle(mm)
    for ex in mm[:n_mmlu]:
        opts = "\n".join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(ex["options"]))
        tasks.append({"task": "mmlupro_physics", "gold": ex["answer"],
                      "q": f"{ex['question']}\n\nOptions:\n{opts}\n\nAnswer with the letter of the correct option." + SYSTEM_SUFFIX})
    return tasks


def entry_docstring(prompt: str, entry: str) -> str:
    """Docstringen til entry-funksjonen (kun den, slik at doctest ikke tar med avsluttende \"\"\")."""
    import ast

    try:
        tree = ast.parse(prompt + "\n    pass\n")
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry:
            return ast.get_docstring(node) or ""
    return ""


def load_code_tasks():
    from datasets import load_dataset

    tasks = []
    for ex in load_dataset("evalplus/humanevalplus", split="test"):
        q = ("Complete the following Python function.\n\n```python\n" + ex["prompt"] + "```\n\n"
             "Reason step by step, then give the complete function (with its signature and any imports) "
             "in a single ```python code block.")
        imports = "\n".join(l for l in ex["prompt"].splitlines() if l.startswith(("import ", "from ")))
        doc = entry_docstring(ex["prompt"], ex["entry_point"])
        pub = ("\n\nimport doctest as _dt, sys as _sys\ntry:\n    _t = _dt.DocTestParser().get_doctest("
               + repr(doc) + ", dict(globals()), 'pub', None, 0)\nexcept ValueError:\n    _sys.exit(0)\n"
               "_r = _dt.DocTestRunner(verbose=False)\n_r.run(_t, out=lambda s: None)\n"
               "_sys.exit(1 if _r.failures else 0)\n")
        tasks.append({"task": "humaneval+", "q": q, "prompt": ex["prompt"], "imports": imports,
                      "test": ex["test"] + f"\n\ncheck({ex['entry_point']})\n", "entry": ex["entry_point"], "public": pub})
    for ex in load_dataset("evalplus/mbppplus", split="test"):
        first = ex["test_list"][0] if ex["test_list"] else ""
        q = (ex["prompt"].strip() + f"\nYour code should pass this test:\n{first}\n\n"
             "Reason step by step, then give the complete Python function in a single ```python code block.")
        tasks.append({"task": "mbpp+", "q": q, "prompt": "", "imports": "\n".join(ex["test_imports"]),
                      "test": ex["test"], "entry": None, "public": "\n" + first + "\n"})
    return tasks


def extract_code(txt):
    """Siste *komplette* ```python-blokk etter </think> (fallback: hele teksten, deretter ufullstendig blokk)."""
    import re

    body = txt.split("</think>")[-1]
    for t in (body, txt):
        done = re.findall(r"```python\n(.*?)```", t, flags=re.S)
        if done:
            return done[-1]
    blocks = body.split("```python")
    return blocks[-1] if len(blocks) > 1 else None


def run_program(prog: str, timeout: float = 20.0) -> bool:
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
        path = f.name
    try:
        r = subprocess.run(["python", path], capture_output=True, timeout=timeout, cwd="/tmp")
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def load_lcb_tasks(files=("test6.jsonl",), max_tests: int = 15):
    """LiveCodeBench (nyeste utgivelse), kun stdin/stdout-oppgaver (AtCoder/Codeforces) - samme stil som treningsdataene."""
    import base64
    import pickle
    import zlib

    from huggingface_hub import hf_hub_download

    tasks = []
    for fn in files:
        with open(hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset")) as fh:
            for line in fh:
                ex = json.loads(line)
                pub = json.loads(ex["public_test_cases"])
                if not pub or pub[0]["testtype"] != "stdin":
                    continue
                try:
                    priv = json.loads(ex["private_test_cases"])
                except Exception:
                    priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(ex["private_test_cases"].encode()))))
                tasks.append({"task": f"lcb_{ex['difficulty']}", "q": ex["question_content"] + CODE_INSTR,
                              "tests": (pub + priv)[:max_tests], "public_tests": pub, "date": ex["contest_date"]})
    return tasks


def run_io(code: str, tests, timeout: float = 6.0) -> bool:
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        for tc in tests:
            try:
                r = subprocess.run(["python", path], input=tc["input"], capture_output=True, text=True, timeout=timeout, cwd="/tmp")
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or r.stdout.split() != tc["output"].split():
                return False
        return True
    finally:
        os.unlink(path)


@app.function(image=eval_image, volumes={"/cache": vol}, gpu="H100", cpu=8, timeout=2 * 3600)
def evaluate(model_path: str, suite: str = "code", max_tokens: int = 4096, temperature: float = 0.6, limit: int = 0,
             n_samples: int = 1):
    import re
    from concurrent.futures import ThreadPoolExecutor

    from vllm import LLM, SamplingParams

    t0 = time.time()
    vol.reload()
    tasks = {"code": load_code_tasks, "lcb": load_lcb_tasks, "math": load_math_tasks}[suite]()
    if limit:
        tasks = tasks[:limit]
    tasks = [t for t in tasks for _ in range(n_samples)]  # pass@1 snittet over n_samples prøver per oppgave
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=max_tokens + 1536, gpu_memory_utilization=0.9, seed=0)
    sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens,
                        stop_token_ids=[151645, 151643], stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])
    outs = llm.generate([chatml(t["q"]) for t in tasks], sp)
    texts = [o.outputs[0].text for o in outs]

    def boxed(s):
        i = s.rfind("\\boxed{")
        if i < 0:
            return None
        j, d = i + 7, 1
        while j < len(s) and d:
            d += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 7 : j - 1] if d == 0 else None

    def grade(i):
        t, txt = tasks[i], texts[i]
        if suite == "lcb":
            code = extract_code(txt)
            if code is None:
                return False, None
            pub = run_io(code, t["public_tests"]) if n_samples > 1 else None
            return (run_io(code, t["tests"]), pub), code[-800:]
        if suite == "code":
            code = extract_code(txt)
            if code is None:
                return False, None
            if t["entry"] and f"def {t['entry']}" not in code:
                code = t["prompt"] + code
            prog = "\n".join([t["imports"], code, "", t["test"]])
            pub = run_program("\n".join([t["imports"], code, "", t["public"]]), timeout=10) if n_samples > 1 else None
            return (run_program(prog), pub), code[-800:]
        pred = boxed(txt)
        if t["task"] == "mmlupro_physics":
            m = re.search(r"[A-J]", pred or "")
            return bool(m) and m.group(0) == t["gold"], pred
        from math_verify import parse, verify
        return pred is not None and bool(verify(parse("$" + t["gold"] + "$"), parse("$" + pred + "$"))), pred

    if suite in ("code", "lcb"):
        with ThreadPoolExecutor(8) as ex:
            graded = list(ex.map(grade, range(len(tasks))))
    else:
        graded = [grade(i) for i in range(len(tasks))]

    tree = {}
    if suite in ("code", "lcb"):
        pubs = [g[0][1] if g[1] is not None else False for g in graded]
        graded = [((g[0][0] if g[1] is not None else False), g[1]) for g in graded]
        if n_samples > 1:  # gren -> verifiser mot offentlige eksempeltester -> beskjær
            for s0 in range(0, len(tasks), n_samples):
                t = tasks[s0]["task"]
                oks = [graded[s0 + j][0] for j in range(n_samples)]
                pb = [pubs[s0 + j] for j in range(n_samples)]
                pick = next((j for j in range(n_samples) if pb[j]), 0)
                d = tree.setdefault(t, {"problems": 0, "pass_at_k": 0, "selected_correct": 0, "any_public_pass": 0})
                d["problems"] += 1; d["pass_at_k"] += any(oks); d["selected_correct"] += oks[pick]; d["any_public_pass"] += any(pb)
            for d in tree.values():
                d.update({k + "_rate": d[k] / d["problems"] for k in ("pass_at_k", "selected_correct", "any_public_pass")})

    per, rows = {}, []
    for t, o, (ok, pred) in zip(tasks, outs, graded):
        d = per.setdefault(t["task"], {"n": 0, "correct": 0, "no_answer": 0, "trunc": 0, "gen_tokens": 0})
        d["n"] += 1; d["correct"] += bool(ok); d["no_answer"] += pred is None
        d["trunc"] += o.outputs[0].finish_reason == "length"; d["gen_tokens"] += len(o.outputs[0].token_ids)
        rows.append({"task": t["task"], "q": t["q"][:500], "pred": pred, "ok": bool(ok), "out": o.outputs[0].text[-2000:]})
    for d in per.values():
        d["acc"] = d["correct"] / d["n"]
        d["mean_gen_tokens"] = d.pop("gen_tokens") / d["n"]
    wall = time.time() - t0
    return {"model": model_path, "suite": suite, "n_samples": n_samples, "tree": tree, "per_task": per, "rows": rows, "wall_s": wall, "gpu_hours": round(wall / 3600, 3)}


# ----------------------------------------------------------------------------- entrypoints
@app.local_entrypoint()
def prep_entry(n_code: int = 20000, n_math: int = 0, out: str = "/cache/sft"):
    print(prep.remote(n_code, n_math, 0, out))


@app.local_entrypoint()
def prep_join_entry(n_total: int = 30000, per_problem: int = 2):
    print(prep_join.remote(n_total, per_problem))


@app.local_entrypoint()
def train_entry(name: str = "sft1", lr: float = 3e-5, epochs: int = 1, max_minutes: int = 100,
                tok_per_micro: int = 16384, accum: int = 4, max_examples: int = 0, init: str = BASE,
                data: str = "/cache/sft"):
    cfg = dict(name=name, lr=lr, epochs=epochs, max_minutes=max_minutes, tok_per_micro=tok_per_micro,
               accum=accum, max_examples=max_examples, init=init, seed=0, data=data)
    r = train.remote(cfg)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_train_{name}.json"
    json.dump(r, open(path, "w"), indent=1)
    print(f"ferdig: {r['steps_done']} steg, {r['tokens']:,} tokens, {r['tok_per_s']:,.0f} tok/s, "
          f"{r['peak_mem_gb']:.1f} GB, {r['gpu_hours']:.2f} GPU-timer på {r['gpu']}, siste loss {r['log'][-1]['loss']:.4f} -> {path}")


@app.local_entrypoint()
def eval_entry(model: str = BASE, tag: str = "base", suite: str = "code", max_tokens: int = 4096, limit: int = 0,
               n_samples: int = 1):
    r = evaluate.remote(model, suite, max_tokens, 0.6, limit, n_samples)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_eval_{suite}_{tag}.json"
    json.dump(r, open(path, "w"), indent=1)
    for k, d in r.get("tree", {}).items():
        print(f"{tag} {k} [tre, k={n_samples}]: valgt-via-offentlig-test {d['selected_correct_rate']:.3f} | "
              f"pass@{n_samples} {d['pass_at_k_rate']:.3f} | minst én består offentlig test {d['any_public_pass_rate']:.3f}")
    for k, d in r["per_task"].items():
        print(f"{tag} {k}: acc {d['acc']:.3f} (n={d['n']}, uten svar {d['no_answer']}, avkuttet {d['trunc']}, "
              f"snitt {d['mean_gen_tokens']:.0f} tok)")
    print(f"{r['gpu_hours']:.2f} GPU-timer -> {path}")
