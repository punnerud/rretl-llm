"""Kjør mini-NCM-sudoku på en liten GPU (L4): små modeller trenger ikke H100.

  modal volume put rfs-cache /mnt/HC_Volume_106406885/modell2/ncm/train.npy /ncm/train.npy
  modal volume put rfs-cache /mnt/HC_Volume_106406885/modell2/ncm/test.npz /ncm/test.npz
  modal run ncm_modal.py --tok-min 20 --gen-min 40 --ar-min 40
"""
import json
import os
import subprocess
import time

import modal

app = modal.App("ncm-sudoku")
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)
img = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.6.0", "numpy")
       .add_local_file("/home/morten/modell2/ncm_sudoku.py", "/root/ncm_sudoku.py"))
ENV = {"NCM_DEVICE": "cuda", "NCM_OUT": "/cache/ncm"}
LOCAL_OUT = "/mnt/HC_Volume_106406885/modell2/ncm/gpu"


def run(args):
    t0 = time.time()
    r = subprocess.run(["python", "/root/ncm_sudoku.py", *args], env={**os.environ, **ENV}, capture_output=True, text=True)
    vol.commit()
    return {"args": args, "rc": r.returncode, "tail": (r.stdout + r.stderr)[-1500:], "min": (time.time() - t0) / 60}


@app.function(image=img, volumes={"/cache": vol}, gpu="L4", timeout=3 * 3600)
def pipeline(amp: float, seed: int, tok_min: float, gen_min: float, bs: int, final: str):
    vol.reload()
    out = [run(["tok", "--amp", str(amp), "--seed", str(seed), "--minutes", str(tok_min), "--bs", str(bs)])]
    out.append(run(["gen", "--final", final, "--tok", f"tok_hybrid_A{amp}_allk_s{seed}", "--seed", str(seed),
                    "--minutes", str(gen_min), "--bs", str(bs)]))
    return out


@app.function(image=img, volumes={"/cache": vol}, gpu="L4", timeout=3 * 3600)
def gen_rule(tok: str, seed: int, minutes: float, bs: int, rule: float):
    vol.reload()
    return [run(["gen", "--final", "digits", "--tok", tok, "--seed", str(seed), "--minutes", str(minutes), "--bs", str(bs),
                 "--rule-loss", str(rule)])]


@app.local_entrypoint()
def rule_entry(minutes: float = 30, rule: float = 1.0, bs: int = 512, seed: int = 0):
    calls = [gen_rule.spawn(t, seed, minutes, bs, rule) for t in (f"tok_hybrid_A0.0_allk_s{seed}", f"tok_hybrid_A0.184_allk_s{seed}")]
    for c in calls:
        for r in c.get():
            print(r["args"][:4], "rc", r["rc"], f"{r['min']:.1f} min")
            print(r["tail"][-600:])


@app.function(image=img, volumes={"/cache": vol}, gpu="L4", timeout=3 * 3600)
def ar(seed: int, minutes: float, bs: int):
    vol.reload()
    return [run(["ar", "--seed", str(seed), "--minutes", str(minutes), "--bs", str(bs)])]


@app.local_entrypoint()
def main(tok_min: float = 20, gen_min: float = 40, ar_min: float = 40, bs: int = 512, final: str = "digits", seed: int = 0):
    calls = [pipeline.spawn(0.0, seed, tok_min, gen_min, bs, final), pipeline.spawn(0.184, seed, tok_min, gen_min, bs, final),
             ] + ([ar.spawn(seed, ar_min, bs)] if ar_min > 0 else [])
    os.makedirs(LOCAL_OUT, exist_ok=True)
    for c in calls:
        for r in c.get():
            print(r["args"][:2], "rc", r["rc"], f"{r['min']:.1f} min")
            print(r["tail"][-600:])
    print("Hent JSON: modal volume get rfs-cache /ncm/ " + LOCAL_OUT)
