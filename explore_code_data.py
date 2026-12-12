import modal, json
app = modal.App("explore")
img = modal.Image.debian_slim(python_version="3.11").pip_install("datasets==3.2.0", "transformers>=4.51,<5", "numpy").env({"HF_HOME": "/cache/hf"})
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)

@app.function(image=img, volumes={"/cache": vol}, cpu=4, memory=8192, timeout=1200)
def explore():
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    rep = {}
    specs = [("nvidia/OpenCodeReasoning", "split_1", "split_1", "input", "output"),
             ("nvidia/OpenCodeReasoning", "split_0", "split_0", "input", "output"),
             ("nvidia/OpenCodeReasoning-2", None, "python", "question", "r1_generation"),
             ("open-r1/codeforces-cots", "solutions_py_decontaminated", "train", "prompt", "generation")]
    for name, cfg, split, qk, ak in specs:
        try:
            ds = load_dataset(name, cfg, split=split, streaming=True)
            lens, qmiss, ex0, srcs = [], 0, None, {}
            for i, ex in enumerate(ds):
                if i >= 300: break
                q, a = ex.get(qk) or "", ex.get(ak) or ""
                if len(q) < 20: qmiss += 1
                lens.append(len(tok(a).input_ids))
                s = ex.get("dataset") or ex.get("source"); srcs[s] = srcs.get(s, 0) + 1
                if ex0 is None: ex0 = {k: str(v)[:300] for k, v in ex.items()}
            L = np.array(lens)
            rep[f"{name}/{cfg}/{split}"] = {"n": len(L), "q_missing": qmiss, "median": float(np.median(L)),
                "frac<=3500": float((L <= 3500).mean()), "frac<=6000": float((L <= 6000).mean()), "sources": srcs, "ex": ex0}
        except Exception as e:
            rep[f"{name}/{cfg}/{split}"] = repr(e)[:500]
    return rep

@app.local_entrypoint()
def main():
    print(json.dumps(explore.remote(), indent=1))
