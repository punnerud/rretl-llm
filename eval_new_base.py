"""Mål en nyere basemodell (f.eks. Qwen3.5-2B-Base) på samme matte-oppsett som eval2 (k=4, 2048+256 budget forcing).
Nyeste vLLM i eget image; retting skjer lokalt (math_verify) for å spare GPU-tid.

  modal run eval_new_base.py --model Qwen/Qwen3.5-2B-Base --tag q35_2b_base
"""
import json
import os
import time

import modal

app = modal.App("eval-new-base")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("vllm", "datasets", "hf_transfer")
       .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}))
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
FORCE_MATH = "\n\nOkay, I have thought about this enough.\n</think>\n\nThe final answer is $\\boxed{"


def chatml(q):
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


@app.function(image=img, gpu="H100", timeout=20 * 60, volumes={"/cache": vol})
def gen(model, k, think, answer):
    import random

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    os.environ.setdefault("HF_HOME", "/cache/hf")
    tasks = [{"task": "math500", "q": e["problem"], "gold": e["answer"]} for e in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    random.Random(0).shuffle(gsm)
    tasks += [{"task": "gsm8k", "q": e["question"], "gold": e["answer"].split("####")[-1].strip().replace(",", "")} for e in gsm[:300]]
    prompts = [chatml(t["q"] + SUFFIX) for t in tasks for _ in range(k)]
    t0 = time.time()
    extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if "3.5" in model else {}
    llm = LLM(model=model, dtype="bfloat16", max_model_len=think + answer + 1536, gpu_memory_utilization=0.9, seed=0,
              max_num_seqs=512, **extra)
    t_load = time.time() - t0
    stop = dict(stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])
    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=think, **stop))
    texts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
    if forced:
        cont = []
        for i in forced:
            if "</think>" not in texts[i]:
                texts[i] += FORCE_MATH
            cont.append(prompts[i] + texts[i])
        for i, o in zip(forced, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=answer, **stop))):
            texts[i] += o.outputs[0].text
            ntok[i] += len(o.outputs[0].token_ids)
    return {"tasks": tasks, "texts": texts, "ntok": ntok, "forced": forced, "load_s": t_load, "gen_s": time.time() - t0 - t_load}


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-2B-Base", tag: str = "q35_2b_base", k: int = 4, think: int = 2048, answer: int = 256):
    g = gen.remote(model, k, think, answer)
    print(f"generering: last {g['load_s']:.0f}s + gen {g['gen_s']:.0f}s, {sum(g['ntok']):,} tokens, forced {len(g['forced'])}, "
          f"{(g['load_s'] + g['gen_s']) / 3600:.2f} GPU-t")
    path = f"/mnt/HC_Volume_106406885/modell2/results/{time.strftime('%Y%m%d-%H%M%S')}_rawgen_math_{tag}.json"
    json.dump({"model": model, "k": k, "think": think, "answer": answer, **g}, open(path, "w"))
    print("->", path)
