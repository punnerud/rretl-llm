"""RFT for planleggeren: lær v7 å velge lover fra biblioteket (splitten), med en verifikator som ikke trenger fasit.

Sampling: v7 får prompten med eksempler, k planer per oppgave, på nye treningsoppgaver (eget frø; testen bruker frø 0).
Verifikator: (1) alle navn finnes i biblioteket, (2) planen er gjennomførbar (motoren når målet med lovene),
(3) planen er minimal (fjernes én lov, kommer man ikke fram). Kortest godkjente spor per oppgave beholdes.
Treningsprompten er UTEN eksempler (kontekst-destillasjon + RFT). Blandes med eksempler fra forrige RFT-runde (/cache/rft4)
så matte/kode ikke glemmes.

  modal run plan_rft.py --n 3000 --k 8 --out /cache/rft_plan
  modal run sft.py::train_entry --name sft8_plan --init /cache/ckpt/sft7_m50 --data /cache/rft_plan --lr 1e-5 --epochs 2
  modal run plan_split.py::main --model /cache/ckpt/sft8_plan --fewshot 0 --tag sft8
"""
import json
import random
import re
import time

import modal

from plan_split import normalize_name, plan_prompt, waves_from_plan
from sft import BASE, MAXLEN, RESULTS_DIR, chatml, eval_image, vol
from split_merge import STOP, boxed, make_tree_problem

app = modal.App("plan-rft")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge", "plan_split")


def check(text, given, target):
    """Verifikator uten fasit. Returnerer (ok, grunn, navn)."""
    from physlib import LIB
    b = boxed(text.split("</think>")[-1])
    if not b:
        return False, "ingen boxed", []
    names = [normalize_name(re.sub(r"\\text\{([^}]*)\}", r"\1", x).strip()) for x in re.split(r"[,;]", b.replace("\\_", "_")) if x.strip()]
    if not names or any(n not in LIB for n in names):
        return False, "ukjent navn", names
    names = list(dict.fromkeys(names))
    if waves_from_plan(names, given, target) is None:
        return False, "ikke gjennomførbar", names
    for i in range(len(names)):
        if waves_from_plan(names[:i] + names[i + 1:], given, target) is not None:
            return False, "ikke minimal", names
    return True, "ok", names


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def sample(model_path, probs, k, max_tokens=768, fewshot=True, save="/cache/plan_samples.json"):
    from vllm import LLM, SamplingParams

    vol.reload()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0, max_num_seqs=512)
    prompts = [chatml(plan_prompt(p["q"], fewshot=fewshot)) for p in probs]
    outs = llm.generate(prompts, SamplingParams(n=k, temperature=0.8, top_p=0.95, max_tokens=max_tokens, **STOP))
    texts = [[c.text for c in o.outputs] for o in outs]; ntok = [[len(c.token_ids) for c in o.outputs] for o in outs]
    # samme tvungne avslutning som i evalueringen (plan_split.gen_plan)
    cut = [(i, j) for i, o in enumerate(outs) for j, c in enumerate(o.outputs)
           if c.finish_reason == "length" or "\\boxed{" not in c.text]
    cont = [prompts[i] + texts[i][j] + ("" if "</think>" in texts[i][j] else "\n</think>\n\n") + "The needed laws are \\boxed{"
            for i, j in cut]
    for (i, j), o in zip(cut, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=64, **STOP))):
        texts[i][j] += ("" if "</think>" in texts[i][j] else "\n</think>\n\n") + "The needed laws are \\boxed{" + o.outputs[0].text
        ntok[i][j] += len(o.outputs[0].token_ids)
    json.dump({"texts": texts, "probs": probs}, open(save, "w"))
    vol.commit()
    return {"texts": texts, "ntok": ntok, "secs": time.time() - t0, "forced": len(cut)}


@app.function(image=img, volumes={"/cache": vol}, cpu=4, memory=16384, timeout=3600)
def build(selected, out, replay_from="/cache/rft4", n_replay=1000):
    import os

    import numpy as np
    from transformers import AutoTokenizer

    vol.reload()
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = []
    for s in selected:
        p = tok(chatml(s["q"])).input_ids
        a = tok(s["text"] + "<|im_end|>").input_ids
        if len(p) + len(a) <= MAXLEN + 1024:
            rows.append((np.array(p + a, dtype=np.int32), len(p)))
    n_plan = len(rows)
    ids = np.load(f"{replay_from}/ids.npy"); meta = np.load(f"{replay_from}/meta.npy")
    offs = np.concatenate([[0], np.cumsum(meta[:, 0])])
    for i in np.random.default_rng(0).permutation(len(meta))[:n_replay]:
        rows.append((ids[offs[i]:offs[i + 1]].astype(np.int32), int(meta[i, 1])))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([r[0] for r in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(r[0]), r[1]] for r in rows], dtype=np.int64))
    vol.commit()
    return {"plan": n_plan, "replay": len(rows) - n_plan, "tokens": int(sum(len(r[0]) for r in rows))}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft7_m50", n: int = 3000, k: int = 8, seed: int = 1, out: str = "/cache/rft_plan",
         n_replay: int = 1000, fewshot: int = 1, save: str = "/cache/plan_samples.json"):
    rng = random.Random(seed)
    probs = [make_tree_problem(rng, width=rng.choice([2, 3])) for _ in range(n)]
    g = sample.remote(model, probs, k, fewshot=bool(fewshot), save=save)
    reasons, selected, solved = {}, [], 0
    for p, texts, ntok in zip(probs, g["texts"], g["ntok"]):
        good = []
        for t, nt in zip(texts, ntok):
            ok, why, _ = check(t, p["given"], p["target"])
            reasons[why] = reasons.get(why, 0) + 1
            if ok:
                good.append((nt, t))
        if good:
            solved += 1
            selected.append({"q": plan_prompt(p["q"], fewshot=False), "text": min(good)[1]})
    stats = {"oppgaver": n, "k": k, "løst (minst én godkjent plan)": solved, "per spor": reasons,
             "tvunget avsluttet": g["forced"], "GPU-sekunder sampling": round(g["secs"])}
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
    stats["build"] = build.remote(selected, out, n_replay=n_replay)
    print(stats["build"])
    json.dump({"stats": stats, "examples": selected[:20]}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_plan_rft.json", "w"),
              indent=1, ensure_ascii=False)


@app.local_entrypoint()
def rebuild(samples: str = "/mnt/HC_Volume_106406885/modell2/data/plan_samples.json", out: str = "/cache/rft_plan",
            n_replay: int = 600):
    """Bygg treningsdata på nytt fra lagrede spor (komma-separerte filer slås sammen): alle godkjente unike spor."""
    probs, texts_all = [], []
    for f in samples.split(","):
        d = json.load(open(f)); probs += d["probs"]; texts_all += d["texts"]
    selected, seen = [], set()
    for p, texts in zip(probs, texts_all):
        for t in texts:
            if check(t, p["given"], p["target"])[0] and t not in seen:
                seen.add(t); selected.append({"q": plan_prompt(p["q"], fewshot=False), "text": t})
    print(len(selected), "godkjente spor;", build.remote(selected, out, n_replay=n_replay))
