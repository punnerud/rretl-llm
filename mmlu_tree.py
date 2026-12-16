"""Beslutningstre over rRETL-fysikkbiblioteket på ekte tekst: MMLU-Pro fysikk (200 spørsmål).

1. Embedding-søk (BAAI/bge-small-en-v1.5) henter de 8 mest relevante lovene for spørsmålet.
2. LLM-en (sft9_plan) løser IKKE oppgaven: den skriver de gitte størrelsene i SI med bibliotekets symboler,
   og hvilken størrelse det spørres etter (eller «none»).
3. Beslutningstreet (tree_plan.tree_search, regel) velger lover; svaret regnes ut lokalt (physlib).
4. Svaret matches mot alternativene (med 10^3k-skalering for enhetsprefiks). Entydig treff -> treets svar,
   ellers modellens vanlige CoT-flertall (fra den lagrede evalen, k=4).

  modal run mmlu_tree.py
"""
import glob
import json
import re
import time
from collections import Counter

import modal

from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, load_math_tasks, vol
from split_merge import STOP, parse_num

app = modal.App("mmlu-tree")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge", "plan_split", "tree_plan")
EMB = "BAAI/bge-small-en-v1.5"


def stem(q):
    return q.replace(SYSTEM_SUFFIX, "").split("\n\nOptions:")[0].strip()


def options(q):
    body = q.split("\n\nOptions:")[-1]
    return dict(re.findall(r"^([A-J])\. (.+)$", body, flags=re.M))


def law_doc(n):
    from physlib import LAWS, LIB, VARS
    return f"{n.replace('_', ' ')}: {LAWS[n]}. " + "; ".join(VARS[v][0] for v in LIB[n].vars)


def extract_prompt(q, names):
    from physlib import LIB, VARS
    vs = sorted({v for n in names for v in LIB[n].vars}, key=list(VARS).index)
    lst = "\n".join(f"- {v}: {VARS[v][0]} ({VARS[v][1]})" for v in vs)
    return (f"Variables (symbol: meaning, SI unit):\n{lst}\n\nQuestion: {stem(q)}\n\n"
            "Do not solve the problem. Identify which quantity is asked for and which quantities are given, and convert "
            "every given value to SI units. Reply with one line `symbol = value` per given quantity and one line "
            "`find = symbol` for the asked quantity, inside a ```text code block. Use only symbols from the list. If "
            "the asked quantity is not in the list, write `find = none`.")


@app.function(image=img, cpu=2, memory=8192, timeout=1800)
def prep():
    return [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"]


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3600)
def run(model_path, qs, k_laws=8):
    import torch
    from physlib import LIB
    from transformers import AutoModel, AutoTokenizer
    from vllm import LLM, SamplingParams

    vol.reload()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(EMB); emb = AutoModel.from_pretrained(EMB).cuda().eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = emb(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h, dim=-1))
        return torch.cat(out)

    names = list(LIB)
    D = embed([law_doc(n) for n in names])
    Q = embed(["Represent this sentence for searching relevant passages: " + stem(q) for q in qs])
    top = (Q @ D.T).topk(k_laws, dim=1).indices.tolist()
    retrieved = [[names[j] for j in row] for row in top]
    del emb; torch.cuda.empty_cache()

    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
    prompts = [chatml(extract_prompt(q, r)) for q, r in zip(qs, retrieved)]
    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1024, **STOP))
    texts = [o.outputs[0].text for o in outs]
    cut = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length" or "```text" not in texts[i].split("</think>")[-1]]
    tail = lambda t: ("" if "</think>" in t else "\n</think>\n\n") + "```text\n"
    for i, o in zip(cut, llm.generate([prompts[i] + texts[i] + tail(texts[i]) for i in cut],
                                      SamplingParams(temperature=0.6, top_p=0.95, max_tokens=200, **STOP))):
        texts[i] += tail(texts[i]) + o.outputs[0].text
    return {"retrieved": retrieved, "texts": texts, "forced": len(cut), "secs": time.time() - t0}


def parse_extraction(t):
    from physlib import VARS
    body = t.split("</think>")[-1]
    m = re.findall(r"```text\n(.*?)(?:```|$)", body, flags=re.S)
    block = m[-1] if m else body
    given, find = {}, None
    for line in block.splitlines():
        mm = re.match(r"\s*`?(\w+)\s*=\s*(.+?)`?\s*$", line)
        if not mm:
            continue
        k, v = mm.group(1), mm.group(2).strip()
        if k == "find":
            find = v if v in VARS else None
            continue
        if k in VARS:
            v = v.replace("×", "*").replace("\\times", "*").replace("x 10", "* 10").replace("^", "**").replace("{", "(").replace("}", ")")
            num = re.match(r"[0-9eE.+\-*() ]+", v)
            try:
                x = float(eval(num.group().strip(), {"__builtins__": {}}))
                if x != 0:
                    given[k] = x
            except Exception:
                pass
    return given, find


def match_option(val, opts):
    scales = [1, 1e3, 1e-3, 1e6, 1e-6, 1e2, 1e-2, 1e9, 1e-9, 1e12, 1e-12]
    for s in scales:
        hits = []
        for L, txt in opts.items():
            x = parse_num(txt)
            if x is not None and x != 0 and abs(abs(val) - abs(x) * s) <= 0.03 * abs(x) * s:
                hits.append(L)
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    return None


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft9_plan"):
    import physlib
    from physlib import LIB, VARS, solve
    from tree_plan import tree_search

    tasks = prep.remote()
    d = json.load(open(sorted(glob.glob(f"{RESULTS_DIR}/*eval_math_sft9_plan.json"))[-1]))
    rows = [r for r in d["rows"] if r["task"] == "mmlupro_physics"]
    kc = d["n_samples"]
    cot = {}
    for s in range(0, len(rows), kc):
        g = rows[s:s + kc]
        cot[g[0]["q"].strip()[:300]] = [r["pred"] for r in g]
    tasks = [t for t in tasks if t["q"].strip()[:300] in cot]
    print(f"{len(tasks)} MMLU-Pro fysikk-spørsmål med lagrede CoT-svar", flush=True)
    r = run.remote(model, [t["q"] for t in tasks])

    # bredere søkeområder på ekte oppgaver (generatorens realistiske områder er for smale)
    for v in list(VARS):
        e = VARS[v]
        VARS[v] = (e[0], e[1], (e[2][0] / 1e4, e[2][1] * 1e4)) + tuple(e[3:])

    stats = Counter(); detail = []
    for t, ret, txt in zip(tasks, r["retrieved"], r["texts"]):
        preds = cot[t["q"].strip()[:300]]
        maj = Counter(p for p in preds if p).most_common(1)
        maj = maj[0][0] if maj else None
        given, find = parse_extraction(txt)
        tree_ans, val, plan = None, None, None
        if find and find not in given and given:
            g = tree_search({"q": stem(t["q"]), "given": given, "target": find}, use_llm=False)
            try:
                while True:
                    next(g)
            except StopIteration as e:
                plan = e.value[0]
            if plan:
                try:
                    val = solve(given, find, [LIB[n] for n in plan])[0]
                except Exception:
                    val = None
            if val is not None:
                tree_ans = match_option(val, options(t["q"]))
        stats["n"] += 1
        stats["find funnet"] += find is not None
        stats["plan funnet"] += plan is not None
        stats["verdi regnet ut"] += val is not None
        stats["entydig alternativ (dekning)"] += tree_ans is not None
        stats["CoT flertall riktig"] += maj == t["gold"]
        stats["CoT pass@1 (snitt)"] += sum(p == t["gold"] for p in preds) / len(preds)
        if tree_ans is not None:
            stats["tre riktig (dekket)"] += tree_ans == t["gold"]
            stats["CoT flertall riktig (dekket)"] += maj == t["gold"]
        stats["kombinert riktig"] += (tree_ans if tree_ans is not None else maj) == t["gold"]
        detail.append({"stem": stem(t["q"])[:300], "retrieved": ret, "given": given, "find": find, "plan": plan, "val": val,
                       "tree": tree_ans, "cot": maj, "gold": t["gold"]})
    n = stats["n"]; c = max(1, stats["entydig alternativ (dekning)"])
    out = {"n": n, **{k: round(100 * v / n, 1) for k, v in stats.items() if k in (
        "find funnet", "plan funnet", "verdi regnet ut", "entydig alternativ (dekning)", "CoT flertall riktig", "CoT pass@1 (snitt)", "kombinert riktig")},
        "tre riktig, av dekket": f"{stats['tre riktig (dekket)']}/{stats['entydig alternativ (dekning)']}",
        "CoT flertall riktig, av dekket": f"{stats['CoT flertall riktig (dekket)']}/{stats['entydig alternativ (dekning)']}",
        "GPU-sekunder": round(r["secs"]), "tvunget avsluttet": r["forced"]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump({"stats": out, "detail": detail}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_mmlu_tree.json", "w"), indent=1, ensure_ascii=False)
