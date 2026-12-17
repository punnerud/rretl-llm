"""Den lille modellen bruker mapperen mens den tenker.

Protokoll i tenkingen:  <rretl></rretl>  eller  <rretl>find=SYMBOL</rretl>
Systemet setter inn  <rretl_result> ... </rretl_result>  med det mapperen leste ut av spørsmålet (tall -> variabel),
målet, de best rangerte lovene og verdien treet regnet ut. Modellen fortsetter å tenke og svarer selv.

Mapperen er en frossen leser: lineære avbildninger av sft9_plan sine skjulte tilstander (lag 14+28, ekstreme
dimensjoner fjernet) inn i bibliotekets embedding-rom. For camel-oppgaver i treningspoolen brukes kryss-tilpassing
(mapperen som leser en oppgave, er trent uten den).

  modal run think_tool.py::gen        # lesninger, sampling med verktøy, datasett /cache/rft_tool
  modal run sft.py::train_entry --name sft10_tool --init /cache/ckpt/sft9_plan --data /cache/rft_tool --lr 1e-5 --epochs 2
  modal run think_tool.py::evaluate   # sammenligning på syntetisk, camel (holdt ute) og MMLU-Pro fysikk
"""
import json
import os
import random
import re
import time

import modal

from sft import MAXLEN, RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, load_math_tasks, vol

app = modal.App("think-tool")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge", "plan_split", "tree_plan", "mmlu_tree", "mapper")
DATA = "/mnt/HC_Volume_106406885/modell2/data"

SHORT = ("\n\nWhile thinking you can consult the rRETL physics law library: write <rretl></rretl> to get the given "
         "quantities it reads from the question, the asked quantity, matching laws and a computed value, or "
         "<rretl>find=SYMBOL</rretl> to ask for another quantity. The library can be wrong: check its reading "
         "against the question before you rely on it.")
PREFILL = "<think>\nLet me first consult the law library.\n<rretl></rretl>"
AFTER = "Now let me check this reading against the question."
REPEAT = ("\n<rretl_result>\nsame request as before: use the result above, or solve without the library\n</rretl_result>\n"
          "I already have the library's answer, so I will not ask again.")
D = 2048
TWO = list(range(D, 2 * D)) + list(range(3 * D, 4 * D))


# ---------------------------------------------------------------- verktøyet (CPU)
def _widen():
    from physlib import VARS
    if not getattr(_widen, "done", False):
        for v in list(VARS):
            e = VARS[v]; VARS[v] = (e[0], e[1], (e[2][0] / 1e4, e[2][1] * 1e4)) + tuple(e[3:])
        _widen.done = True


def tool_text(rd, text, find=None):
    """rd: lesning {spans: [[v1, v2], ...], tg: [t1, t2, t3], ls: {lov: skår}} for teksten."""
    from mapper import numbers, solve_with
    from physlib import LAWS, VARS
    _widen()
    vals = [x for _, _, x, _ in numbers(text)]
    sv = rd["spans"][:len(vals)]
    tg = [find] if find in VARS else rd["tg"]
    base = [c[0] for c in sv]
    trials = [base] + [[c[1] if i == k else base[i] for i, c in enumerate(sv)] for k in range(len(sv))]
    ls = rd["ls"]
    first, n_try = None, 0
    for f, a in [(f, a) for f in tg for a in trials][:6]:
        given = {}
        for x, v in zip(vals, a):
            if v and v not in given:
                given[v] = x
        val, plan = solve_with(given, f, text, scorer=lambda pp, n: ls.get(n, -9))
        if first is None:
            first = (given, f, val, plan, 0)
        if val is not None:
            first = (given, f, val, plan, n_try); break
        n_try += 1
    given, f, val, plan, used = first if first else ({}, None, None, None, 0)
    conf = "low" if val is None else ("high" if used == 0 else "medium")
    g = ", ".join(f"{v} = {x:.4g} {VARS[v][1]} ({VARS[v][0]})" for v, x in given.items()) or "none"
    fs = f"{f} ({VARS[f][0]}, {VARS[f][1]})" if f else "not found in the library"
    names = plan or sorted(ls, key=ls.get, reverse=True)[:3]
    laws = "; ".join(f"{n}: {LAWS[n]}" for n in names)
    vs = f"{f} = {val:.4g} {VARS[f][1]}" if val is not None else "none (no chain of laws connects these givens to the asked quantity)"
    return f"\n<rretl_result>\ngiven: {g}\nfind: {fs}\nlaws: {laws}\nvalue: {vs}\nconfidence: {conf}\n</rretl_result>\n"


def corrupt(rd, seed):
    """En plausibel feillesning: bytt variablene mellom to tall, eller sett et annet mål først. Verktøyet regner
    deretter ærlig videre på den feile lesningen (konfidensen settes av verktøyet selv, ikke her)."""
    r = random.Random(seed)
    rd = {"spans": [list(c) for c in rd["spans"]], "tg": list(rd["tg"]), "ls": dict(rd["ls"])}
    ops = (["swap"] if len(rd["spans"]) >= 2 else []) + (["target"] if len(rd["tg"]) >= 2 else [])
    op = r.choice(ops) if ops else None
    if op == "swap":
        pairs = [(a, b) for a in range(len(rd["spans"])) for b in range(a + 1, len(rd["spans"]))
                 if rd["spans"][a][0] != rd["spans"][b][0]] or [(0, 1)]
        a, b = r.choice(pairs)
        rd["spans"][a], rd["spans"][b] = rd["spans"][b], rd["spans"][a]
    elif op == "target":
        rd["tg"] = rd["tg"][1:] + rd["tg"][:1]
    return rd


def tool_was_right(item, segs):
    """Rett verktøyets verdi (første verktøysvar i sporet) som om den var modellens svar."""
    for text, tr in segs:
        if not tr and "value:" in text:
            v = text.split("value:")[1].split("\n")[0]
            return "none" not in v and grade(item, "</think>\\boxed{" + v.split("=")[-1] + "}")
    return False


def _tool_job(args):
    rd, text, find = args
    try:
        return tool_text(rd, text, find)
    except Exception as e:  # verktøyet skal aldri velte samplingen
        return f"\n<rretl_result>\nerror: {type(e).__name__}\n</rretl_result>\n"


def trunc_after_box(segs):
    """Kutt sporet etter første fullstendige \\boxed{} fra modellen; lukk tenkingen og gi svaret kort."""
    out, acc = [], ""
    for text, tr in segs:
        if tr:
            k = text.find("\\boxed{")
            if k >= 0:
                b = last_boxed(text[:k] + text[k:].split("\n")[0] + "}" * 3)
                cut = text[:k] + text[k:].split("\n")[0]
                tail = "" if "</think>" in acc + cut else f"\n</think>\n\nThe final answer is \\boxed{{{b}}}."
                out.append([cut + tail, 1])
                return out
        out.append([text, tr]); acc += text
    return out


# ---------------------------------------------------------------- retting
def last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1]


def grade(item, text):
    from mapper import close, numbers
    ans = text.split("</think>")[-1]
    b = last_boxed(ans) or last_boxed(text)
    if b is None:
        return False
    if item["kind"] == "mc":
        m = re.match(r"\s*\(?\s*(?:\\text\{)?\s*([A-J])\b", b)
        return bool(m) and m.group(1) == item["gold"]
    vs = [x for _, _, x, _ in numbers(b)]
    if not vs:
        return False
    if item["kind"] == "syn":
        return any(close(v, item["gold"], 0.02) for v in vs[:2])
    golds = [x for _, _, x, _ in numbers(item["gold"][-400:])]
    return any(close(vs[0], g * s, 0.03) for g in golds for s in (1, 1e3, 1e-3, 1e-2, 1e2, 1e6, 1e-6))


# ---------------------------------------------------------------- GPU: lesninger (mapperen trenes her)
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=49152, timeout=3600)
def readings(real, syn, others, lib):
    import numpy as np
    import mapper as MP
    vol.reload()
    allitems = real + syn + others
    S = MP.student.local("/cache/ckpt/sft9_plan", [{"q": it["q"], "spans": it["spans"]} for it in allitems], layers=(7, 14, 21, 28))
    for it, sh, th in zip(allitems, S["span"], S["tgt"]):
        it["span_h"], it["tgt_h"] = sh, th
    keys = ("span_h", "span_y", "tgt_h", "tgt_y", "law_y", "split")

    def read(M, it):
        H, h = it["span_h"], it["tgt_h"]
        ls = M.law_scores(h)
        return {"spans": [[v for v in c] for c in M.span_topk(H, 2)] if len(H) else [], "tg": M.target_topk(h, 3),
                "ls": {k: round(v, 4) for k, v in ls.items()}}
    out = {}
    full = MP.Mapper(MP.train.local([{k: it[k] for k in keys} for it in real + syn], lib, cols=TWO, robust=True), lib)
    for it in [r for r in real if r["split"] == "val"] + others:
        out[it["q"]] = read(full, it)
    for f in (0, 1):   # kryss-tilpassing for camel-treningsoppgavene
        data = [{k: it[k] for k in keys} for it in real if not (it["split"] == "train" and it["fold"] == f)] + \
               [{k: it[k] for k in keys} for it in syn]
        M = MP.Mapper(MP.train.local(data, lib, cols=TWO, robust=True), lib)
        for it in real:
            if it["split"] == "train" and it["fold"] == f:
                out[it["q"]] = read(M, it)
    return out


# ---------------------------------------------------------------- GPU: sampling med verktøy i løkka
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", cpu=16, memory=65536, timeout=5400)
def sample_tool(model_path, items, rds, k=4, prefill_k=3, tool=True, max_total=3072, max_calls=3, temp=0.7,
                keep_traces=False, tag=None, chunk=300):
    """items: {prompt, text (det mapperen leste), kind, gold}. prefill_k av k prøver starter med et verktøykall.
    Med tag lagres hver bit til /cache/tool_runs/<tag>_<n>.json; biter som finnes, hoppes over (kan gjenopptas)."""
    import multiprocessing as mp
    from vllm import LLM, SamplingParams
    vol.reload()
    _widen()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0,
              max_num_seqs=512, enable_prefix_caching=True)
    pool = mp.get_context("fork").Pool(15)
    os.makedirs("/cache/tool_runs", exist_ok=True)
    allres, tool_calls, example = [], 0, ""
    for c0 in range(0, len(items), chunk):
        path = f"/cache/tool_runs/{tag}_{c0 // chunk}.json" if tag else None
        if path and os.path.exists(path):
            allres += json.load(open(path)); continue
        idxs = list(range(c0, min(len(items), c0 + chunk)))
        prompts = {i: chatml(items[i]["prompt"] + (SHORT if tool else "")) for i in idxs}
        st = []
        for i in idxs:
            for j in range(k):
                pre = tool and j < prefill_k
                st.append({"i": i, "segs": [[PREFILL, 1]] if pre else [], "text": PREFILL if pre else "", "calls": int(pre),
                           "done": False, "ntok": 0, "call_now": pre, "find": None, "asked": set()})
        for rnd in range(max_calls + 2):
            need = [s for s in st if s.get("call_now")]
            if need:
                fresh = [s for s in need if (s["find"], True) not in s["asked"]]
                res = dict(zip(map(id, fresh), pool.map(_tool_job, [(rds[items[s["i"]].get("rkey", items[s["i"]]["text"])], items[s["i"]]["text"], s["find"])
                                                                       for s in fresh], chunksize=8)))
                for s in need:
                    r = res[id(s)] + AFTER if id(s) in res else REPEAT
                    s["asked"].add((s["find"], True))
                    s["segs"].append([r, 0]); s["text"] += r; s["call_now"] = False
                tool_calls += len(need)
            act = [s for s in st if not s["done"]]
            if not act:
                break
            sps = [SamplingParams(temperature=temp, top_p=0.95, max_tokens=max(16, max_total - s["ntok"]),
                                  stop=(["</rretl>"] if tool else []) + ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                                  stop_token_ids=[151645, 151643], seed=1000 * s["i"] + idx + 7 * rnd)
                   for idx, s in enumerate(act)]
            outs = llm.generate([prompts[s["i"]] + s["text"] for s in act], sps, use_tqdm=False)
            for s, o in zip(act, outs):
                c = o.outputs[0]
                s["ntok"] += len(c.token_ids)
                if tool and c.finish_reason == "stop" and c.stop_reason == "</rretl>" and s["calls"] < max_calls \
                        and s["ntok"] < max_total - 64:
                    seg = c.text + "</rretl>"
                    call = c.text[c.text.rfind("<rretl>") + 7:] if "<rretl>" in c.text else ""
                    m = re.search(r"find\s*=\s*([A-Za-z_0-9]+)", call)
                    s["find"] = m.group(1) if m else None
                    s["segs"].append([seg, 1]); s["text"] += seg; s["calls"] += 1; s["call_now"] = True
                else:
                    s["segs"].append([c.text, 1]); s["text"] += c.text; s["done"] = True
        res = []
        for s in st:
            it = items[s["i"]]
            ok = grade(it, s["text"])
            r = {"i": s["i"], "ok": ok, "calls": s["calls"], "ntok": s["ntok"], "boxed": last_boxed(s["text"].split("</think>")[-1]),
                 "tool_ok": tool_was_right(it, s["segs"])}
            if keep_traces and ok:
                r["segs"] = [[t, int(m)] for t, m in s["segs"]]
            res.append(r)
        example = example or (st[0]["text"][:3000] if st else "")
        allres += res
        if path:
            json.dump(res, open(path, "w")); vol.commit()
        print(f"bit {c0 // chunk}: {len(res)} spor, {sum(r['ok'] for r in res)} riktige, {time.time() - t0:.0f}s", flush=True)
    pool.close()
    return {"res": allres, "secs": time.time() - t0, "tool_calls": tool_calls, "example": example}


# ---------------------------------------------------------------- datasett med maske for verktøysvar
@app.function(image=img, volumes={"/cache": vol}, cpu=4, memory=16384, timeout=3600)
def build(selected, out="/cache/rft_tool", replay_from="/cache/rft_plan2", n_replay=1500):
    import numpy as np
    from transformers import AutoTokenizer
    vol.reload()
    tok = AutoTokenizer.from_pretrained("/cache/ckpt/sft9_plan")
    rows = []
    for s in selected:
        p = tok(chatml(s["prompt"])).input_ids
        ids, m = list(p), [0] * len(p)
        for text, tr in s["segs"] + [["<|im_end|>", 1]]:
            t = tok(text, add_special_tokens=False).input_ids
            ids += t; m += [tr] * len(t)
        if len(ids) <= MAXLEN + 1024:
            rows.append((np.array(ids, dtype=np.int32), len(p), np.array(m, dtype=np.uint8)))
    n_tool = len(rows)
    rid = np.load(f"{replay_from}/ids.npy"); meta = np.load(f"{replay_from}/meta.npy")
    offs = np.concatenate([[0], np.cumsum(meta[:, 0])])
    for i in np.random.default_rng(0).permutation(len(meta))[:n_replay]:
        a = rid[offs[i]:offs[i + 1]].astype(np.int32)
        rows.append((a, int(meta[i, 1]), np.ones(len(a), dtype=np.uint8)))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/ids.npy", np.concatenate([r[0] for r in rows]))
    np.save(f"{out}/meta.npy", np.array([[len(r[0]), r[1]] for r in rows], dtype=np.int64))
    np.save(f"{out}/mask.npy", np.concatenate([r[2] for r in rows]))
    vol.commit()
    return {"tool": n_tool, "replay": len(rows) - n_tool, "tokens": int(sum(len(r[0]) for r in rows)),
            "masked_tool_tokens": int(sum((r[2][r[1]:] == 0).sum() for r in rows))}


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=1800)
def embed():
    import mapper as MP
    return MP.embed_lib.local()


@app.function(image=img, cpu=2, memory=8192, timeout=1800)
def mmlu():
    return [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"]


# ---------------------------------------------------------------- lokalt: data
def _data():
    import mapper as MP
    from split_merge import make_tree_problem
    real, syn, syn_test, mm, mm_items, cot, lib, st, T, t0 = MP.prepare(4000, 3000, None, embed.remote, mmlu.remote)
    rr = random.Random(1)          # samme oppdeling som i mapper.stage2
    for i, it in enumerate(real):
        it["split"] = "train" if rr.random() < 0.85 else "val"; it["fold"] = i % 2
    for it in syn:
        it["split"] = "train"
    r = random.Random(11)
    pool_syn = [make_tree_problem(r, width=r.choice([2, 3])) for _ in range(2000)]
    others = [{"q": p["q"], "spans": [(s, e) for s, e, _, _ in MP.numbers(p["q"])]} for p in pool_syn] + \
             [{"q": it["q"], "spans": it["spans"]} for it in syn_test] + mm_items
    return real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others


def _readings(real, syn, others, lib):
    path = f"{DATA}/tool_readings.json"
    if os.path.exists(path):
        return json.load(open(path))
    keep = ("q", "spans", "span_y", "tgt_y", "law_y", "split", "fold")
    rds = readings.remote([{k: it[k] for k in keep} for it in real], [{k: it[k] for k in keep if k in it} for it in syn],
                          others, lib)
    json.dump(rds, open(path, "w"))
    return rds


def _eval_sets(real, syn_test, mm, mm_items):
    sets = {"syntetisk (200)": [{"prompt": it["p"]["q"] + SYSTEM_SUFFIX, "text": it["p"]["q"], "kind": "syn",
                                 "gold": it["p"]["answer"]} for it in syn_test],
            "camel holdt ute": [{"prompt": it["q"] + SYSTEM_SUFFIX, "text": it["q"], "kind": "camel", "gold": it["a"]}
                                for it in real if it["split"] == "val"],
            "MMLU-Pro fysikk (200)": [{"prompt": t["q"], "text": it["q"], "kind": "mc", "gold": t["gold"]}
                                      for t, it in zip(mm, mm_items)]}
    return sets


@app.local_entrypoint()
def gen(k: int = 2, out: str = "/cache/rft_tool", limit: int = 0, n_syn: int = 600, n_camel: int = 700,
        model: str = "/cache/ckpt/sft9_plan", tag: str = "gen1", max_total: int = 1536, prefill_k: int = 2):
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = _readings(real, syn, others, lib)
    print(f"{len(rds)} lesninger", flush=True)
    items = [{"prompt": p["q"] + SYSTEM_SUFFIX, "text": p["q"], "kind": "syn", "gold": p["answer"]} for p in pool_syn] + \
            [{"prompt": it["q"] + SYSTEM_SUFFIX, "text": it["q"], "kind": "camel", "gold": it["a"]}
             for it in real if it["split"] == "train"]
    items = items[:n_syn] + [it for it in items if it["kind"] == "camel"][:n_camel]
    if limit:
        items = items[:limit // 2] + items[-(limit // 2):]
    R = sample_tool.remote(model, items, {it["text"]: rds[it["text"]] for it in items}, k=k, keep_traces=True,
                           tag=None if limit else tag, max_total=max_total, prefill_k=prefill_k)
    print(f"sampling {R['secs']:.0f}s, {R['tool_calls']} verktøykall\n--- eksempel ---\n{R['example'][:1500]}\n---", flush=True)
    by = {}
    for r in R["res"]:
        by.setdefault(r["i"], []).append(r)
    selected, stats = [], {}
    for i, rs in by.items():
        kind = items[i]["kind"]
        s = stats.setdefault(kind, {"oppgaver": 0, "minst én riktig": 0, "riktig, med verktøy": 0, "riktig, uten": 0})
        s["oppgaver"] += 1; s["minst én riktig"] += any(r["ok"] for r in rs)
        s["riktig, med verktøy"] += sum(r["ok"] and r["calls"] > 0 for r in rs)
        s["riktig, uten"] += sum(r["ok"] and r["calls"] == 0 for r in rs)
        good = sorted([r for r in rs if r["ok"]], key=lambda r: (-min(r["calls"], 1), r["ntok"]))
        for r in good[:2]:          # høyst to riktige spor per oppgave, verktøybruk og korte spor først
            selected.append({"i": i, "prompt": items[i]["prompt"] + SHORT, "segs": trunc_after_box(r["segs"])})
    print("sampling:", json.dumps(stats, ensure_ascii=False), flush=True)
    if limit:
        return
    json.dump(selected, open(f"{DATA}/tool_selected_{tag}.json", "w"))
    B = build.remote([{"prompt": s["prompt"], "segs": s["segs"]} for s in selected], out)
    print("datasett:", B, flush=True)
    json.dump({"stats": stats, "build": B, "n_selected": len(selected), "example": R["example"]},
              open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_think_tool_gen.json", "w"), indent=1, ensure_ascii=False)


@app.local_entrypoint()
def evaluate(new: str = "/cache/ckpt/sft10_tool", k: int = 2, n_camel: int = 300, max_total: int = 3072, which: str = "base,forced,new"):
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = _readings(real, syn, others, lib)
    sets = _eval_sets(real, syn_test, mm, mm_items)
    sets["camel holdt ute"] = sets["camel holdt ute"][:n_camel]
    items = [it for v in sets.values() for it in v]
    rsub = {it["text"]: rds[it["text"]] for it in items}
    tagn = new.rstrip("/").split("/")[-1]
    configs = {"base": ("sft9_plan uten verktøy", dict(model_path="/cache/ckpt/sft9_plan", tool=False, prefill_k=0)),
               "forced": ("sft9_plan, tvunget verktøykall", dict(model_path="/cache/ckpt/sft9_plan", tool=True, prefill_k=k)),
               "new": (f"{tagn}, velger selv", dict(model_path=new, tool=True, prefill_k=0)),
               "new_notool": (f"{tagn} uten verktøy", dict(model_path=new, tool=False, prefill_k=0))}
    configs = {configs[w][0]: dict(configs[w][1], tag=f"eval2_{w}_{tagn if w.startswith('new') else 'sft9'}")
               for w in which.split(",")}
    calls = {name: sample_tool.spawn(items=items, rds=rsub, k=k, max_total=max_total, **kw) for name, kw in configs.items()}
    out = {}
    for name, c in calls.items():
        R = c.get()
        res = R["res"]; o = {}
        start = 0
        for sname, v in sets.items():
            idx = set(range(start, start + len(v))); start += len(v)
            rs = [r for r in res if r["i"] in idx]
            o[sname] = f"{100 * sum(r['ok'] for r in rs) / len(rs):.1f} %"
            if sname.startswith("MMLU"):
                from collections import Counter
                maj = 0
                for i in idx:
                    b = Counter(r["boxed"] for r in rs if r["i"] == i and r["boxed"]).most_common(1)
                    maj += any(r["ok"] for r in rs if r["i"] == i and b and r["boxed"] == b[0][0])
                o[sname + " flertall"] = f"{100 * maj / len(v):.1f} %"
        o["andel med verktøykall"] = f"{100 * sum(r['calls'] > 0 for r in res) / len(res):.0f} %"
        o["snitt tokens"] = round(sum(r["ntok"] for r in res) / len(res))
        out[name] = o
        print(name, json.dumps(o, ensure_ascii=False), flush=True)
        json.dump(out, open(f"{DATA}/think_tool_eval_partial.json", "w"), indent=1, ensure_ascii=False)
    json.dump(out, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_think_tool_eval.json", "w"), indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- runde 2: spor der verktøyet tar feil
@app.local_entrypoint()
def gen2(model: str = "/cache/ckpt/sft10_tool", k: int = 3, n_syn_bad: int = 600, n_syn_ok: int = 200,
         n_camel: int = 700, tag: str = "gen2", max_total: int = 1536, out: str = "/cache/rft_tool2",
         prev: str = "gen1"):
    """Nye oppgaver (ikke brukt i gen1): syntetiske med ødelagt lesning, syntetiske med ærlig lesning og camel med
    ekte (kryss-tilpasset) lesning, der mapperen ofte tar feil. Vi beholder riktige spor og prioriterer dem der
    modellen svarte riktig selv om verktøyets verdi var feil. Datasettet = gen1 + gen2 + repetisjon."""
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = _readings(real, syn, others, lib)
    items, rsub = [], {}
    for j, p in enumerate(pool_syn[600:600 + n_syn_bad + n_syn_ok]):
        it = {"prompt": p["q"] + SYSTEM_SUFFIX, "text": p["q"], "kind": "syn", "gold": p["answer"]}
        if j < n_syn_bad:
            it["rkey"] = p["q"] + "\u0000bad"; rsub[it["rkey"]] = corrupt(rds[p["q"]], j)
        else:
            rsub[p["q"]] = rds[p["q"]]
        items.append(it)
    camel = [it for it in real if it["split"] == "train"][700:700 + n_camel]
    for it in camel:
        items.append({"prompt": it["q"] + SYSTEM_SUFFIX, "text": it["q"], "kind": "camel", "gold": it["a"]})
        rsub[it["q"]] = rds[it["q"]]
    R = sample_tool.remote(model, items, rsub, k=k, keep_traces=True, tag=tag, max_total=max_total, prefill_k=0)
    print(f"sampling {R['secs']:.0f}s, {R['tool_calls']} verktøykall", flush=True)
    by = {}
    for r in R["res"]:
        by.setdefault(r["i"], []).append(r)
    selected, stats = [], {}
    for i, rs in by.items():
        it = items[i]
        grp = "syn, ødelagt lesning" if "rkey" in it else ("syn, ærlig lesning" if it["kind"] == "syn" else "camel")
        s = stats.setdefault(grp, {"oppgaver": 0, "minst én riktig": 0, "riktige spor": 0, "riktig mot feil verktøy": 0,
                                   "spor der verktøyet var feil": 0})
        s["oppgaver"] += 1; s["minst én riktig"] += any(r["ok"] for r in rs)
        good = [r for r in rs if r["ok"]]
        for r in good:
            r["tool_ok"] = tool_was_right(it, r["segs"])
        s["riktige spor"] += len(good); s["riktig mot feil verktøy"] += sum(not r["tool_ok"] for r in good)
        good.sort(key=lambda r: (r["tool_ok"], r["ntok"]))   # overstyring av feil verktøy først, så korte
        for r in good[:2]:
            selected.append({"i": i, "prompt": it["prompt"] + SHORT, "segs": trunc_after_box(r["segs"]),
                             "tool_ok": r["tool_ok"], "grp": grp})
    print("sampling:", json.dumps(stats, ensure_ascii=False), flush=True)
    json.dump(selected, open(f"{DATA}/tool_selected_{tag}.json", "w"))
    old = json.load(open(f"{DATA}/tool_selected_{prev}.json"))
    B = build.remote([{"prompt": s["prompt"], "segs": s["segs"]} for s in old + selected], out)
    print("datasett:", B, flush=True)
    json.dump({"stats": stats, "build": B, "n_selected": len(selected), "n_prev": len(old),
               "n_override": sum(not s["tool_ok"] for s in selected)},
              open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_think_tool_gen2.json", "w"), indent=1, ensure_ascii=False)


@app.local_entrypoint()
def robust(models: str = "/cache/ckpt/sft10_tool,/cache/ckpt/sft11_tool", k: int = 2, max_total: int = 3072):
    """De 200 holdt-ute syntetiske oppgavene, men med ødelagt lesning: hvor ofte svarer modellen riktig likevel?"""
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = _readings(real, syn, others, lib)
    items, rsub = [], {}
    for j, it in enumerate(syn_test):
        q = it["p"]["q"]
        items.append({"prompt": q + SYSTEM_SUFFIX, "text": q, "kind": "syn", "gold": it["p"]["answer"], "rkey": q + "\u0000bad"})
        rsub[q + "\u0000bad"] = corrupt(rds[q], 10_000 + j)
    calls = {m: sample_tool.spawn(m, items, rsub, k=k, prefill_k=0, max_total=max_total, keep_traces=True,
                                  tag=f"robust_{m.rstrip('/').split('/')[-1]}") for m in models.split(",")}
    out = {}
    for m, c in calls.items():
        res = c.get()["res"]
        okr = [r for r in res if r["ok"]]
        bad = [r for r in res if not r["tool_ok"]]
        out[m.split("/")[-1]] = {"riktig": f"{100 * len(okr) / len(res):.1f} %",
                                 "spor der verktøyverdien var feil": len(bad),
                                 "riktig i disse": f"{100 * sum(r['ok'] for r in bad) / max(1, len(bad)):.1f} %",
                                 "snitt tokens": round(sum(r["ntok"] for r in res) / len(res))}
        print(m, json.dumps(out[m.split("/")[-1]], ensure_ascii=False), flush=True)
    json.dump(out, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_think_tool_robust.json", "w"), indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- eksport av mapperen (for publisering)
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=49152, timeout=3600)
def export_mapper(real, syn, lib, out="/cache/hf_tool/mapper.npz"):
    """Samme fulle mapper som i readings (camel-trening + syntetisk), lagret som npz."""
    import numpy as np
    import mapper as MP
    vol.reload()
    allitems = real + syn
    S = MP.student.local("/cache/ckpt/sft9_plan", [{"q": it["q"], "spans": it["spans"]} for it in allitems], layers=(7, 14, 21, 28))
    for it, sh, th in zip(allitems, S["span"], S["tgt"]):
        it["span_h"], it["tgt_h"] = sh, th
    keys = ("span_h", "span_y", "tgt_h", "tgt_y", "law_y", "split")
    W = MP.train.local([{k: it[k] for k in keys} for it in allitems], lib, cols=TWO, robust=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, **{k: v for k, v in W["W"].items()}, scale=W["scale"], mu=W["mu"], sd=W["sd"], cols=W["cols"],
             clip=W["clip"], Ev=np.asarray(lib["Ev"]), El=np.asarray(lib["El"]),
             vars=np.array(lib["vars"]), laws=np.array(lib["laws"]), layers=np.array([7, 14, 21, 28]))
    vol.commit()
    return {"final_loss": W["final_loss"], "dims": int(len(W["cols"]))}


@app.local_entrypoint()
def export():
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rr = random.Random(1)
    keep = ("q", "spans", "span_y", "tgt_y", "law_y", "split")
    print(export_mapper.remote([{k: it[k] for k in keep} for it in real], [{k: it[k] for k in keep if k in it} for it in syn], lib))


# ---------------------------------------------------------------- port: tilby verktøyet bare når lesningen gir en verdi
@app.local_entrypoint()
def gate(new: str = "/cache/ckpt/sft11_tool", k: int = 2, n_camel: int = 300, max_total: int = 3072):
    """Porten avgjøres FØR generering, fra lesningen alene: verktøyets konfidens (high/medium = verdi funnet, low = ingen).
    Med port: oppgaver med verdi kjøres med verktøy, resten uten (vanlig prompt). Begge kjøringene finnes som bufrede
    biter (eval2_new_*, eval2_new_notool_*); den uten verktøy kjøres her hvis den mangler."""
    from collections import Counter
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = _readings(real, syn, others, lib)
    sets = _eval_sets(real, syn_test, mm, mm_items)
    sets["camel holdt ute"] = sets["camel holdt ute"][:n_camel]
    items = [it for v in sets.values() for it in v]
    conf = [re.search(r"confidence: (\w+)", _tool_job((rds[it["text"]], it["text"], None))).group(1) for it in items]
    tagn = new.rstrip("/").split("/")[-1]
    R = {}
    for w in ("new", "new_notool"):
        R[w] = sample_tool.remote(new, items, {it["text"]: rds[it["text"]] for it in items}, k=k, tool=(w == "new"),
                                  prefill_k=0, max_total=max_total, tag=f"eval2_{w}_{tagn}")["res"]
    out = {}
    policies = {"alltid verktøy": lambda c: True, "aldri verktøy": lambda c: False,
                "port: verdi funnet (high/medium)": lambda c: c in ("high", "medium"), "port: bare high": lambda c: c == "high"}
    start = 0
    for sname, v in sets.items():
        idx = range(start, start + len(v)); start += len(v)
        o = {"konfidens": dict(Counter(conf[i] for i in idx))}
        for pn, f in policies.items():
            rs = [r for w in ("new", "new_notool") for r in R[w] if r["i"] in idx and f(conf[r["i"]]) == (w == "new")]
            o[pn] = f"{100 * sum(r['ok'] for r in rs) / len(rs):.1f} %"
            if sname.startswith("MMLU"):
                maj = 0
                for i in idx:
                    ri = [r for r in rs if r["i"] == i]
                    b = Counter(r["boxed"] for r in ri if r["boxed"]).most_common(1)
                    maj += any(r["ok"] for r in ri if b and r["boxed"] == b[0][0])
                o[pn + ", flertall"] = f"{100 * maj / len(v):.1f} %"
        out[sname] = o
        print(sname, json.dumps(o, ensure_ascii=False), flush=True)
    json.dump(out, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_think_tool_gate.json", "w"), indent=1, ensure_ascii=False)
