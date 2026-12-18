"""Pekerprotokoll for verktøyløkka: modellen peker, systemet kopierer (inspirert av pyspell).

Verktøysvaret nummererer tallene i spørsmålet (@1, @2, ...) og viser mapperens lesning med pekere. Mener modellen at
lesningen er feil, gir den sin egen med pekere:  <rretl>m=@4; a=@1; find=F</rretl>  og systemet kopierer verdiene
selv (modellen gjentar aldri et tall inn i verktøyet). Verktøysvar er maskert bort fra tapet.

Treningsspor lages fra fasit (syntetiske oppgaver med kjent binding; camel-oppgaver med verifisert lærermerking):
lesning (ærlig eller ødelagt) -> modellen sjekker hvert tall mot spørsmålet -> godtar, eller retter med pekere.
  modal run ptr_tool.py::gen          # spor + datasett /cache/rft_ptr
  modal run sft.py::train_entry --name sft12_ptr --init /cache/ckpt/sft11_tool --data /cache/rft_ptr --lr 1e-5 --epochs 1
  modal run ptr_tool.py::evaluate     # syntetisk ærlig/ødelagt, camel holdt ute, MMLU-Pro fysikk
"""
import json
import os
import random
import re
import time

import modal

import think_tool as TT
from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, vol

app = modal.App("ptr-tool")
img = TT.img.add_local_python_source("think_tool")
DATA = TT.DATA
SHORT = ("\n\nWhile thinking you can consult the rRETL physics law library: write <rretl></rretl> to get the numbers "
         "it finds in the question (@1, @2, ...), its reading of them (which number is which quantity), the asked "
         "quantity, matching laws and a computed value. The library can be wrong: check its reading against the "
         "question. If it is wrong, give your own reading with pointers, for example <rretl>m=@2; a=@1; find=F</rretl>; "
         "the library copies the values itself.")
PREFILL = TT.PREFILL
AFTER = TT.AFTER


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=1800)
def embed():
    return TT.embed.local()


@app.function(image=img, cpu=2, memory=8192, timeout=1800)
def mmlu():
    return TT.mmlu.local()


@app.function(image=img, volumes={"/cache": vol}, cpu=4, memory=16384, timeout=3600)
def build(selected, out, n_replay=1000):
    return TT.build.local(selected, out, n_replay=n_replay)


def _data():
    """Som think_tool._data, men med denne appens funksjoner."""
    TT.embed, TT.mmlu = embed, mmlu
    out = TT._data()
    TT._widen.done = True          # mapper.prepare har allerede utvidet områdene (som i containerne: én gang)
    return out


def parse_call(call):
    find = re.search(r"find\s*=\s*([A-Za-z_][A-Za-z_0-9]*)", call)
    binds = {v: int(k) for v, k in re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*=\s*@\s*(\d+)", call)}
    return (find.group(1) if find else None), binds


def tool_text(rd, text, find=None, binds=None):
    """Som think_tool.tool_text, men med nummererte tall og pekere; binds = modellens egen lesning {var: @k}."""
    from mapper import numbers, solve_with
    from physlib import LAWS, VARS
    TT._widen()
    nums = numbers(text)
    vals = [x for _, _, x, _ in nums]
    lit = [text[s:e].strip() for s, e, _, _ in nums]
    ls = rd["ls"]
    numline = ", ".join(f"@{i + 1} = {l}" for i, l in enumerate(lit)) or "none"
    if binds:
        given, gidx, bad = {}, {}, []
        for v, k in binds.items():
            if v in VARS and 1 <= k <= len(vals) and v not in given:
                given[v] = vals[k - 1]; gidx[v] = k
            else:
                bad.append(f"{v}=@{k}")
        f = find if find in VARS else (rd["tg"][0] if rd["tg"] else None)
        val, plan = solve_with(given, f, text, scorer=lambda pp, n: ls.get(n, -9)) if given and f else (None, None)
        head = "reading: yours (pointers)" + (f"; ignored: {', '.join(bad)}" if bad else "")
        conf = None
    else:
        sv = rd["spans"][:len(vals)]
        tg = [find] if find in VARS else rd["tg"]
        base = [c[0] for c in sv]
        trials = [base] + [[c[1] if i == k else base[i] for i, c in enumerate(sv)] for k in range(len(sv))]
        first, n_try = None, 0
        for f_, a in [(f_, a) for f_ in tg for a in trials][:6]:
            given, gidx = {}, {}
            for i, (x, v) in enumerate(zip(vals, a)):
                if v and v not in given:
                    given[v] = x; gidx[v] = i + 1
            val, plan = solve_with(given, f_, text, scorer=lambda pp, n: ls.get(n, -9))
            if first is None:
                first = (given, gidx, f_, val, plan, 0)
            if val is not None:
                first = (given, gidx, f_, val, plan, n_try); break
            n_try += 1
        given, gidx, f, val, plan, used = first if first else ({}, {}, None, None, None, 0)
        conf = "low" if val is None else ("high" if used == 0 else "medium")
        head = "reading: the library's"
    g = ", ".join(f"{v} = @{gidx[v]} ({lit[gidx[v] - 1]}, {VARS[v][0]})" for v in given) or "none"
    fs = f"{f} ({VARS[f][0]}, {VARS[f][1]})" if f in VARS else "not found in the library"
    names = plan or sorted(ls, key=ls.get, reverse=True)[:3]
    laws = "; ".join(f"{n}: {LAWS[n]}" for n in names)
    vs = f"{f} = {val:.4g} {VARS[f][1]}" if val is not None else "none (no chain of laws connects these givens to the asked quantity)"
    out = f"\n<rretl_result>\nnumbers: {numline}\n{head}\ngiven: {g}\nfind: {fs}\nlaws: {laws}\nvalue: {vs}\n"
    return out + (f"confidence: {conf}\n" if conf else "") + "</rretl_result>\n", val


def _job(args):
    rd, text, find, binds = args
    try:
        return tool_text(rd, text, find, binds)[0]
    except Exception as e:
        return f"\n<rretl_result>\nerror: {type(e).__name__}\n</rretl_result>\n"


def truth_binds(text, given):
    """{var: @k} ved å finne hvert gitt tall i teksten (syntetiske oppgaver, SI-enheter)."""
    from mapper import close, numbers
    vals = [x for _, _, x, _ in numbers(text)]
    out = {}
    for v, x in given.items():
        ks = [k for k, y in enumerate(vals) if close(y, x, 1e-3)]
        if len(ks) != 1:
            return None
        out[v] = ks[0] + 1
    return out


def reading_ok(rd, text, binds, target):
    from mapper import numbers
    n = len(numbers(text))
    base = [c[0] if c else None for c in rd["spans"][:n]]
    mine = {v: k for k, v in enumerate(base, 1) if v}
    return (rd["tg"] and rd["tg"][0] == target) and all(mine.get(v) == k for v, k in binds.items())


def make_trace(prompt, text, rd, binds, target, gold_check):
    """Mal-spor: les -> sjekk hvert tall -> godta eller rett med pekere. None hvis verktøyet ikke gir riktig verdi."""
    from mapper import numbers
    from physlib import VARS
    lit = [text[s:e].strip() for s, e, _, _ in numbers(text)]
    r1, v1 = tool_text(rd, text)
    check = ("Checking the reading against the question: "
             + "; ".join(f"{VARS[v][0]} is {lit[k - 1]} (@{k})" for v, k in sorted(binds.items(), key=lambda t: t[1]))
             + f"; the question asks for {VARS[target][0]}.")
    segs = [[PREFILL, 1], [r1 + AFTER, 0]]
    if reading_ok(rd, text, binds, target) and v1 is not None and gold_check(v1):
        segs.append([f"\n{check} This matches the reading, so {target} = {v1:.4g} {VARS[target][1]}.\n</think>\n\n"
                     f"The final answer is \\boxed{{{v1:.4g}}}.", 1])
        return segs, "godtar"
    call = "; ".join(f"{v}=@{k}" for v, k in sorted(binds.items(), key=lambda t: t[1])) + f"; find={target}"
    r2, v2 = tool_text(rd, text, target, binds)
    if v2 is None or not gold_check(v2):
        return None, None
    segs += [[f"\n{check} The reading does not match this, so I will give the library my own reading.\n<rretl>{call}</rretl>", 1],
             [r2 + AFTER, 0],
             [f"\nWith my reading, {target} = {v2:.4g} {VARS[target][1]}.\n</think>\n\nThe final answer is \\boxed{{{v2:.4g}}}.", 1]]
    return segs, "retter"


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", cpu=16, memory=65536, timeout=5400)
def sample(model_path, items, rds, k=2, max_total=3072, max_calls=3, temp=0.7, tag=None, chunk=300, tool=True):
    """Som think_tool.sample_tool (uten prefill), men verktøykall kan inneholde pekere."""
    import multiprocessing as mp
    from vllm import LLM, SamplingParams
    vol.reload()
    TT._widen()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0,
              max_num_seqs=512, enable_prefix_caching=True)
    pool = mp.get_context("fork").Pool(15)
    os.makedirs("/cache/tool_runs", exist_ok=True)
    allres, calls_ptr, example = [], 0, ""
    for c0 in range(0, len(items), chunk):
        path = f"/cache/tool_runs/{tag}_{c0 // chunk}.json" if tag else None
        if path and os.path.exists(path):
            allres += json.load(open(path)); continue
        idxs = list(range(c0, min(len(items), c0 + chunk)))
        prompts = {i: chatml(items[i]["prompt"] + (SHORT if tool else "")) for i in idxs}
        st = [{"i": i, "segs": [], "text": "", "calls": 0, "done": False, "ntok": 0, "call_now": False, "find": None,
               "binds": None, "asked": set()} for i in idxs for _ in range(k)]
        for rnd in range(max_calls + 2):
            need = [s for s in st if s.get("call_now")]
            if need:
                key = lambda s: (s["find"], tuple(sorted((s["binds"] or {}).items())))
                fresh = [s for s in need if key(s) not in s["asked"]]
                res = dict(zip(map(id, fresh), pool.map(_job, [(rds[items[s["i"]].get("rkey", items[s["i"]]["text"])],
                                                                 items[s["i"]]["text"], s["find"], s["binds"]) for s in fresh], chunksize=8)))
                for s in need:
                    r = res[id(s)] + AFTER if id(s) in res else TT.REPEAT
                    s["asked"].add(key(s)); s["segs"].append([r, 0]); s["text"] += r; s["call_now"] = False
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
                if c.finish_reason == "stop" and c.stop_reason == "</rretl>" and s["calls"] < max_calls and s["ntok"] < max_total - 64:
                    seg = c.text + "</rretl>"
                    call = c.text[c.text.rfind("<rretl>") + 7:] if "<rretl>" in c.text else ""
                    s["find"], s["binds"] = parse_call(call)
                    calls_ptr += bool(s["binds"])
                    s["segs"].append([seg, 1]); s["text"] += seg; s["calls"] += 1; s["call_now"] = True
                else:
                    s["segs"].append([c.text, 1]); s["text"] += c.text; s["done"] = True
        res = []
        for s in st:
            it = items[s["i"]]
            res.append({"i": s["i"], "ok": TT.grade(it, s["text"]), "calls": s["calls"], "ntok": s["ntok"],
                        "ptr": any(tr and re.search(r"<rretl>[^<]*@\d", t) for t, tr in s["segs"]),
                        "tool_ok": TT.tool_was_right(it, s["segs"]), "boxed": TT.last_boxed(s["text"].split("</think>")[-1])})
        example = example or (st[0]["text"][:3000] if st else "")
        allres += res
        if path:
            json.dump(res, open(path, "w")); vol.commit()
        print(f"bit {c0 // chunk}: {len(res)} spor, {sum(r['ok'] for r in res)} riktige, {time.time() - t0:.0f}s", flush=True)
    pool.close()
    return {"res": allres, "secs": time.time() - t0, "pointer_calls": calls_ptr, "example": example}


@app.local_entrypoint()
def gen(n_syn: int = 600, n_camel: int = 1000, n_old: int = 400, out: str = "/cache/rft_ptr"):
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = TT._readings(real, syn, others, lib)
    from mapper import close
    from physlib import VARS
    TT._widen()
    sel, stats = [], {}
    for j, p in enumerate(pool_syn[1400:1400 + n_syn]):
        q = p["q"]; b = truth_binds(q, p["given"])
        if not b or p["target"] not in VARS:
            continue
        rd = TT.corrupt(rds[q], 50_000 + j) if j % 2 == 0 else rds[q]
        segs, how = make_trace(q + SYSTEM_SUFFIX, q, rd, b, p["target"], lambda v: close(v, p["answer"], 0.02))
        stats[f"syn {how}"] = stats.get(f"syn {how}", 0) + 1
        if segs:
            sel.append({"prompt": q + SYSTEM_SUFFIX + SHORT, "segs": segs})
    camel = [it for it in real if it["split"] == "train"][1400:1400 + n_camel]
    for it in camel:
        if it["tgt_y"] < 0 or not any(y >= 0 for y in it["span_y"]):
            stats["camel uten merking"] = stats.get("camel uten merking", 0) + 1
            continue
        b = {lib["vars"][y]: i + 1 for i, y in enumerate(it["span_y"]) if y >= 0}
        t = lib["vars"][it["tgt_y"]]
        item = {"kind": "camel", "gold": it["a"]}
        segs, how = make_trace(it["q"] + SYSTEM_SUFFIX, it["q"], rds[it["q"]], b, t,
                               lambda v: TT.grade(item, "</think>\\boxed{" + f"{v:.4g}" + "}"))
        stats[f"camel {how}"] = stats.get(f"camel {how}", 0) + 1
        if segs:
            sel.append({"prompt": it["q"] + SYSTEM_SUFFIX + SHORT, "segs": segs})
    old = json.load(open(f"{DATA}/tool_selected_gen1.json")) + json.load(open(f"{DATA}/tool_selected_gen2.json"))
    random.Random(0).shuffle(old)
    print("spor:", json.dumps(stats, ensure_ascii=False), "valgt:", len(sel), flush=True)
    print(sel[0]["segs"][-1][0][:600] if sel else "", flush=True)
    json.dump(sel, open(f"{DATA}/ptr_selected.json", "w"))
    B = build.remote([{"prompt": s["prompt"], "segs": s["segs"]} for s in sel + old[:n_old]], out, n_replay=1000)
    print("datasett:", B, flush=True)
    json.dump({"stats": stats, "build": B, "n": len(sel)},
              open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ptr_gen.json", "w"), indent=1, ensure_ascii=False)


@app.local_entrypoint()
def evaluate(model: str = "/cache/ckpt/sft12_ptr", k: int = 2, n_camel: int = 300, max_total: int = 3072, tag: str = "ptr"):
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = TT._readings(real, syn, others, lib)
    sets, rsub = {}, dict(rds)
    sets["syntetisk, ødelagt lesning"] = []
    for j, it in enumerate(syn_test):
        q = it["p"]["q"]
        sets["syntetisk, ødelagt lesning"].append({"prompt": q + SYSTEM_SUFFIX, "text": q, "kind": "syn",
                                                  "gold": it["p"]["answer"], "rkey": q + "\u0000bad"})
        rsub[q + "\u0000bad"] = TT.corrupt(rds[q], 10_000 + j)      # samme ødeleggelse som think_tool.robust
    ev = TT._eval_sets(real, syn_test, mm, mm_items)
    sets["syntetisk, ærlig lesning"] = ev["syntetisk (200)"]
    sets["camel holdt ute"] = ev["camel holdt ute"][:n_camel]
    sets["MMLU-Pro fysikk (200)"] = ev["MMLU-Pro fysikk (200)"]
    names = list(sets)
    allitems = [it for n in names for it in sets[n]]
    R = sample.remote(model, allitems, rsub, k=k, max_total=max_total, tag=f"{tag}_{model.rstrip('/').split('/')[-1]}")
    out, pos = {}, 0
    for n in names:
        m = len(sets[n]) * k
        rs = R["res"][pos:pos + m]; pos += m
        by = {}
        for r in rs:
            by.setdefault(r["i"], []).append(r)
        o = {"riktig per spor": f"{100 * sum(r['ok'] for r in rs) / len(rs):.1f} %",
             "pekerkall": f"{100 * sum(r['ptr'] for r in rs) / len(rs):.1f} %",
             "riktig når verktøyets første verdi var feil": f"{100 * sum(r['ok'] for r in rs if not r['tool_ok']) / max(1, sum(not r['tool_ok'] for r in rs)):.1f} % "
                                                           f"(av {sum(not r['tool_ok'] for r in rs)})"}
        out[n] = o
        print(n, json.dumps(o, ensure_ascii=False), flush=True)
    print("eksempel:", R["example"][:2500])
    json.dump({"model": model, "res": out, "pointer_calls": R["pointer_calls"]},
              open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ptr_eval.json", "w"), indent=1, ensure_ascii=False)


@app.local_entrypoint()
def gate(model: str = "/cache/ckpt/sft12_ptr", k: int = 2, n_camel: int = 300, max_total: int = 3072):
    """Som think_tool.gate: porten avgjøres før generering fra lesningens konfidens (low = ikke tilby verktøyet)."""
    from collections import Counter
    real, syn, syn_test, mm, mm_items, cot, lib, pool_syn, others = _data()
    rds = TT._readings(real, syn, others, lib)
    sets = TT._eval_sets(real, syn_test, mm, mm_items)
    sets["camel holdt ute"] = sets["camel holdt ute"][:n_camel]
    items = [it for v in sets.values() for it in v]
    conf = [re.search(r"confidence: (\w+)", TT._tool_job((rds[it["text"]], it["text"], None))).group(1) for it in items]
    tagn = model.rstrip("/").split("/")[-1]
    rs_ = {it["text"]: rds[it["text"]] for it in items}
    calls = {w: sample.spawn(model, items, rs_, k=k, max_total=max_total, tool=(w == "tool"), tag=f"ptrgate_{w}_{tagn}")
             for w in ("tool", "notool")}
    R = {w: c.get()["res"] for w, c in calls.items()}
    out, start = {}, 0
    policies = {"alltid verktøy": lambda c: True, "aldri verktøy": lambda c: False,
                "port: verdi funnet (high/medium)": lambda c: c in ("high", "medium")}
    for sname, v in sets.items():
        idx = range(start, start + len(v)); start += len(v)
        o = {"konfidens": dict(Counter(conf[i] for i in idx))}
        for pn, f in policies.items():
            rs = [r for w in ("tool", "notool") for r in R[w] if r["i"] in idx and f(conf[r["i"]]) == (w == "tool")]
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
    json.dump({"model": model, "res": out}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_ptr_gate.json", "w"),
              indent=1, ensure_ascii=False)
