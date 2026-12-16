"""rRETL som beslutningstre, med søk først.

Tre måter å lage planen (hvilke lover) på, de samme 200 testoppgavene (frø 0) og samme utførelse
(parallelle sub-LLM-er per bølge, hvert delsvar validert mot sin lov):
  rag       : BM25-søk henter de 12 mest relevante lovene; LLM-en planlegger bare med dem.
  tree_llm  : beslutningstre. Start i målet; for hver ukjent størrelse får LLM-en et lite flervalgsspørsmål
              (hvilken av opptil 4 kandidatlover?). Blindvei -> gå tilbake og prøv neste kandidat.
  tree_rule : samme tre, men en fast regel (søkerangering) velger i stedet for LLM-en (kontroll).

  modal run tree_plan.py --model /cache/ckpt/sft9_plan
"""
import collections
import json
import math
import random
import re
import time

import modal

from plan_split import normalize_name, waves_from_plan
from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, vol
from split_merge import FORCE_MATH, STOP, TOL, boxed, close, consts_txt, make_tree_problem, parse_num, question

app = modal.App("tree-plan")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge", "plan_split")


# ---------- søk (BM25 over lovnavn + variabelbeskrivelser) ----------
def _tok(s):
    return re.findall(r"[a-z]+", s.lower())


_IDX = None


def _index():
    global _IDX
    if _IDX is None:
        from physlib import LIB, VARS
        docs = {n: _tok(n.replace("_", " ") + " " + " ".join(VARS[v][0] for v in L.vars)) for n, L in LIB.items()}
        df = collections.Counter(w for d in docs.values() for w in set(d))
        N = len(docs)
        idf = {w: math.log((N - c + .5) / (c + .5) + 1) for w, c in df.items()}
        _IDX = (docs, idf, sum(map(len, docs.values())) / N)
    return _IDX


def bm25(q, name, k1=1.2, b=.75):
    docs, idf, avg = _index()
    d = docs[name]; tf = collections.Counter(d)
    return sum(idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg)) for w in set(q) if w in tf)


def retrieve(text, k):
    from physlib import LIB
    q = _tok(text)
    return sorted(LIB, key=lambda n: -bm25(q, n))[:k]


def _desc(v):
    from physlib import VARS
    return VARS[v][0].replace("the ", "")


def library_text(names):
    from physlib import LAWS, LIB, VARS
    laws = "\n".join(f"- {n}: {LAWS[n]}" for n in names)
    vs = sorted({v for n in names for v in LIB[n].vars}, key=list(VARS).index)
    gl = "; ".join(f"{s} = {_desc(s)} ({VARS[s][1]})" for s in vs)
    return f"Library of physics laws (name: equation):\n{laws}\nVariables: {gl}. Constants: g, ke, G, Rg, pi."


def rag_prompt(q, k=12):
    return (f"{library_text(retrieve(q, k))}\n\nYour job is ONLY to choose laws from the library, not to solve the problem. "
            "Do not compute any numbers. Use the exact law names from the library (e.g. newton2, vel_acc).\n\n"
            f"Problem: {q}\n"
            "Briefly identify the target law and which of its inputs must come from other laws, then give the exact "
            "law names as a comma-separated list within \\boxed{}.")


# ---------- beslutningstre ----------
def node_prompt(p, u, cands, known):
    from physlib import LAWS, LIB
    opts = "\n".join(f"{'ABCD'[i]}. {n}: {LAWS[n]}  ({'; '.join(f'{v} = {_desc(v)}' for v in LIB[n].vars)})"
                     for i, n in enumerate(cands))
    kn = ", ".join(_desc(v) for v in sorted(known))
    return (f"Problem: {p['q']}\n\nWe are building a solution plan one step at a time. We now need {_desc(u)} ({u}). "
            f"Known so far: {kn}.\nWhich law should be used to find {_desc(u)}?\n{opts}\n\n"
            "Choose the law whose other quantities are given in the problem or can be found from it. Do not compute "
            "any numbers. Answer with the letter only, within \\boxed{}.")


def tree_search(p, use_llm=True, max_depth=3, k_cand=4, ask_margin=None, scorer=None):
    """Generator: yield-er et nodespørsmål og mottar valgt indeks (eller None). Returnerer (lovnavn | None, statistikk)."""
    from physlib import LIB
    given = frozenset(p["given"]); qtok = _tok(p["q"])
    st = {"kall": 0, "tilbakesteg": 0}

    def solve_var(u, path, used, resolved, depth):
        if depth > max_depth:
            return None
        cands = [n for n, L in LIB.items() if u in L.vars and n not in used and not (set(L.vars) & path)]
        S = (lambda n: scorer(p, n)) if scorer else (lambda n: bm25(qtok, n))
        cands = sorted(cands, key=lambda n: -S(n))[:k_cand]
        if not cands:
            return None
        order = list(cands)
        sc = [S(c) for c in cands]
        uncertain = len(cands) > 1 and (ask_margin is None or (sc[0] - sc[1]) / max(sc[0], 1e-9) < ask_margin)
        if use_llm and uncertain:
            st["kall"] += 1
            i = yield node_prompt(p, u, cands, given | resolved)
            if i is not None and 0 <= i < len(cands):
                order = [cands[i]] + [c for c in cands if c != cands[i]]
        for j, n in enumerate(order):
            if j > 0:
                st["tilbakesteg"] += 1
            u2, r2, ok = used | {n}, resolved, True
            for v in LIB[n].vars:
                if v == u or v in given or v in r2:
                    continue
                res = yield from solve_var(v, path | {u}, u2, r2, depth + 1)
                if res is None:
                    ok = False; break
                u2, r2 = res
            if ok:
                return u2, r2 | {u}
        return None

    res = yield from solve_var(p["target"], frozenset(), frozenset(), frozenset(), 0)
    return (sorted(res[0]) if res else None), st


def run_tree_local(probs, use_llm=False, scorer=None):
    out = []
    for p in probs:
        g = tree_search(p, use_llm, scorer=scorer)
        try:
            while True:
                next(g)
        except StopIteration as e:
            out.append(e.value)
    return out


# ---------- embedding-rangering (ingen LLM-valg): tekst -> lover/variabler ----------
class EmbScorer:
    """Rangerer kandidatlover med embeddings (BAAI/bge-small-en-v1.5).
    mode='law' : cos(oppgavetekst, lovbeskrivelse)
    mode='vars': snitt over lovens variabler av max cos(variabelbeskrivelse, setningsdel i oppgaven)
                 (er størrelsene loven trenger nevnt i teksten?)
    mode='mix' : vars + normalisert BM25"""
    def __init__(self, mode="vars", device="cpu", model="BAAI/bge-small-en-v1.5"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from physlib import LIB, VARS
        self.torch, self.mode, self.device = torch, mode, device
        self.tok = AutoTokenizer.from_pretrained(model); self.m = AutoModel.from_pretrained(model).to(device).eval()
        self.law = dict(zip(LIB, self.embed([f"{n.replace('_', ' ')}: " + "; ".join(VARS[v][0] for v in LIB[n].vars) for n in LIB])))
        self.var = dict(zip(VARS, self.embed([VARS[v][0] for v in VARS])))
        self.cache = {}

    def embed(self, texts, query=False):
        torch = self.torch; out = []
        pre = "Represent this sentence for searching relevant passages: " if query else ""
        for i in range(0, len(texts), 64):
            b = self.tok([pre + t for t in texts[i:i + 64]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.m(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h, dim=-1))
        return list(torch.cat(out))

    def _problem(self, q):
        if q not in self.cache:
            parts = [x.strip() for x in re.split(r"[,.;?]| and ", q) if len(x.strip()) > 3]
            self.cache[q] = (self.embed([q], query=True)[0], self.torch.stack(self.embed(parts)))
        return self.cache[q]

    def __call__(self, p, n):
        from physlib import LIB
        qv, parts = self._problem(p["q"])
        if self.mode == "law":
            return float(qv @ self.law[n])
        vs = [v for v in LIB[n].vars]
        sc = sum(float((parts @ self.var[v]).max()) for v in vs) / len(vs)
        if self.mode == "mix":
            sc += 0.05 * bm25(_tok(p["q"]), n)
        return sc


# ---------- GPU: planlegging + utførelse ----------
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def run(model_path, probs, max_plan=4, max_retry=3, think=2048, answer=256, modes=("rag", "tree_llm", "tree_rule")):
    from physlib import LIB
    from vllm import LLM, SamplingParams

    vol.reload()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0, max_num_seqs=512)
    t0 = time.time()
    n = len(probs)

    def gen_forced(raw, max_tokens, force, extra=64):
        prompts = [chatml(p) for p in raw]
        outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_tokens, **STOP))
        texts = [o.outputs[0].text for o in outs]; ntok = [len(o.outputs[0].token_ids) for o in outs]
        cut = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length" or "\\boxed{" not in texts[i]]
        if cut:
            tail = lambda t: ("" if "</think>" in t else "\n</think>\n\n") + force
            cont = [prompts[i] + texts[i] + tail(texts[i]) for i in cut]
            for i, o in zip(cut, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=extra, **STOP))):
                texts[i] += tail(texts[i]) + o.outputs[0].text; ntok[i] += len(o.outputs[0].token_ids)
        return texts, ntok

    def gen_solve(qs):
        prompts = [chatml(q + SYSTEM_SUFFIX) for q in qs]
        outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=think, **STOP))
        texts = [o.outputs[0].text for o in outs]; ntok = [len(o.outputs[0].token_ids) for o in outs]
        forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
        if forced:
            cont = []
            for i in forced:
                if "</think>" not in texts[i]:
                    texts[i] += FORCE_MATH
                cont.append(prompts[i] + texts[i])
            for i, o in zip(forced, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=answer, **STOP))):
                texts[i] += o.outputs[0].text; ntok[i] += len(o.outputs[0].token_ids)
        return texts, ntok

    def parse_names(t):
        b = boxed(t.split("</think>")[-1]) or ""
        return [normalize_name(re.sub(r"\\text\{([^}]*)\}", r"\1", x).strip()) for x in re.split(r"[,;]", b.replace("\\_", "_")) if x.strip()]

    plans, info = {}, {}

    # 1) RAG: planlegg med de 12 hentede lovene (maks max_plan forsøk, gjennomførbarhet sjekkes)
    names_rag = [None] * n; tok_rag = [0] * n; pend = list(range(n)) if "rag" in modes else []
    for _ in range(max_plan):
        if not pend:
            break
        texts, ntok = gen_forced([rag_prompt(probs[i]["q"]) for i in pend], 1024, "The needed laws are \\boxed{")
        nxt = []
        for i, t, nt in zip(pend, texts, ntok):
            tok_rag[i] += nt
            nm = parse_names(t)
            if waves_from_plan(nm, probs[i]["given"], probs[i]["target"]) is None:
                nxt.append(i)
            else:
                names_rag[i] = [x for x in dict.fromkeys(nm) if x in LIB]
        pend = nxt
    if "rag" in modes:
        plans["rag"] = names_rag; info["rag"] = {"plan-tokens": tok_rag}

    # 2) Beslutningstre med LLM i nodene (alle oppgaver i parallell, ett nodespørsmål per runde).
    #    tree_hybrid_X: LLM-en spørres bare når søkets to beste kandidater er nesten like (relativ margin < X).
    for mode in [m for m in modes if m.startswith("tree_llm") or m.startswith("tree_hybrid")]:
        margin = float(mode.split("_")[-1]) if mode.startswith("tree_hybrid") else None
        gens = [tree_search(p, use_llm=True, ask_margin=margin) for p in probs]
        res = [None] * n; pending = {}; node_tok = [0] * n
        for i, g in enumerate(gens):
            try:
                pending[i] = next(g)
            except StopIteration as e:
                res[i] = e.value
        while pending:
            idx = list(pending)
            texts, ntok = gen_forced([pending[i] for i in idx], 512, "The answer is \\boxed{", extra=8)
            nxt = {}
            for i, t, nt in zip(idx, texts, ntok):
                node_tok[i] += nt
                m = re.search(r"[A-D]", boxed(t.split("</think>")[-1]) or "")
                try:
                    nxt[i] = gens[i].send("ABCD".index(m.group()) if m else None)
                except StopIteration as e:
                    res[i] = e.value
            pending = nxt
        plans[mode] = [r[0] for r in res]
        info[mode] = {"kall": [r[1]["kall"] for r in res], "tilbakesteg": [r[1]["tilbakesteg"] for r in res], "plan-tokens": node_tok}

    # 3) Samme tre med fast regel (kontroll)
    if "tree_rule" in modes:
        rr = run_tree_local(probs, use_llm=False)
        plans["tree_rule"] = [r[0] for r in rr]
        info["tree_rule"] = {"tilbakesteg": [r[1]["tilbakesteg"] for r in rr]}

    # utførelse: parallelle sub-LLM-er per bølge, validering mot loven (samme som plan_split.py)
    jobs = []  # (mode, pi, waves)
    for mode, pl in plans.items():
        for pi, nm in enumerate(pl):
            w = waves_from_plan(nm, probs[pi]["given"], probs[pi]["target"]) if nm else None
            if w:
                jobs.append((mode, pi, w))
    env = {(m, pi): dict(probs[pi]["given"]) for m, pi, _ in jobs}
    for wi in range(max(len(w) for _, _, w in jobs)):
        pending = [(m, pi, name, u) for m, pi, w in jobs if wi < len(w) for name, u in w[wi]]
        for attempt in range(max_retry + 1):
            if not pending:
                break
            qs = [question({v: env[(m, pi)][v] for v in LIB[name].vars if v != u}, u) + consts_txt([name]) for m, pi, name, u in pending]
            texts, _ = gen_solve(qs)
            nxt = []
            for (m, pi, name, u), t in zip(pending, texts):
                v = parse_num(boxed(t)); e = dict(env[(m, pi)]); e[u] = v if v is not None else float("nan")
                try:
                    ok = v is not None and abs(LIB[name].resid(e)) <= TOL
                except Exception:
                    ok = False
                env[(m, pi)][u] = e[u]
                if not ok and attempt < max_retry:
                    nxt.append((m, pi, name, u))
            pending = nxt
    final = {m: [env[(m, pi)].get(probs[pi]["target"]) if (m, pi) in env else None for pi in range(n)] for m in plans}
    return {"plans": plans, "final": final, "info": info, "secs": time.time() - t0}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft9_plan", n: int = 200, seed: int = 0, modes: str = "rag,tree_llm,tree_rule", tag: str = ""):
    from physlib import LIB
    rng = random.Random(seed)
    probs = [make_tree_problem(rng, width=rng.choice([2, 3])) for _ in range(n)]  # samme 200 testoppgaver
    true = [{x for w in p["waves"] for x, _ in w} for p in probs]
    print("søk top-12 inneholder alle riktige lover:", sum(t <= set(retrieve(p["q"], 12)) for p, t in zip(probs, true)) / n * 100, "%")
    r = run.remote(model, probs, modes=tuple(modes.split(",")))
    gold = [p["answer"] for p in probs]
    out = {}
    for m, pl in r["plans"].items():
        ok = [nm is not None and waves_from_plan(nm, p["given"], p["target"]) is not None for nm, p in zip(pl, probs)]
        st = {"gjennomførbar plan %": round(100 * sum(ok) / n, 1),
              "nøyaktig riktige lover %": round(100 * sum(nm is not None and set(nm) == t for nm, t in zip(pl, true)) / n, 1),
              "lover per plan": round(sum(len(nm) for nm, o in zip(pl, ok) if o) / max(1, sum(ok)), 2),
              "riktig sluttsvar %": round(100 * sum(close(f, g) for f, g in zip(r["final"][m], gold)) / n, 1)}
        for k, v in r["info"][m].items():
            st[f"{k} (snitt)"] = round(sum(v) / n, 2)
        out[m] = st
        print(m, json.dumps(st, ensure_ascii=False))
    print("GPU-sekunder:", round(r["secs"]))
    json.dump({"stats": out, "model": model, "n": n}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_tree_plan{tag}.json", "w"), indent=1, ensure_ascii=False)
