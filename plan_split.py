"""Split der LLM-en selv lager planen: hoved-LLM velger lover (rRETL-funksjoner) fra biblioteket.

1. Plan:   v7 får oppgaven + lovbiblioteket (navn: likning, med variabelforklaring) og svarer med lovnavnene
           som trengs, i \\boxed{navn1, navn2, ...}. Rekkefølgen utleder motoren (bølger: lover med én ukjent).
2. Valider planen: når man målet med de valgte lovene? Nei -> planen nektes -> ny sampling (maks 4 forsøk).
3. Kjør:   parallelle sub-LLM-er per bølge, hvert delsvar validert mot sin lov (som i split_merge.py).
Samme 200 oppgaver (samme frø) som split_merge.py, så tallene kan sammenlignes direkte.

  modal run plan_split.py --n 200
"""
import json
import random
import re
import time

import modal

from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, vol
from split_merge import FORCE_MATH, STOP, TOL, boxed, close, consts_txt, make_tree_problem, parse_num, question

app = modal.App("plan-split")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge")


def library_text():
    from physlib import LAWS, VARS
    laws = "\n".join(f"- {name}: {eq}" for name, eq in LAWS.items())
    gl = "; ".join(f"{s} = {d[0].replace('the ', '')} ({d[1]})" for s, d in VARS.items())
    return f"Library of physics laws (name: equation):\n{laws}\nVariables: {gl}. Constants: g, ke, G, Rg, pi."


def _examples():
    """To løste planeksempler fra biblioteket (andre oppgaver enn testsettet: eget frø)."""
    rng = random.Random(999)
    ex = []
    for w in (2, 3):
        p = make_tree_problem(rng, width=w)
        names = [n for wave in p["waves"] for n, _ in wave]
        ex.append(f"Problem: {p['q']}\nPlan: the target needs {p['waves'][1][0][0]}; its unknown inputs come from "
                  f"{', '.join(n for n, _ in p['waves'][0])}.\n\\boxed{{{', '.join(names)}}}")
    return "\n\n".join(ex)


FEWSHOT = None


def plan_prompt(q, fewshot=True):
    global FEWSHOT
    if FEWSHOT is None:
        FEWSHOT = _examples()
    ex = f"Examples:\n\n{FEWSHOT}\n\nNow the real problem.\n" if fewshot else ""
    return (f"{library_text()}\n\nYour job is ONLY to choose laws from the library, not to solve the problem. "
            "Do not compute any numbers. Use the exact law names from the library (e.g. newton2, vel_acc).\n\n"
            f"{ex}Problem: {q}\n"
            "Briefly identify the target law and which of its inputs must come from other laws, then give the exact "
            "law names as a comma-separated list within \\boxed{}.")


def normalize_name(x):
    """Tolerer små avvik i lovnavn (store bokstaver, mellomrom, «'s law»); ukjente navn forblir ukjente."""
    from physlib import LAWS
    k = re.sub(r"[^a-z0-9]", "", x.lower().replace("'s law", "").replace(" law", ""))
    for name in LAWS:
        if re.sub(r"[^a-z0-9]", "", name) == k:
            return name
    return x


def waves_from_plan(names, given, target):
    """Motoren ordner de valgte lovene i bølger (lover med nøyaktig én ukjent kan kjøres parallelt)."""
    from physlib import LIB
    laws = [LIB[n] for n in names if n in LIB]
    known, waves, used = set(given), [], set()
    while target not in known:
        wave = []
        for L in laws:
            unk = [v for v in L.vars if v not in known]
            if L.name not in used and len(unk) == 1:
                wave.append((L.name, unk[0]))
        if not wave:
            return None
        # dropp lover som gir samme ukjente som en annen i samme bølge
        seen, w2 = set(), []
        for name, u in wave:
            if u not in seen:
                seen.add(u); w2.append((name, u))
        for name, u in w2:
            used.add(name); known.add(u)
        waves.append(w2)
    return waves


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def run(model_path, probs, max_plan=4, max_retry=3, think=2048, answer=256, fewshot=True):
    from physlib import LIB
    from vllm import LLM, SamplingParams

    vol.reload()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 4096, gpu_memory_utilization=0.92,
              seed=0, max_num_seqs=512)
    t0 = time.time()

    def gen(prompts, add_suffix=True):
        prompts = [chatml(p + (SYSTEM_SUFFIX if add_suffix else "")) for p in prompts]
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

    def gen_plan(ps):
        prompts = [chatml(p) for p in ps]
        outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1024, **STOP))
        texts = [o.outputs[0].text for o in outs]; ntok = [len(o.outputs[0].token_ids) for o in outs]
        cut = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length" or "\\boxed{" not in texts[i]]
        if cut:  # tvungen avslutning: be om listen direkte
            cont = [prompts[i] + texts[i] + ("" if "</think>" in texts[i] else "\n</think>\n\n") + "The needed laws are \\boxed{" for i in cut]
            for i, o in zip(cut, llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=64, **STOP))):
                texts[i] += "\\boxed{" + o.outputs[0].text; ntok[i] += len(o.outputs[0].token_ids)
        return texts, ntok

    # 1-2) plan med validering: sample planer til en er gjennomførbar (maks max_plan forsøk)
    plans = [None] * len(probs); first_ok = [False] * len(probs); tries = [0] * len(probs); plan_tok = [0] * len(probs)
    exact_plan = [False] * len(probs); plan_size = [0] * len(probs)
    pending = list(range(len(probs)))
    for attempt in range(max_plan):
        if not pending:
            break
        texts, ntok = gen_plan([plan_prompt(probs[i]["q"], fewshot) for i in pending])
        nxt = []
        for i, t, nt in zip(pending, texts, ntok):
            tries[i] += 1; plan_tok[i] += nt
            b = boxed(t) or ""
            names = [re.sub(r"\\text\{([^}]*)\}", r"\1", x).strip() for x in re.split(r"[,;]", b.replace("\\_", "_")) if x.strip()]
            names = [normalize_name(x) for x in names]
            w = waves_from_plan(names, probs[i]["given"], probs[i]["target"])
            if w is None:
                nxt.append(i)
            else:
                plans[i] = w; first_ok[i] = attempt == 0; plan_size[i] = len(set(n for n in names if n in LIB))
                true_laws = {n for wave in probs[i]["waves"] for n, _ in wave}
                exact_plan[i] = {n for wave in w for n, _ in wave} == true_laws
        pending = nxt

    # 3) kjør planen: parallelle sub-LLM-er per bølge, validering mot loven
    def execute(plans):
        env = [dict(p["given"]) for p in probs]
        crit = [0] * len(probs); refused = [0] * len(probs)
        max_w = max((len(w) for w in plans if w), default=0)
        for wi in range(max_w):
            todo = [(pi, name, u) for pi, w in enumerate(plans) if w and wi < len(w) for name, u in w[wi]]
            node_tok = {t: 0 for t in todo}
            pending = list(todo)
            for attempt in range(max_retry + 1):
                if not pending:
                    break
                qs = [question({v: env[pi][v] for v in LIB[name].vars if v != u}, u) + consts_txt([name]) for pi, name, u in pending]
                texts, ntok = gen(qs)
                nxt = []
                for (pi, name, u), t, nt in zip(pending, texts, ntok):
                    v = parse_num(boxed(t)); node_tok[(pi, name, u)] += nt
                    e = dict(env[pi]); e[u] = v if v is not None else float("nan")
                    try:
                        ok = v is not None and abs(LIB[name].resid(e)) <= TOL
                    except Exception:
                        ok = False
                    env[pi][u] = v if v is not None else float("nan")
                    if not ok and attempt < max_retry:
                        nxt.append((pi, name, u)); refused[pi] += 1
                pending = nxt
            for pi in range(len(probs)):
                crit[pi] += max([nt for (q, _, _), nt in node_tok.items() if q == pi] or [0])
        return [e.get(p["target"]) if plans[i] else None for i, (e, p) in enumerate(zip(env, probs))], crit, refused

    final, crit, refused = execute(plans)
    oracle_final, _, _ = execute([p["waves"] for p in probs])
    return {"final": final, "oracle_final": oracle_final, "plan_size": plan_size,
            "plan_ok": [w is not None for w in plans], "first_ok": first_ok, "exact_plan": exact_plan, "tries": tries,
            "plan_tok": plan_tok, "crit": crit, "refused": refused, "secs": time.time() - t0}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft7_m50", n: int = 200, seed: int = 0, fewshot: int = 1, tag: str = "v7"):
    rng = random.Random(seed)
    probs = [make_tree_problem(rng, width=rng.choice([2, 3])) for _ in range(n)]  # samme oppgaver som split_merge.py
    print(plan_prompt(probs[0]["q"])[-600:], flush=True)
    r = run.remote(model, probs, fewshot=bool(fewshot))
    gold = [p["answer"] for p in probs]
    out = {"plan gjennomførbar, første forsøk": round(100 * sum(r["first_ok"]) / n, 1),
           "plan gjennomførbar, med nye forsøk (maks 4)": round(100 * sum(r["plan_ok"]) / n, 1),
           "plan = nøyaktig de riktige lovene": round(100 * sum(r["exact_plan"]) / n, 1),
           "planforsøk per oppgave": round(sum(r["tries"]) / n, 2),
           "lover i godkjente planer (snitt) / sant snitt": f"{sum(r['plan_size']) / max(1, sum(r['plan_ok'])):.2f} / {sum(len([x for w in p['waves'] for x in w]) for p in probs) / n:.2f}",
           "riktig sluttsvar (LLM-plan + parallelle sub-LLM-er + validering)": round(100 * sum(close(f, g) for f, g in zip(r["final"], gold)) / n, 1),
           "riktig sluttsvar (bibliotekets plan, samme oppgaver)": round(100 * sum(close(f, g) for f, g in zip(r["oracle_final"], gold)) / n, 1),
           "tokens kritisk vei: plan + kjøring (snitt)": round((sum(r["plan_tok"]) + sum(r["crit"])) / n),
           "nektede delsvar per oppgave": round(sum(r["refused"]) / n, 2), "GPU-sekunder": round(r["secs"])}
    for k, v in out.items():
        print(f"  {k}: {v}")
    json.dump({"stats": out, "n": n, "model": model, "fewshot": fewshot}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_plan_split_{tag}.json", "w"), indent=1)


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=1800)
def debug_plans(model_path, qs):
    from vllm import LLM, SamplingParams
    vol.reload()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0)
    outs = llm.generate([chatml(plan_prompt(q)) for q in qs], SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048, **STOP))
    return [o.outputs[0].text for o in outs]


@app.local_entrypoint()
def debug(model: str = "/cache/ckpt/sft7_m50", n: int = 10):
    rng = random.Random(0)
    probs = [make_tree_problem(rng, width=rng.choice([2, 3])) for _ in range(n)]
    for p, t in zip(probs, debug_plans.remote(model, [p["q"] for p in probs])):
        print("=== SANN:", [x for w in p["waves"] for x, _ in w], "| boxed:", boxed(t))
        print(t[-700:].replace("\n", " "))
