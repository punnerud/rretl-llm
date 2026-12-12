"""Baklengs-validering (rRETL-tanken på oppgavenivå, à la FOBAR, Jiang m.fl. 2023).

forward:  oppgave -> svar                        (finnes allerede: 4 svar per oppgave fra v7-evalen)
residual: resten av oppgaven, med ett tall skjult som X
inverse:  svar + residual -> X                   (modellen løser baklengs)
validér:  X == det skjulte tallet?               -> baklengs-stemmer per kandidatsvar

Bare oppgaver der de 4 fremover-svarene er uenige sjekkes (ellers kan valget ikke endres).
Valg: argmax  (fremover-andel)^a * (baklengs-andel + eps)^(1-a),  a = 0.5.

  modal run fobar.py --model /cache/ckpt/sft7_m50 --m 4
"""
import glob
import json
import re
import time
from collections import Counter, defaultdict

import modal

from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, vol

app = modal.App("fobar")
img = eval_image.add_local_python_source("sft")
FORCE_MATH = "\n\nOkay, I have thought about this enough.\n</think>\n\nThe final answer is $\\boxed{"
STOP = dict(stop_token_ids=[151645, 151643], stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"])
NUM = re.compile(r"(?<![\w.^_{}\\$])(\d+(?:\.\d+)?)(?![\w.]\d|\^)")


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7: j - 1] if depth == 0 else s[i + 7:]


def norm(a):
    a = a.replace(" ", "").replace("\\!", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    a = a.replace("\\left", "").replace("\\right", "").replace("$", "").rstrip(".")
    a = re.sub(r"\\text\{[^}]*\}", "", a)
    return a.replace(",", "") if re.fullmatch(r"[\d,]+(\.\d+)?", a) else a


def to_num(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace(" ", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    m = re.fullmatch(r"-?\d+(\.\d+)?", s)
    if m:
        return float(s)
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", s)
    return float(m.group(1)) / float(m.group(2)) if m else None


def mask(q):
    """Skjul ett tall som står nøyaktig én gang i oppgaven (helst det siste). None hvis ingen passer."""
    body = q[: q.rfind(SYSTEM_SUFFIX)] if SYSTEM_SUFFIX in q else q
    nums = [m for m in NUM.finditer(body)]
    cnt = Counter(m.group(1) for m in nums)
    cands = [m for m in nums if cnt[m.group(1)] == 1]
    if not cands:
        return None
    m = cands[-1]
    return body[: m.start()] + "X" + body[m.end():], float(m.group(1))


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=2 * 3600)
def generate(model_path, prompts, think=2048, answer=256):
    from vllm import LLM, SamplingParams

    vol.reload()
    t0 = time.time()
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=think + answer + 2048, gpu_memory_utilization=0.92,
              seed=0, max_num_seqs=512)
    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=think, **STOP))
    texts = [o.outputs[0].text for o in outs]
    forced = [i for i, o in enumerate(outs) if o.outputs[0].finish_reason == "length"]
    if forced:
        cont = []
        for i in forced:
            if "</think>" not in texts[i]:
                texts[i] += FORCE_MATH
            cont.append(prompts[i] + texts[i])
        o2 = llm.generate(cont, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=answer, **STOP))
        for i, o in zip(forced, o2):
            texts[i] += o.outputs[0].text
    return {"texts": texts, "secs": time.time() - t0, "ntok": sum(len(o.outputs[0].token_ids) for o in outs)}


@app.local_entrypoint()
def main(model: str = "/cache/ckpt/sft7_m50", pattern: str = "*eval_math_sft7_all.json", m: int = 4, alpha: float = 0.5):
    d = json.load(open(sorted(glob.glob(f"{RESULTS_DIR}/{pattern}"))[-1]))
    k, rows = d["n_samples"], d["rows"]
    probs = []
    for s in range(0, len(rows), k):
        grp = rows[s:s + k]
        if grp[0]["task"] not in ("math500", "gsm8k"):
            continue
        groups = {}
        for r in grp:
            if r["pred"] is None:
                continue
            g = groups.setdefault(norm(r["pred"]), {"ans": r["pred"], "n": 0, "ok": False})
            g["n"] += 1; g["ok"] |= bool(r["ok"])
        probs.append({"task": grp[0]["task"], "q": grp[0]["q"], "groups": list(groups.values())})
    jobs, prompts = [], []
    for pi, p in enumerate(probs):
        if len(p["groups"]) < 2:
            continue
        mk = mask(p["q"])
        if mk is None:
            continue
        mq, x = mk
        p["masked"], p["x"] = mq, x
        for gi, g in enumerate(p["groups"]):
            bq = (f"{mq.strip()}\nIf we know the answer to the above question is {g['ans']}, "
                  f"what is the value of unknown variable X?{SYSTEM_SUFFIX}")
            for _ in range(m):
                jobs.append((pi, gi)); prompts.append(chatml(bq))
    n_dis = sum(len(p["groups"]) >= 2 for p in probs)
    print(f"{len(probs)} oppgaver, {n_dis} med uenige svar, {len({j[0] for j in jobs})} av dem med et tall å skjule, "
          f"{len(prompts)} baklengs-forsøk", flush=True)
    g = generate.remote(model, prompts)
    print(f"generert på {g['secs']:.0f}s, {g['ntok']:,} tokens, {g['secs'] / 3600:.2f} GPU-t", flush=True)
    back = defaultdict(int)
    for (pi, gi), t in zip(jobs, g["texts"]):
        v = to_num(boxed(t))
        back[(pi, gi)] += v is not None and abs(v - probs[pi]["x"]) < 1e-6
    stats = defaultdict(Counter)
    for pi, p in enumerate(probs):
        gs = p["groups"]
        st = stats[p["task"]]
        st["n"] += 1
        if not gs:
            continue
        maj = max(range(len(gs)), key=lambda i: (gs[i]["n"], -i))
        st["flertall"] += gs[maj]["ok"]
        if "x" in p:
            st["sjekket"] += 1
            score = lambda i: (gs[i]["n"] / k) ** alpha * ((back[(pi, i)] + 0.5) / (m + 0.5)) ** (1 - alpha)
            fob = max(range(len(gs)), key=lambda i: (score(i), -i))
            bwd = max(range(len(gs)), key=lambda i: (back[(pi, i)], gs[i]["n"], -i))
            st["flertall_sjekket"] += gs[maj]["ok"]; st["fobar_sjekket"] += gs[fob]["ok"]; st["bare_baklengs_sjekket"] += gs[bwd]["ok"]
            st["fobar"] += gs[fob]["ok"]
            st["orakel_sjekket"] += any(x["ok"] for x in gs)
            # hvor godt skiller baklengs-sjekken riktige fra gale kandidater?
            for i, x in enumerate(gs):
                st["bak_treff_riktig" if x["ok"] else "bak_treff_gal"] += back[(pi, i)]
                st["kand_riktig" if x["ok"] else "kand_gal"] += 1
        else:
            st["fobar"] += gs[maj]["ok"]
    out = {}
    for task, st in stats.items():
        n, c = st["n"], st["sjekket"]
        out[task] = {"oppgaver": n, "sjekket": c,
                     "flertall": round(100 * st["flertall"] / n, 1), "fobar": round(100 * st["fobar"] / n, 1),
                     "i_sjekkede: flertall": st["flertall_sjekket"], "i_sjekkede: fobar": st["fobar_sjekket"],
                     "bare_baklengs": st["bare_baklengs_sjekket"], "orakel": st["orakel_sjekket"],
                     "baklengs-treffrate riktig kandidat": round(st["bak_treff_riktig"] / max(1, st["kand_riktig"] * m), 3),
                     "baklengs-treffrate gal kandidat": round(st["bak_treff_gal"] / max(1, st["kand_gal"] * m), 3)}
        print(task, json.dumps(out[task], ensure_ascii=False))
    json.dump({"stats": out, "secs": g["secs"]}, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_fobar.json", "w"), indent=1)
