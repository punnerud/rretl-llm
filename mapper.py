"""Embedding-mapping: et lite nett leser den lille modellens skjulte tilstander og mapper dem til rRETL-biblioteket.

Lærer (Qwen3-8B, ikke-tenkende) merker ekte fysikktekst (camel-ai/physics): hvilke tall i teksten som er hvilke
variabler, hva det spørres etter, og hvilke lover som trengs. Merking som treet (physlib) klarer å regne ut,
beholdes som treningsdata, sammen med syntetiske oppgaver med eksakt fasit.

Elev: sft9_plan (1.7B) kjører ETT forward-pass over spørsmålet (ingen generering). Tre lineære mappere
(4096 -> 384, inn i bge-small-rommet til biblioteket) leser skjulte tilstander:
  W_span : tilstanden ved hvert tall (+ enhet) i teksten -> variabel (eller «ingen»)
  W_tgt  : tilstanden ved slutten av spørsmålet          -> variabelen det spørres etter (eller «ingen»)
  W_law  : samme tilstand                                -> lovene som trengs (rangerer kandidatene i treet)
Tallene finnes med regulært uttrykk (kan ikke diktes opp), enheter konverteres til SI, treet regner.

  modal run mapper.py
"""
import glob
import json
import math
import random
import re
import time

import modal

from sft import RESULTS_DIR, SYSTEM_SUFFIX, chatml, eval_image, load_math_tasks, vol

app = modal.App("mapper")
img = eval_image.add_local_python_source("sft", "physlib", "split_merge", "plan_split", "tree_plan", "mmlu_tree")
EMB = "BAAI/bge-small-en-v1.5"
TEACHER = "Qwen/Qwen3-8B"
CAMEL = "/mnt/HC_Volume_106406885/modell2/data/camel_physics/raw"

# ---------------------------------------------------------------- tall og enheter i tekst
NUM = re.compile(r"(?<![\w.^{])[-−]?\d+(?:[.,]\d+)?(?:\s*(?:\\times|×|x|\*)\s*10\s*\^?\s*\{?\(?\s*[-−]?\d+\s*\)?\}?|[eE][-−+]?\d+)?")
UNITS = {  # lengste først ved matching
    "km": 1e3, "cm": 1e-2, "mm": 1e-3, "μm": 1e-6, "um": 1e-6, "nm": 1e-9, "m": 1, "kg": 1, "mg": 1e-6, "g": 1e-3,
    "ms": 1e-3, "μs": 1e-6, "ns": 1e-9, "min": 60, "hours": 3600, "hour": 3600, "hr": 3600, "h": 3600, "s": 1,
    "kN": 1e3, "N": 1, "MJ": 1e6, "kJ": 1e3, "J": 1, "MeV": 1.602176634e-13, "keV": 1.602176634e-16, "eV": 1.602176634e-19,
    "MW": 1e6, "kW": 1e3, "W": 1, "kV": 1e3, "mV": 1e-3, "V": 1, "mA": 1e-3, "A": 1, "μC": 1e-6, "uC": 1e-6, "nC": 1e-9,
    "C": 1, "MHz": 1e6, "kHz": 1e3, "Hz": 1, "kPa": 1e3, "atm": 101325, "Pa": 1, "mL": 1e-6, "L": 1e-3, "mT": 1e-3,
    "T": 1, "ohms": 1, "ohm": 1, "Ω": 1, "rad": 1, "rpm": 1 / 60, "K": 1,
}
_UNIT_RE = re.compile("|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True)))


def clean(t):
    t = t.replace("\\mathrm", "").replace("\\text", "").replace("~", " ").replace("\\,", " ").replace("$", " ")
    return t.replace("{", " ").replace("}", " ").replace("\\Omega", "Ω").replace("\\mu", "μ").replace("^\\circ", "°")


def numbers(text):
    """(start, end, si_value, unit) for hvert tall; end inkluderer enheten (der tilstanden leses)."""
    out = []
    for m in NUM.finditer(text):
        s = m.group().replace("−", "-").replace(",", ".") if m.group().count(",") == 1 and len(m.group().split(",")[1]) != 3 else m.group().replace("−", "-").replace(",", "")
        mant = re.match(r"-?\d+(?:\.\d+)?", s)
        ex = re.search(r"10\s*\^?\s*\{?\(?\s*(-?\d+)", s[mant.end():]) if mant else None
        ex2 = re.search(r"[eE]([-+]?\d+)", s)
        try:
            val = float(mant.group()) * (10 ** int(ex.group(1)) if ex else 1) * (10 ** int(ex2.group(1)) if ex2 and not ex else 1)
        except Exception:
            continue
        rest = clean(text[m.end():m.end() + 20])
        um = re.match(r"\s*(°\s*C|°|" + _UNIT_RE.pattern + r")(?![A-Za-z])", rest)
        unit, end = None, m.end()
        if um:
            unit = um.group(1).replace(" ", "")
            # finn slutten på enheten i originalteksten (omtrent): søk etter enhetens siste tegn
            k = text.find(unit[-1], m.end())
            end = k + 1 if 0 <= k < m.end() + 25 else m.end()
            if unit in ("°C", "°"):
                val = val + 273.15 if unit == "°C" else val * math.pi / 180
            else:
                val *= UNITS[unit]
        out.append((m.start(), end, val, unit))
    return out


def stem(q):
    return q.replace(SYSTEM_SUFFIX, "").split("\n\nOptions:")[0].strip()


def var_doc(v):
    from physlib import VARS
    return f"{VARS[v][0]} ({VARS[v][1]})"


def law_doc(n):
    from physlib import LAWS, LIB, VARS
    return f"{n.replace('_', ' ')}: {LAWS[n]}. " + "; ".join(VARS[v][0] for v in LIB[n].vars)


def teacher_prompt(q):
    from physlib import LAWS, VARS
    laws = "\n".join(f"- {n}: {e}" for n, e in LAWS.items())
    vs = "\n".join(f"- {v}: {VARS[v][0]} ({VARS[v][1]})" for v in VARS)
    return (f"Physics law library (name: equation):\n{laws}\n\nVariables (symbol: meaning, SI unit):\n{vs}\n\n"
            f"Question: {q}\n\n"
            "Map the question onto the library. For every number in the question that is a given physical quantity, give "
            "the number exactly as written and the variable symbol it is. Give the symbol of the asked quantity (or \"none\" "
            "if it is not in the list), and the names of the laws needed to compute it. Answer with JSON only: "
            '{"given": [{"number": "...", "symbol": "..."}], "find": "...", "laws": ["..."]}')


@app.function(image=img, cpu=2, memory=8192, timeout=1800)
def prep_mmlu():
    return [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"]


# ---------------------------------------------------------------- GPU 1: lærer
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3600)
def teacher(qs):
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=TEACHER, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.9, seed=0,
              enable_prefix_caching=True)
    prompts = [f"<|im_start|>user\n{teacher_prompt(q)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" for q in qs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=400, stop=["<|im_end|>"]))
    return {"texts": [o.outputs[0].text for o in outs], "secs": time.time() - t0}


def parse_teacher(t):
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        return None


# ---------------------------------------------------------------- GPU 2: elevens tilstander, trening, evaluering
@app.function(image=img, volumes={"/cache": vol}, gpu="H100", timeout=3600)
def student(model_path, items, layers=(14, 28)):
    """items: {"q": tekst, "spans": [(start, end)], ...}. Returnerer tilstander ved span-slutt og spørsmålsslutt (fp16)."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    vol.reload()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    pre = "<|im_start|>user\n"
    suf = "\n\nWhich quantities are given, which quantity is asked for, and which laws connect them?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    span_h, tgt_h = [], []
    for b in range(0, len(items), 16):
        batch = items[b:b + 16]
        texts = [pre + it["q"] + suf for it in batch]
        enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True, truncation=True, max_length=1536)
        offs = enc.pop("offset_mapping")
        with torch.no_grad():
            hs = model(**{k: v.cuda() for k, v in enc.items()}, output_hidden_states=True).hidden_states
        H = torch.cat([hs[l] for l in layers], dim=-1).float()          # (B, T, 4096)
        for i, it in enumerate(batch):
            mask = enc["attention_mask"][i].bool()
            idx = mask.nonzero().flatten()
            last = int(idx[-1])
            tgt_h.append(H[i, last].half().cpu().numpy())
            sh = []
            for s, e in it["spans"]:
                c = len(pre) + e - 1
                tpos = [j for j in idx.tolist() if offs[i, j, 0] <= c < max(offs[i, j, 1], offs[i, j, 0] + 1)]
                j = tpos[0] if tpos else last
                sh.append(H[i, j].half().cpu().numpy())
            span_h.append(np.stack(sh) if sh else np.zeros((0, H.shape[-1]), dtype=np.float16))
    return {"span": span_h, "tgt": tgt_h, "secs": time.time() - t0}


@app.function(image=img, gpu="H100", timeout=1800)
def embed_lib():
    import torch
    from physlib import LIB, VARS
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMB); m = AutoModel.from_pretrained(EMB).cuda().eval()

    def E(texts):
        b = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        with torch.no_grad():
            return torch.nn.functional.normalize(m(**b).last_hidden_state[:, 0], dim=-1).cpu().numpy()
    return {"vars": list(VARS), "Ev": E([var_doc(v) for v in VARS]), "laws": list(LIB), "El": E([law_doc(n) for n in LIB])}


@app.function(image=img, gpu="H100", timeout=1800)
def train(data, lib, epochs=60, seed=0, cols=None, robust=False):
    """data: liste av {"span_h": [...], "span_y": [var-indeks eller -1], "tgt_h", "tgt_y" (-1 = ingen), "law_y": [..], "split"}"""
    import numpy as np
    import torch
    torch.manual_seed(seed)
    Ev = torch.tensor(lib["Ev"]).cuda(); El = torch.tensor(lib["El"]).cuda()
    TR = np.stack([d["tgt_h"] for d in data if d["split"] == "train"]).astype(np.float32)
    TR = np.concatenate([TR] + [np.asarray(d["span_h"], dtype=np.float32) for d in data if d["split"] == "train" and len(d["span_y"])][:2000])
    cols = np.arange(TR.shape[1]) if cols is None else np.asarray(cols)
    TR = TR[:, cols]
    if robust:
        # dimensjoner med «massive aktiveringer» (snitt |h| langt over resten) dominerer normen: fjern dem
        a = np.abs(TR).mean(0); keep = a <= 10 * np.median(a)
        cols, TR = cols[keep], TR[:, keep]
        mu_np = np.median(TR, 0); sd_np = (np.percentile(TR, 75, 0) - np.percentile(TR, 25, 0)) / 1.35 + 1e-3
    else:
        mu_np = TR.mean(0); sd_np = TR.std(0) + 1e-3
    clip = 5.0 if robust else 1e9
    colsT = torch.tensor(cols).cuda()
    d_in = len(cols)
    Ws = torch.nn.Linear(d_in, Ev.shape[1]).cuda(); Wt = torch.nn.Linear(d_in, Ev.shape[1]).cuda(); Wl = torch.nn.Linear(d_in, El.shape[1]).cuda()
    null_s = torch.nn.Parameter(torch.randn(Ev.shape[1], device="cuda") * 0.05)
    null_t = torch.nn.Parameter(torch.randn(Ev.shape[1], device="cuda") * 0.05)
    scale = torch.nn.Parameter(torch.tensor(3.0, device="cuda"))
    mu = torch.tensor(mu_np, dtype=torch.float32).cuda(); sd = torch.tensor(sd_np, dtype=torch.float32).cuda()
    params = list(Ws.parameters()) + list(Wt.parameters()) + list(Wl.parameters()) + [null_s, null_t, scale]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)

    def logits(W, h, E, null):
        z = torch.nn.functional.normalize(W(((h[:, colsT] - mu) / sd).clamp(-clip, clip)), dim=-1)
        T = torch.cat([E, torch.nn.functional.normalize(null, dim=0)[None]], 0)
        return scale.exp() * z @ T.T                               # siste kolonne = «ingen»

    tr = [d for d in data if d["split"] == "train"]
    def tensors(ds):
        SH = torch.tensor(np.concatenate([d["span_h"] for d in ds if len(d["span_y"])]), dtype=torch.float32).cuda()
        SY = torch.tensor([y if y >= 0 else len(lib["vars"]) for d in ds for y in d["span_y"]]).cuda()
        TH = torch.tensor(np.stack([d["tgt_h"] for d in ds]), dtype=torch.float32).cuda()
        TY = torch.tensor([d["tgt_y"] if d["tgt_y"] >= 0 else len(lib["vars"]) for d in ds]).cuda()
        LY = torch.zeros(len(ds), El.shape[0], device="cuda")
        for i, d in enumerate(ds):
            for y in d["law_y"]:
                LY[i, y] = 1
        return SH, SY, TH, TY, LY
    SH, SY, TH, TY, LY = tensors(tr)
    for ep in range(epochs):
        for _ in range(4):
            loss = torch.nn.functional.cross_entropy(logits(Ws, SH, Ev, null_s), SY) + \
                   torch.nn.functional.cross_entropy(logits(Wt, TH, Ev, null_t), TY)
            has = LY.sum(1) > 0
            if has.any():
                lp = torch.log_softmax(logits(Wl, TH[has], El, null_t)[:, :-1], -1)
                loss = loss - ((lp * LY[has]).sum(-1) / LY[has].sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    out = {"W": {k: v.detach().cpu().numpy() for k, v in (("Ws_w", Ws.weight), ("Ws_b", Ws.bias), ("Wt_w", Wt.weight),
             ("Wt_b", Wt.bias), ("Wl_w", Wl.weight), ("Wl_b", Wl.bias), ("null_s", null_s), ("null_t", null_t))},
           "scale": float(scale.exp()), "mu": mu.cpu().numpy(), "sd": sd.cpu().numpy(), "final_loss": float(loss),
           "cols": np.asarray(cols), "clip": clip}
    return out


# ---------------------------------------------------------------- CPU: bruk mapperen
class Mapper:
    def __init__(self, W, lib):
        import numpy as np
        self.np = np; self.W = W; self.lib = lib
        self.vars = lib["vars"]; self.laws = lib["laws"]
        self.Ev = np.concatenate([lib["Ev"], (W["W"]["null_s"] / np.linalg.norm(W["W"]["null_s"]))[None]])
        self.Evt = np.concatenate([lib["Ev"], (W["W"]["null_t"] / np.linalg.norm(W["W"]["null_t"]))[None]])
        self.El = lib["El"]

    def _z(self, h, k):
        np = self.np
        h = np.asarray(h, dtype=np.float32)[..., self.W["cols"]]
        z = np.clip((h - self.W["mu"]) / self.W["sd"], -self.W["clip"], self.W["clip"]) @ self.W["W"][k + "_w"].T + self.W["W"][k + "_b"]
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    def span_vars(self, H):
        if len(H) == 0:
            return []
        s = self._z(H, "Ws") @ self.Ev.T
        return [None if i == len(self.vars) else self.vars[i] for i in s.argmax(-1)]

    def target(self, h):
        s = self._z(h, "Wt") @ self.Evt.T
        i = int(s.argmax()); return None if i == len(self.vars) else self.vars[i]

    def span_topk(self, H, k):
        if len(H) == 0:
            return []
        s = self._z(H, "Ws") @ self.Ev.T
        return [[None if i == len(self.vars) else self.vars[i] for i in r[::-1][:k]] for r in s.argsort(-1)]

    def target_topk(self, h, k):
        s = self._z(h, "Wt") @ self.Evt.T
        return [None if i == len(self.vars) else self.vars[i] for i in s.argsort()[::-1][:k]]

    def law_scores(self, h):
        return dict(zip(self.laws, (self._z(h, "Wl") @ self.El.T).tolist()))


def solve_with(given, find, q, scorer=None):
    from physlib import LIB, solve
    from tree_plan import tree_search
    if not find or find in given or not given:
        return None, None
    g = tree_search({"q": q, "given": given, "target": find}, use_llm=False, scorer=scorer)
    try:
        while True:
            next(g)
    except StopIteration as e:
        plan = e.value[0]
    if not plan:
        return None, None
    try:
        return solve(given, find, [LIB[n] for n in plan])[0], plan
    except Exception:
        return None, plan


def close(a, b, tol=0.03):
    return a is not None and b is not None and abs(a - b) <= tol * max(abs(b), 1e-300)


def answer_numbers(t):
    return [v for _, _, v, _ in numbers(t)]


def _extract(M, q, spans_vals, H, h, topk):
    """Kandidat-uttrekk i rekkefølge: beste gjetning først; med topk prøves alternative mål og 2.-valg per tall."""
    tg = M.target_topk(h, 3 if topk else 1)
    sv = M.span_topk(H, 2 if topk else 1)
    base = [c[0] for c in sv]
    trials = [base] + ([[c[1] if i == k else base[i] for i, c in enumerate(sv)] for k in range(len(sv))] if topk else [])
    ls = M.law_scores(h)
    first = None
    combos = [(f, a) for f in tg for a in trials][:6]          # tak på antall forsøk
    for find, assign in combos:
        if True:
            given = {}
            for x, v in zip(spans_vals, assign):
                if v and v not in given:
                    given[v] = x
            val_, plan = solve_with(given, find, q, scorer=lambda pp, n: ls[n])
            if first is None:
                first = (given, find, val_, plan)
            if val_ is not None:
                return given, find, val_, plan
    return first


def evaluate(M, lib, val, syn_test, mm, mm_items, cot, topk):
    import mmlu_tree as MT
    from collections import Counter
    out = {}
    sp = [(y, p) for it in val for y, p in zip(it["span_y"], M.span_vars(it["span_h"]))]
    out["camel val: tall->variabel (bare tall som er variabler)"] = f"{sum(y >= 0 and p == lib['vars'][y] for y, p in sp)}/{sum(y >= 0 for y, _ in sp)}"
    tg = [(it["tgt_y"], M.target(it["tgt_h"])) for it in val]
    out["camel val: mål riktig"] = f"{sum((y == -1 and p is None) or (y >= 0 and p == lib['vars'][y]) for y, p in tg)}/{len(tg)}"

    def camel_hit(v, a):
        return v is not None and any(close(v, x * s) for x in answer_numbers(a[-400:]) for s in (1, 1e3, 1e-3, 1e-2, 1e2, 1e6, 1e-6))
    me = te = 0
    for it in val:
        g, f, v_, _ = _extract(M, it["q"], [x for _, _, x, _ in numbers(it["q"])], it["span_h"], it["tgt_h"], topk)
        me += camel_hit(v_, it["a"]); te += camel_hit(it["tval"], it["a"])
    out["camel val: svar = camel-fasit, mapper vs lærer 8B"] = f"{me} vs {te} av {len(val)}"

    ok_end = 0
    for it in syn_test:
        p = it["p"]
        g, f, v_, _ = _extract(M, p["q"], [x for _, _, x, _ in numbers(p["q"])], it["span_h"], it["tgt_h"], topk)
        ok_end += close(v_, p["answer"], 1e-3)
    out["syntetisk (200): riktig svar"] = f"{ok_end / 2:.1f} %"

    cov = right = comb = cotr = 0; det = []
    for t, it in zip(mm, mm_items):
        g, f, v_, plan = _extract(M, it["q"], [x for _, _, x, _ in numbers(it["q"])], it["span_h"], it["tgt_h"], topk)
        ans = MT.match_option(v_, MT.options(t["q"])) if v_ is not None else None
        preds = cot[t["q"].strip()[:300]]
        maj = Counter(x for x in preds if x).most_common(1); maj = maj[0][0] if maj else None
        cov += ans is not None; right += ans == t["gold"]; cotr += maj == t["gold"]
        comb += (ans if ans is not None else maj) == t["gold"]
        det.append({"q": it["q"][:200], "given": g, "find": f, "plan": plan, "val": v_, "ans": ans, "gold": t["gold"]})
    out["MMLU-Pro: dekket / riktig av dekket"] = f"{cov} / {right}"
    out["MMLU-Pro: CoT vs kombinert"] = f"{100 * cotr / len(mm):.1f} % vs {100 * comb / len(mm):.1f} %"
    return out, det


LAYERS = (7, 14, 21, 28)


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=49152, timeout=5400)
def stage2(model, real, syn, syn_test, mm, mm_items, cot, lib, st):
    """Alt som rører de store tilstandene skjer her (lokal maskin har lite minne)."""
    import numpy as np
    from physlib import VARS
    t0 = time.time()
    for v in list(VARS):
        e = VARS[v]; VARS[v] = (e[0], e[1], (e[2][0] / 1e4, e[2][1] * 1e4)) + tuple(e[3:])
    allitems = real + syn + syn_test + mm_items
    S = student.local(model, [{"q": it["q"], "spans": it["spans"]} for it in allitems], layers=LAYERS)
    print(f"elevtilstander på {S['secs']:.0f}s", flush=True)
    for it, sh, th in zip(allitems, S["span"], S["tgt"]):
        it["span_h"], it["tgt_h"] = sh, th
    rr = random.Random(1)
    for it in real:
        it["split"] = "train" if rr.random() < 0.85 else "val"
    for it in syn:
        it["split"] = "train"
    val = [it for it in real if it["split"] == "val"]
    data = [{k: it[k] for k in ("span_h", "span_y", "tgt_h", "tgt_y", "law_y", "split")} for it in real + syn]
    D = 2048
    two = list(range(D, 2 * D)) + list(range(3 * D, 4 * D))          # lag 14 og 28 (som før)
    variants = {
        "A: lag 14+28, vanlig normalisering": dict(cols=two, robust=False),
        "B: lag 14+28, ekstreme dimensjoner fjernet + klipping": dict(cols=two, robust=True),
        "C: lag 7+14+21+28, ekstreme dimensjoner fjernet + klipping": dict(cols=None, robust=True),
    }
    res = {"lærermerking": st}; dets = {}
    for name, kw in variants.items():
        W = train.local(data, lib, **kw)
        M = Mapper(W, lib)
        for topk in (False, True):
            o, det = evaluate(M, lib, val, syn_test, mm, mm_items, cot, topk)
            o["dimensjoner brukt"] = int(len(W["cols"]))
            key = f"{name} | {'topp-k-søk' if topk else 'beste gjetning'}"
            res[key] = o; dets[key] = det
            print(key, json.dumps(o, ensure_ascii=False), flush=True)
    res["sekunder på GPU"] = round(time.time() - t0)
    return res, dets


def prepare(n_camel=4000, n_syn=3000, teacher_fn=None, embed_fn=None, mmlu_fn=None):
    """Bygger alle tekstdata (lærermerking, syntetiske, testsett). Små data: trygt lokalt."""
    import numpy as np
    from physlib import LIB, VARS
    from split_merge import make_tree_problem
    import mmlu_tree as MT
    t0 = time.time()
    # bredere søkeområder for ekte oppgaver
    for v in list(VARS):
        e = VARS[v]; VARS[v] = (e[0], e[1], (e[2][0] / 1e4, e[2][1] * 1e4)) + tuple(e[3:])

    # 1) ekte tekst: lærer merker camel-oppgaver med minst to tall
    rng = random.Random(0)
    fs = sorted(glob.glob(f"{CAMEL}/*.json")); rng.shuffle(fs)
    camel = []
    for f in fs:
        d = json.load(open(f))
        if len(numbers(d["message_1"])) >= 2 and len(d["message_1"]) < 1200:
            camel.append({"q": d["message_1"].strip(), "a": d["message_2"]})
        if len(camel) >= n_camel:
            break
    print(f"{len(camel)} camel-oppgaver; lærer {TEACHER} merker ...", flush=True)
    import os, pickle
    tc = "/mnt/HC_Volume_106406885/modell2/data/mapper_teacher.json"
    if os.path.exists(tc) and len(json.load(open(tc))["texts"]) == len(camel):
        T = json.load(open(tc))
    else:
        T = teacher_fn([c["q"] for c in camel]); json.dump(T, open(tc, "w"))
    print(f"lærer ferdig på {T['secs']:.0f}s", flush=True)
    lib = embed_fn()
    vi = {v: i for i, v in enumerate(lib["vars"])}; li = {n: i for i, n in enumerate(lib["laws"])}

    real, st = [], {"json ok": 0, "find i biblioteket": 0, "løst av treet": 0, "stemmer med camel-svar": 0}
    for c, t in zip(camel, T["texts"]):
        j = parse_teacher(t)
        if not j:
            continue
        st["json ok"] += 1
        spans = numbers(c["q"])
        span_y = [-1] * len(spans)
        gl = j.get("given") if isinstance(j, dict) and isinstance(j.get("given"), list) else []
        for gv in gl:
            if not isinstance(gv, dict) or not isinstance(gv.get("symbol"), str):
                continue
            sym, num = gv.get("symbol"), str(gv.get("number", "")).strip()
            if sym not in vi or not num:
                continue
            for k, (s, e, val, u) in enumerate(spans):
                if span_y[k] == -1 and c["q"][s:e].replace(" ", "").startswith(num.replace(" ", "")[:max(1, len(num.replace(" ", "")))]):
                    span_y[k] = vi[sym]; break
        f_ = j.get("find") if isinstance(j, dict) else None
        f_ = f_[0] if isinstance(f_, list) and f_ else f_
        find = f_ if isinstance(f_, str) and f_ in vi else None
        st["find i biblioteket"] += find is not None
        given = {lib["vars"][y]: spans[k][2] for k, y in enumerate(span_y) if y >= 0}
        val, plan = solve_with(given, find, c["q"])
        ok = val is not None
        st["løst av treet"] += ok
        if ok:
            st["stemmer med camel-svar"] += any(close(val, x * s) for x in answer_numbers(c["a"][-400:]) for s in (1, 1e3, 1e-3, 1e-2, 1e2, 1e6, 1e-6))
        # treningseksempel: tall -> variabel (fra lærer), mål (fra lærer), lover (fra treets plan når løst)
        real.append({"a": c["a"], "tval": val if ok else None, "q": c["q"], "spans": [(s, e) for s, e, _, _ in spans], "span_y": span_y,
                     "tgt_y": vi[find] if find else -1, "law_y": [li[n] for n in (plan or []) if ok]})
    print("lærermerking:", st, flush=True)

    # 2) syntetiske oppgaver med eksakt fasit (variabler, mål, lover)
    rs = random.Random(5); syn = []
    for _ in range(n_syn):
        p = make_tree_problem(rs, width=rs.choice([2, 3]))
        spans = numbers(p["q"]); span_y = []
        for s, e, val, u in spans:
            ys = [v for v, x in p["given"].items() if close(val, x, 1e-6)]
            span_y.append(vi[ys[0]] if len(ys) == 1 else -1)
        syn.append({"q": p["q"], "spans": [(s, e) for s, e, _, _ in spans], "span_y": span_y, "tgt_y": vi[p["target"]],
                    "law_y": [li[n] for w in p["waves"] for n, _ in w]})
    # testsett: syntetiske (frø 0, de samme 200) og MMLU-Pro fysikk (200)
    r0 = random.Random(0); syn_test_p = [make_tree_problem(r0, width=r0.choice([2, 3])) for _ in range(200)]
    syn_test = []
    for p in syn_test_p:
        spans = numbers(p["q"])
        syn_test.append({"q": p["q"], "spans": [(s, e) for s, e, _, _ in spans], "p": p})
    mm = mmlu_fn()
    d = json.load(open(sorted(glob.glob(f"{RESULTS_DIR}/*eval_math_sft9_plan.json"))[-1]))
    rows = [r for r in d["rows"] if r["task"] == "mmlupro_physics"]; kc = d["n_samples"]
    cot = {rows[s]["q"].strip()[:300]: [r["pred"] for r in rows[s:s + kc]] for s in range(0, len(rows), kc)}
    mm = [t for t in mm if t["q"].strip()[:300] in cot]
    mm_items = [{"q": stem(t["q"]), "spans": [(s, e) for s, e, _, _ in numbers(stem(t["q"]))]} for t in mm]

    return real, syn, syn_test, mm, mm_items, cot, lib, st, T, t0


@app.local_entrypoint()
def main(n_camel: int = 4000, n_syn: int = 3000, model: str = "/cache/ckpt/sft9_plan"):
    real, syn, syn_test, mm, mm_items, cot, lib, st, T, t0 = prepare(n_camel, n_syn, teacher.remote, embed_lib.remote, prep_mmlu.remote)
    out, det = stage2.remote(model, real, syn, syn_test, mm, mm_items, cot, lib, st)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("tid totalt", round(time.time() - t0), "s")
    json.dump({"stats": out, "mmlu": det, "teacher_examples": T["texts"][:30]},
              open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_mapper.json", "w"), indent=1, ensure_ascii=False)
