"""Frittstående verktøyløkke for Qwen3-1.7B-RFT-Reasoner-Tool: modellen konsulterer rRETL-lovbiblioteket mens den tenker.

Krever bare torch, transformers, numpy og physlib.py (fra samme repo). Ingen Modal eller vLLM.

  python rretl_tool.py "A 2.0 kg ball is dropped from a height of 20 m. What is its speed just before it hits the ground?"
  python rretl_tool.py --file questions.txt        # ett spørsmål per linje
  python rretl_tool.py --no-gate "..."             # tilby verktøyet også når lesningen ikke gir noen verdi

Slik virker det:
  1. Leseren (hovedmodellen punnerud/Qwen3-1.7B-RFT-Reasoner) leser spørsmålet i ett forward-pass. Mapperen
     (mapper.npz) oversetter de skjulte tilstandene til variabler for hvert tall, målet og en rangering av lovene.
  2. Lovmotoren (physlib.py) finner en kjede av lover fra de gitte størrelsene til målet og regner ut verdien.
  3. Port: gir lesningen ingen verdi (konfidens «low»), svarer modellen uten verktøy, med vanlig prompt.
  4. Ellers genererer verktøymodellen. Når den skriver <rretl></rretl>, settes lesningen inn, og den fortsetter.
"""
import argparse
import math
import re
import sys

import numpy as np

READER = "punnerud/Qwen3-1.7B-RFT-Reasoner"
TOOL_MODEL = "punnerud/Qwen3-1.7B-RFT-Reasoner-Tool"
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
SHORT = ("\n\nWhile thinking you can consult the rRETL physics law library: write <rretl></rretl> to get the given "
         "quantities it reads from the question, the asked quantity, matching laws and a computed value, or "
         "<rretl>find=SYMBOL</rretl> to ask for another quantity. The library can be wrong: check its reading "
         "against the question before you rely on it.")
AFTER = "Now let me check this reading against the question."
REPEAT = ("\n<rretl_result>\nsame request as before: use the result above, or solve without the library\n</rretl_result>\n"
          "I already have the library's answer, so I will not ask again.")
READ_PRE = "<|im_start|>user\n"
READ_SUF = ("\n\nWhich quantities are given, which quantity is asked for, and which laws connect them?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n")
STOP_IDS = [151645, 151643]


def chatml(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


# ---------------------------------------------------------------- tall og enheter (samme som mapper.py)
NUM = re.compile(r"(?<![\w.^{])[-−]?\d+(?:[.,]\d+)?(?:\s*(?:\\times|×|x|\*)\s*10\s*\^?\s*\{?\(?\s*[-−]?\d+\s*\)?\}?|[eE][-−+]?\d+)?")
UNITS = {
    "km": 1e3, "cm": 1e-2, "mm": 1e-3, "μm": 1e-6, "um": 1e-6, "nm": 1e-9, "m": 1, "kg": 1, "mg": 1e-6, "g": 1e-3,
    "ms": 1e-3, "μs": 1e-6, "ns": 1e-9, "min": 60, "hours": 3600, "hour": 3600, "hr": 3600, "h": 3600, "s": 1,
    "kN": 1e3, "N": 1, "MJ": 1e6, "kJ": 1e3, "J": 1, "MeV": 1.602176634e-13, "keV": 1.602176634e-16, "eV": 1.602176634e-19,
    "MW": 1e6, "kW": 1e3, "W": 1, "kV": 1e3, "mV": 1e-3, "V": 1, "mA": 1e-3, "A": 1, "μC": 1e-6, "uC": 1e-6, "nC": 1e-9,
    "C": 1, "MHz": 1e6, "kHz": 1e3, "Hz": 1, "kPa": 1e3, "atm": 101325, "Pa": 1, "mL": 1e-6, "L": 1e-3, "mT": 1e-3,
    "T": 1, "ohms": 1, "ohm": 1, "Ω": 1, "rad": 1, "rpm": 1 / 60, "K": 1,
}
_UNIT_RE = re.compile("|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True)))


def _clean(t):
    t = t.replace("\\mathrm", "").replace("\\text", "").replace("~", " ").replace("\\,", " ").replace("$", " ")
    return t.replace("{", " ").replace("}", " ").replace("\\Omega", "Ω").replace("\\mu", "μ").replace("^\\circ", "°")


def numbers(text):
    """(start, end, SI-verdi, enhet) for hvert tall i teksten; end inkluderer enheten."""
    out = []
    for m in NUM.finditer(text):
        g = m.group()
        s = g.replace("−", "-").replace(",", ".") if g.count(",") == 1 and len(g.split(",")[1]) != 3 else g.replace("−", "-").replace(",", "")
        mant = re.match(r"-?\d+(?:\.\d+)?", s)
        ex = re.search(r"10\s*\^?\s*\{?\(?\s*(-?\d+)", s[mant.end():]) if mant else None
        ex2 = re.search(r"[eE]([-+]?\d+)", s)
        try:
            val = float(mant.group()) * (10 ** int(ex.group(1)) if ex else 1) * (10 ** int(ex2.group(1)) if ex2 and not ex else 1)
        except Exception:
            continue
        um = re.match(r"\s*(°\s*C|°|" + _UNIT_RE.pattern + r")(?![A-Za-z])", _clean(text[m.end():m.end() + 20]))
        unit, end = None, m.end()
        if um:
            unit = um.group(1).replace(" ", "")
            k = text.find(unit[-1], m.end())
            end = k + 1 if 0 <= k < m.end() + 25 else m.end()
            if unit in ("°C", "°"):
                val = val + 273.15 if unit == "°C" else val * math.pi / 180
            else:
                val *= UNITS[unit]
        out.append((m.start(), end, val, unit))
    return out


# ---------------------------------------------------------------- lovmotoren (trebasert søk, uten LLM)
def _widen_ranges():
    from physlib import VARS
    for v in list(VARS):
        e = VARS[v]
        VARS[v] = (e[0], e[1], (e[2][0] / 1e4, e[2][1] * 1e4)) + tuple(e[3:])


def tree_plan(given, target, score, max_depth=3, k_cand=4):
    """Finn et sett lover som kobler de gitte størrelsene til målet. Kandidatlover rangeres med mapperens skår."""
    from physlib import LIB
    given = frozenset(given)

    def solve_var(u, path, used, resolved, depth):
        if depth > max_depth:
            return None
        cands = [n for n, L in LIB.items() if u in L.vars and n not in used and not (set(L.vars) & path)]
        for n in sorted(cands, key=lambda n: -score(n))[:k_cand]:
            u2, r2, ok = used | {n}, resolved, True
            for v in LIB[n].vars:
                if v == u or v in given or v in r2:
                    continue
                res = solve_var(v, path | {u}, u2, r2, depth + 1)
                if res is None:
                    ok = False; break
                u2, r2 = res
            if ok:
                return u2, r2 | {u}
        return None

    res = solve_var(target, frozenset(), frozenset(), frozenset(), 0)
    return sorted(res[0]) if res else None


def solve_with(given, find, score):
    from physlib import LIB, solve
    if not find or find in given or not given:
        return None, None
    plan = tree_plan(given, find, score)
    if not plan:
        return None, None
    try:
        return solve(given, find, [LIB[n] for n in plan])[0], plan
    except Exception:
        return None, plan


# ---------------------------------------------------------------- leser + mapper
class Reader:
    def __init__(self, mapper_path, reader=READER, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        W = np.load(mapper_path)
        self.W = {k: W[k] for k in W.files}
        self.vars = [str(v) for v in self.W["vars"]]
        self.laws = [str(n) for n in self.W["laws"]]
        self.layers = [int(l) for l in self.W["layers"]]
        nrm = lambda x: x / np.linalg.norm(x)
        self.Ev = np.concatenate([self.W["Ev"], nrm(self.W["null_s"])[None]])
        self.Evt = np.concatenate([self.W["Ev"], nrm(self.W["null_t"])[None]])
        self.tok = AutoTokenizer.from_pretrained(reader)
        self.model = AutoModelForCausalLM.from_pretrained(reader, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device

    def _z(self, h, k):
        h = np.asarray(h, dtype=np.float32)[..., self.W["cols"]]
        z = np.clip((h - self.W["mu"]) / self.W["sd"], -self.W["clip"], self.W["clip"]) @ self.W[k + "_w"].T + self.W[k + "_b"]
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    def _name(self, i):
        return None if i == len(self.vars) else self.vars[i]

    def read(self, text):
        """{spans: [[topp1, topp2] per tall], tg: [3 beste mål], ls: {lov: skår}}"""
        spans = [(s, e) for s, e, _, _ in numbers(text)]
        full = READ_PRE + text + READ_SUF
        enc = self.tok(full, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=1536)
        offs = enc.pop("offset_mapping")[0]
        with self.torch.no_grad():
            hs = self.model(**{k: v.to(self.device) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        H = self.torch.cat([hs[l] for l in self.layers], dim=-1)[0].float().cpu().numpy()
        last = H.shape[0] - 1
        sh = []
        for s, e in spans:
            c = len(READ_PRE) + e - 1
            tpos = [j for j in range(H.shape[0]) if offs[j, 0] <= c < max(offs[j, 1], offs[j, 0] + 1)]
            sh.append(H[tpos[0] if tpos else last])
        h = H[last]
        out = {"spans": [], "tg": [], "ls": {}}
        if sh:
            s = self._z(np.stack(sh), "Ws") @ self.Ev.T
            out["spans"] = [[self._name(i) for i in r[::-1][:2]] for r in s.argsort(-1)]
        st = self._z(h, "Wt") @ self.Evt.T
        out["tg"] = [self._name(i) for i in st.argsort()[::-1][:3]]
        out["ls"] = dict(zip(self.laws, (self._z(h, "Wl") @ self.W["El"].T).tolist()))
        return out


def tool_text(rd, text, find=None):
    """Verktøysvaret som settes inn i tenkingen, og konfidensen (high, medium eller low)."""
    from physlib import LAWS, VARS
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
        val, plan = solve_with(given, f, lambda n: ls.get(n, -9))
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
    res = f"\n<rretl_result>\ngiven: {g}\nfind: {fs}\nlaws: {laws}\nvalue: {vs}\nconfidence: {conf}\n</rretl_result>\n"
    return res, conf


# ---------------------------------------------------------------- løkka
class ToolLoop:
    def __init__(self, mapper_path=None, reader=READER, tool_model=TOOL_MODEL, device="cuda", gate=True):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _widen_ranges()
        mapper_path = mapper_path or hf_hub_download(tool_model, "mapper.npz")
        self.reader = Reader(mapper_path, reader, device)
        self.tok = AutoTokenizer.from_pretrained(tool_model)
        self.model = AutoModelForCausalLM.from_pretrained(tool_model, torch_dtype=torch.bfloat16).to(device).eval()
        self.device, self.gate = device, gate

    def _gen(self, text, max_new, temperature, top_p, stop_tool):
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        kw = dict(stop_strings=["</rretl>"], tokenizer=self.tok) if stop_tool else {}
        out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=temperature > 0, temperature=temperature or None,
                                  top_p=top_p if temperature > 0 else None, eos_token_id=STOP_IDS, pad_token_id=STOP_IDS[1], **kw)
        new = out[0][ids["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), len(new)

    def answer(self, question, max_total=3072, max_calls=3, temperature=0.6, top_p=0.95, suffix=SUFFIX):
        """question: oppgaveteksten (uten instruksjon). Returnerer dict med svarspor, kall og lesning."""
        text = question.split("\n\nOptions:")[0].strip()
        rd = self.reader.read(text)
        first, conf = tool_text(rd, text)
        use_tool = not self.gate or conf != "low"
        prompt = chatml(question + suffix + (SHORT if use_tool else ""))
        trace, ntok, calls, asked = "", 0, 0, set()
        while ntok < max_total:
            out, n = self._gen(prompt + trace, max_total - ntok, temperature, top_p, use_tool)
            ntok += n; trace += out
            if not (use_tool and out.endswith("</rretl>") and calls < max_calls and ntok < max_total - 64):
                break
            calls += 1
            call = out[out.rfind("<rretl>") + 7:] if "<rretl>" in out else ""
            m = re.search(r"find\s*=\s*([A-Za-z_0-9]+)", call)
            find = m.group(1) if m else None
            if find in asked:
                trace += REPEAT
            else:
                asked.add(find)
                trace += (first if find is None else tool_text(rd, text, find)[0]) + AFTER
        b = boxed(trace.split("</think>")[-1]) or boxed(trace)
        return {"answer": b, "trace": trace, "tool_offered": use_tool, "confidence": conf, "calls": calls, "tokens": ntok}


def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--mapper", help="lokal mapper.npz (standard: lastes ned fra verktøymodellens repo)")
    ap.add_argument("--no-gate", action="store_true", help="tilby verktøyet selv om lesningen ikke gir noen verdi")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--quiet", action="store_true", help="skriv bare svaret")
    a = ap.parse_args()
    qs = [l.strip() for l in open(a.file) if l.strip()] if a.file else [a.question or sys.stdin.read().strip()]
    loop = ToolLoop(a.mapper, gate=not a.no_gate)
    for q in qs:
        r = loop.answer(q, max_total=a.max_tokens, temperature=a.temperature)
        if not a.quiet:
            print(r["trace"], "\n")
            print(f"[verktøy tilbudt: {r['tool_offered']}, konfidens: {r['confidence']}, kall: {r['calls']}, tokens: {r['tokens']}]")
        print("SVAR:", r["answer"])


if __name__ == "__main__":
    main()
