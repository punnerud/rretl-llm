"""Leksikon / validator: tekst -> ord og begreper (lengste treff), oppslag i ordbok (WordNet) og test av vektoroppslag.

Idé: i stedet for et fast ordforråd av ordbiter slår vi opp hele ord og begreper («superconducting lattice») i en
database. Hver rad kan gi en forklaring (tekst) eller én vektor som settes rett inn i modellens inndata.

  Lexicon.segment(text)   -> [(start, end, kind, key)]   kind: word | phrase | num | other
  Lexicon.validate(text)  -> {"supported": bool, "unknown": [...], "rare": [...]}
  Lexicon.gloss(key)      -> kort forklaring (første betydning i WordNet) eller None

  modal run lexicon.py    # variantene A, C, D, E1, E1t, Eall og Eall_def på camel og MMLU-Pro fysikk
"""
import json
import random
import re
import time

WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")


class Lexicon:
    def __init__(self, common, max_n=3):
        from nltk.corpus import wordnet as wn
        self.wn = wn
        self.common = {w.lower() for w in common}
        self.max_n = max_n
        self.phrases = {l.replace("_", " ").lower() for l in wn.all_lemma_names() if "_" in l and l.count("_") < max_n}

    def _known(self, w):
        return bool(self.wn.synsets(w.replace(" ", "_")))

    def is_common(self, w):
        w = w.lower()
        if w in self.common:
            return True
        b = self.wn.morphy(w)
        return b is not None and b in self.common

    def segment(self, text):
        """Lengste treff: ordgrupper (opptil max_n ord) som finnes i WordNet blir ett begrep."""
        ws = [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]
        out, i = [], 0
        while i < len(ws):
            hit = None
            for n in range(min(self.max_n, len(ws) - i), 1, -1):
                grp = ws[i:i + n]
                if all(re.fullmatch(r"\s+", text[a[1]:b[0]]) for a, b in zip(grp, grp[1:])):
                    key = " ".join(g[2].lower() for g in grp)
                    if key in self.phrases:
                        hit = (grp[0][0], grp[-1][1], "phrase", key); break
            if hit:
                out.append(hit); i += hit[3].count(" ") + 1
            else:
                out.append((ws[i][0], ws[i][1], "word", ws[i][2].lower())); i += 1
        return out

    def gloss(self, key):
        ss = self.wn.synsets(key.replace(" ", "_"))
        if not ss:
            b = self.wn.morphy(key.replace(" ", "_"))
            ss = self.wn.synsets(b) if b else []
        return ss[0].definition() if ss else None

    def validate(self, text):
        segs = self.segment(text)
        rare = [k for _, _, kind, k in segs if not self.is_common(k)]
        unknown = [k for k in rare if self.gloss(k) is None]
        return {"supported": not unknown, "unknown": sorted(set(unknown)), "rare": sorted(set(rare)),
                "n_terms": len(segs)}


# ---------------------------------------------------------------- varianter: liste av ("text", s) / ("soft", s, scale)
def variants(lex, text):
    segs = lex.segment(text)
    out = {k: [] for k in ("A", "C", "D", "E1", "E1t", "Eall", "Eall_def")}
    pos, seen = 0, set()
    stats = {"terms": len(segs), "rare": 0, "glossed": 0}
    for s, e, kind, key in segs:
        pre = text[pos:s]
        surf = text[s:e]
        rare = not lex.is_common(key)
        g = lex.gloss(key) if rare else None
        stats["rare"] += rare; stats["glossed"] += g is not None
        multi = True
        for v in out:
            out[v].append(("text", pre))
        out["A"].append(("text", surf))
        out["C"].append(("text", surf + (f" ({g})" if g and key not in seen else "")))
        out["D"].append(("text", g if g else surf))
        # vektoroppslag: mellomrommet før ordet tas med i vektoren (som i vanlige tokens « ord»)
        for v, use_def, only_rare in (("E1", True, True), ("E1t", False, True), ("Eall", False, False), ("Eall_def", True, False)):
            if (only_rare and not rare) or (only_rare and g is None and use_def):
                out[v].append(("text", surf)); continue
            lead = ""
            if out[v][-1][1].endswith(" "):
                out[v][-1] = ("text", out[v][-1][1][:-1]); lead = " "
            src = lead + surf + (f": {g}" if use_def and g else "")
            out[v].append(("soft", src, lead + surf))
        seen.add(key)
        pos = e
    for v in out:
        out[v].append(("text", text[pos:]))
    return out, stats


# ---------------------------------------------------------------- GPU-måling
try:
    import modal
    from sft import SYSTEM_SUFFIX, chatml, eval_image, load_math_tasks, vol
    app = modal.App("lexicon")
    img = (eval_image.pip_install("nltk")
           .run_commands("python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4")
           .add_local_python_source("sft", "lexicon"))

    @app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=32768, timeout=3600)
    def measure(camel, common, model_path="/cache/ckpt/sft9_plan", n_mmlu=200, max_ans=384):
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        lex = Lexicon(common)
        tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
        E = model.get_input_embeddings()
        emb = lambda s: E(torch.tensor(tok(s, add_special_tokens=False).input_ids, device="cuda"))

        def build(parts):
            vs, n = [], 0
            for p in parts:
                if p[0] == "text":
                    if p[1]:
                        x = emb(p[1]); vs.append(x); n += len(x)
                else:
                    x = emb(p[1]).float()
                    m = x.mean(0)
                    m = m / m.norm() * x.norm(dim=-1).mean()          # samme norm som vanlige tokens
                    vs.append(m.to(torch.bfloat16)[None]); n += 1
            return vs, n

        mm = [t for t in load_math_tasks(n_gsm=0, n_mmlu=300) if t["task"] == "mmlupro_physics"][:n_mmlu]
        letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]
        res = {}
        examples = {}
        with torch.no_grad():
            for kind, items in (("camel", camel), ("mmlu", mm)):
                for it in items:
                    if kind == "camel":
                        body, tail = it["q"], ""
                        ans = tok(it["a"], add_special_tokens=False).input_ids[:max_ans]
                    else:
                        body, rest = it["q"].split("\n\nAnswer with the letter")
                        tail = "\n\nAnswer with the letter" + rest
                    vv, st = variants(lex, body)
                    for v, parts in vv.items():
                        pre = emb(chatml("").split("<|im_end|>")[0])           # "<|im_start|>user\n"
                        vs, n = build(parts)
                        post_txt = (tail if kind == "mmlu" else SYSTEM_SUFFIX) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        post_txt += "The answer is (" if kind == "mmlu" else ""
                        X = torch.cat([pre] + vs + [emb(post_txt)])
                        r = res.setdefault(kind, {}).setdefault(v, {"nll": [], "len": [], "ok": []})
                        r["len"].append(n)
                        if kind == "camel":
                            A = torch.tensor(ans, device="cuda")
                            X = torch.cat([X, E(A)])
                            lg = model(inputs_embeds=X[None]).logits[0, -len(ans) - 1:-1].float()
                            r["nll"].append(float(torch.nn.functional.cross_entropy(lg, A)))
                        else:
                            lg = model(inputs_embeds=X[None]).logits[0, -1].float()
                            ll = torch.log_softmax(lg[letters], -1)
                            gi = "ABCDEFGHIJ".index(it["gold"])
                            r["nll"].append(float(-ll[gi])); r["ok"].append(int(ll.argmax()) == gi)
                        if len(examples) < 14 and kind == "camel" and v not in examples:
                            examples[v] = "".join(p[1] if p[0] == "text" else f"[[{p[2]}]]" for p in parts)[:700]
                    r0 = res[kind].setdefault("_stats", {"terms": 0, "rare": 0, "glossed": 0})
                    for k in st:
                        r0[k] += st[k]
        out = {}
        for kind, d in res.items():
            st = d.pop("_stats")
            out[kind] = {"termer": st["terms"], "sjeldne (utenfor 1000)": st["rare"], "med forklaring": st["glossed"]}
            for v, r in d.items():
                o = {"NLL": round(float(np.mean(r["nll"])), 4), "inndata-lengde": round(float(np.mean(r["len"])), 1)}
                if r["ok"]:
                    o["riktig (bokstav, uten tenking)"] = f"{100 * np.mean(r['ok']):.1f} %"
                out[kind][v] = o
        return {"res": out, "examples": examples, "secs": time.time() - t0}

    @app.local_entrypoint()
    def main(n_camel: int = 500):
        import glob
        from sft import RESULTS_DIR
        D = "/mnt/HC_Volume_106406885/modell2/data"
        common = [w.strip() for w in open(f"{D}/vocab/google10k.txt") if w.strip()][:1000]
        fs = sorted(glob.glob(f"{D}/camel_physics/raw/*.json")); random.Random(5).shuffle(fs)
        camel = []
        for f in fs[:n_camel]:
            d = json.load(open(f)); camel.append({"q": d["message_1"], "a": d["message_2"]})
        R = measure.remote(camel, common)
        print(json.dumps(R["res"], indent=1, ensure_ascii=False))
        for v, ex in R["examples"].items():
            print(f"--- {v} ---\n{ex}\n")
        json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_lexicon_ABCDE1.json", "w"), indent=1, ensure_ascii=False)
except ImportError:      # brukt som bibliotek uten Modal
    pass
