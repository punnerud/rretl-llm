"""E6b: rettet test. Samme mapper og kontroll som E6 trinn 1, men trent på flervalgsspørsmål med kunnskap (MMLU),
der læreren er klart bedre. Mål: 0,5 * CE(fasitbokstav) + 0,5 * KL(lærerens bokstavfordeling || elevens).
Måling: holdt-ut MMLU, MMLU-Pro fysikk og andre fag (MMLU-Pro-spørsmål som finnes i treningsdataene er fjernet).

E6 trinn 1: kan tilstander fra en større modell (Qwen3-8B) bære kunnskap inn i 1,7B-modellen?

Læreren leser samme tokensekvens (samme tokenizer) som eleven, frem til svaret. Lærerens tilstand fra et midtre lag
kartlegges med en liten lavrang-mapper (d -> 256 -> 2048, null-initialisert ut) og legges til elevens residualstrøm
etter lag 14 på de samme posisjonene. Eleven er fryst; bare mapperen trenes.

Mål: 0,5 * CE(fasit) + 0,5 * KL(lærerens fordeling || elevens) på svartokenene. Samme mål for alle varianter.
  t8   : kilde = Qwen3-8B, lag 18 av 36
  self : KONTROLL, kilde = eleven selv (lag 14, ren kjøring). Samme mapper og samme mål.
         Bare forskjellen t8 - self er kunnskap fra den store modellen.
Måling: camel, GSM8K, Dolly (NLL mot fasit), MMLU-Pro fysikk og andre fag (bokstav), for eleven (A), læreren og variantene.

  modal run teacher_map.py
"""
import json
import os
import random
import time

import modal

from sft import SYSTEM_SUFFIX, eval_image, vol

app = modal.App("teacher-mc")
img = eval_image.add_local_python_source("sft")
PRE = "<|im_start|>user\n"


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=98304, timeout=7200)
def run(camel_eval, camel_train, model_path="/cache/ckpt/sft9_plan", teacher="Qwen/Qwen3-8B", t_layer=18, s_layer=14,
        rank=256, train_modes="t8,self", epochs=2, lr=3e-4, n_train=4000, n_hold=400, n_mmlu=200, n_other=300, max_ans=384,
        tag="E6b", seed=7):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    vol.reload()
    from datasets import load_dataset
    t0 = time.time()
    L = "ABCDEFGHIJ"
    mm1 = list(load_dataset("cais/mmlu", "all", split="test")) + list(load_dataset("cais/mmlu", "all", split="validation"))
    random.Random(seed).shuffle(mm1)

    def q1(ex):
        opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(ex["choices"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": L[ex["answer"]], "k": len(ex["choices"])}
    trainset = [q1(e) for e in mm1[:n_train]]
    seen = {" ".join(e["question"].split())[:80].lower() for e in mm1[:n_train]}
    allmm = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test")); random.Random(1 if seed == 7 else seed + 1).shuffle(allmm)
    allmm = [e for e in allmm if " ".join(e["question"].split())[:80].lower() not in seen]

    def mmq(ex):
        opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(ex["options"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": ex["answer"], "k": len(ex["options"])}
    evals = {"mmlu_holdt": [q1(e) for e in mm1[n_train:n_train + n_hold]],
             "mmlu_fysikk": [mmq(e) for e in allmm if e["category"] == "physics"][:n_mmlu],
             "mmlu_andre": [mmq(e) for e in allmm if e["category"] != "physics"][:n_other]}
    print(f"trening {len(trainset)}, data lastet {time.time() - t0:.0f}s", flush=True)
    CK = f"/cache/teacher_map/{tag}"
    os.makedirs(CK, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    stu = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    tea = AutoModelForCausalLM.from_pretrained(teacher, torch_dtype=torch.bfloat16).cuda().eval()
    ttok = AutoTokenizer.from_pretrained(teacher)
    assert ttok("Hello world, F = ma.").input_ids == tok("Hello world, F = ma.").input_ids, "ulik tokenizer"
    for p in list(stu.parameters()) + list(tea.parameters()):
        p.requires_grad_(False)
    V = min(stu.config.vocab_size, tea.config.vocab_size)
    print(f"modeller lastet {time.time() - t0:.0f}s, vocab {V}", flush=True)
    vol.commit()

    suffix = SYSTEM_SUFFIX + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    mm_tail = ("\n\nAnswer with the letter of the correct option." + SYSTEM_SUFFIX
               + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is (")
    letters = [tok(f"({c}", add_special_tokens=False).input_ids[-1] for c in "ABCDEFGHIJ"]

    def ids_of(it):
        if "a" in it:
            p = tok(PRE + it["q"] + suffix, add_special_tokens=False).input_ids
            a = tok(it["a"], add_special_tokens=False).input_ids[:max_ans]
        else:
            p = tok(PRE + it["q"] + mm_tail, add_special_tokens=False).input_ids
            a = []
        return torch.tensor(p + a, device="cuda")[None], len(p), len(a)

    def norm(h):
        return F.layer_norm(h.float(), h.shape[-1:]).clamp(-5, 5)

    # ------------------------------------------------- injeksjon i elevens residual etter lag s_layer
    inj = {"d": None}

    def hook(mod, inp, out):
        if inj["d"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        d = inj["d"]
        h = torch.cat([h[:, :d.shape[1]] + d.to(h.dtype), h[:, d.shape[1]:]], 1)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    stu.model.layers[s_layer - 1].register_forward_hook(hook)

    def source(mode, ids, P):
        """Kildetilstander for promptposisjonene [1, P, d]."""
        with torch.no_grad():
            if mode == "t8":
                h = tea(ids[:, :P], output_hidden_states=True).hidden_states[t_layer]
            else:
                inj["d"] = None
                h = stu(ids[:, :P], output_hidden_states=True).hidden_states[s_layer]
        h = norm(h); h[:, 0] = 0                                   # første token: massiv-aktiveringssink
        return h

    def new_mapper(d_in):
        m = torch.nn.Sequential(torch.nn.Linear(d_in, rank), torch.nn.GELU(), torch.nn.Linear(rank, 2048)).cuda()
        torch.nn.init.zeros_(m[2].weight); torch.nn.init.zeros_(m[2].bias)
        return m
    dims = {"t8": tea.config.hidden_size, "self": stu.config.hidden_size}

    def forward(mode, M, ids, P):
        inj["d"] = M(source(mode, ids, P)) if M is not None else None
        out = stu(ids).logits
        inj["d"] = None
        return out

    # ------------------------------------------------- trening
    Ms, info = {"A": None}, {}
    for mode in [m for m in train_modes.split(",") if m]:
        torch.manual_seed(seed); M = new_mapper(dims[mode]); Ms[mode] = M
        path = f"{CK}/{mode}.pt"
        if os.path.exists(path):
            M.load_state_dict(torch.load(path)); info[mode] = json.load(open(path + ".json")); print(f"{mode} lastet"); continue
        opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=0.01)
        ce_l, kl_l, t1 = [], [], time.time()
        for ep in range(epochs):
            order = list(range(len(trainset))); random.Random(ep if seed == 7 else seed * 100 + ep).shuffle(order)
            for step, i in enumerate(order):
                it = trainset[i]
                ids, P, _ = ids_of(it)
                li = letters[:it["k"]]
                with torch.no_grad():
                    tl = torch.log_softmax(tea(ids).logits[0, -1].float()[li], -1)
                lg = torch.log_softmax(forward(mode, M, ids, P)[0, -1].float()[li], -1)
                gi = L.index(it["gold"])
                ce = -lg[gi]
                kl = (tl.exp() * (tl - lg)).sum()
                ((0.5 * ce + 0.5 * kl) / 8).backward()
                if (step + 1) % 8 == 0:
                    opt.step(); opt.zero_grad()
                ce_l.append(float(ce)); kl_l.append(float(kl))
                if step % 1000 == 0:
                    print(f"{mode} ep {ep} steg {step}: ce {np.mean(ce_l[-500:]):.4f} kl {np.mean(kl_l[-500:]):.4f} "
                          f"({time.time() - t1:.0f}s)", flush=True)
        info[mode] = {"ce start/slutt": [round(float(np.mean(ce_l[:500])), 4), round(float(np.mean(ce_l[-500:])), 4)],
                      "kl start/slutt": [round(float(np.mean(kl_l[:500])), 4), round(float(np.mean(kl_l[-500:])), 4)],
                      "sek": round(time.time() - t1)}
        torch.save(M.state_dict(), path); json.dump(info[mode], open(path + ".json", "w")); vol.commit()
        print(f"{mode} trent og lagret: {info[mode]}", flush=True)

    # ------------------------------------------------- måling (eleven A, læreren, variantene)
    res = {}
    with torch.no_grad():
        for kind, items in evals.items():
            for mode in ["A", "lærer"] + [m for m in Ms if m != "A"]:
                path = f"{CK}/eval_{kind}_{mode}.json"
                if os.path.exists(path):
                    res.setdefault(kind, {})[mode] = json.load(open(path)); continue
                r = {"nll": [], "ok": []}
                for it in items:
                    ids, P, La = ids_of(it)
                    lg = tea(ids).logits if mode == "lærer" else forward(mode, Ms[mode], ids, P)
                    if La:
                        r["nll"].append(float(F.cross_entropy(lg[0, P - 1:P + La - 1].float(), ids[0, P:P + La])))
                    else:
                        ll = torch.log_softmax(lg[0, -1].float()[letters[:it["k"]]], -1)
                        gi = L.index(it["gold"])
                        r["nll"].append(float(-ll[gi])); r["ok"].append(int(ll.argmax()) == gi)
                res.setdefault(kind, {})[mode] = r
                json.dump(r, open(path, "w")); vol.commit()
                print(f"måling {kind}/{mode} lagret ({time.time() - t0:.0f}s)", flush=True)
    names = {"A": "A: elev alene", "lærer": f"lærer {teacher} alene",
             "t8": f"elev + mapper fra lærer (lag {t_layer})", "self": "KONTROLL: elev + mapper fra seg selv"}
    out = {}
    for kind, d in res.items():
        out[kind] = {}
        for mode, r in d.items():
            o = {"NLL": round(float(np.mean(r["nll"])), 4)}
            if r["ok"]:
                o["riktig"] = f"{100 * np.mean(r['ok']):.1f} %"
            out[kind][names[mode]] = o
    # parvis bootstrap for forskjell i andel riktige (samme spørsmål)
    rs = np.random.default_rng(0)
    par = {}
    for kind, d in res.items():
        if not d.get("A", {}).get("ok") and not d.get("t8", {}).get("ok"):
            continue
        for a, b in (("t8", "self"), ("t8", "A"), ("self", "A")):
            if a in d and b in d and d[a]["ok"]:
                x = np.array(d[a]["ok"], float) - np.array(d[b]["ok"], float)
                bs = [x[rs.integers(0, len(x), len(x))].mean() for _ in range(2000)]
                par.setdefault(kind, {})[f"{a} - {b}"] = (f"{100 * x.mean():+.1f} pp, 95 % KI [{100 * np.percentile(bs, 2.5):+.1f}, "
                                                          f"{100 * np.percentile(bs, 97.5):+.1f}], n = {len(x)}")
    return {"res": out, "parvis": par, "trening": info, "seed": seed, "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n_train: int = 4000, epochs: int = 2, n_hold: int = 400, n_mmlu: int = 200, n_other: int = 300, tag: str = "E6b",
         seed: int = 7,
         train_modes: str = "t8,self"):
    from sft import RESULTS_DIR
    R = run.remote([], [], epochs=epochs, n_train=n_train, n_hold=n_hold, n_mmlu=n_mmlu, n_other=n_other, tag=tag, seed=seed,
                   train_modes=train_modes)
    print(json.dumps(R, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_teacher_mc_{tag}.json", "w"), indent=1,
              ensure_ascii=False)
