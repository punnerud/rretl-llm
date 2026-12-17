"""E6 trinn 1: kan tilstander fra en større modell (Qwen3-8B) bære kunnskap inn i 1,7B-modellen?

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

app = modal.App("teacher-map")
img = eval_image.add_local_python_source("sft")
PRE = "<|im_start|>user\n"


@app.function(image=img, volumes={"/cache": vol}, gpu="H100", memory=98304, timeout=7200)
def run(camel_eval, camel_train, model_path="/cache/ckpt/sft9_plan", teacher="Qwen/Qwen3-8B", t_layer=18, s_layer=14,
        rank=256, train_modes="t8,self", epochs=1, lr=3e-4, n_mix=600, n_ev=200, n_mmlu=200, n_other=300, max_ans=384,
        tag="E6"):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    vol.reload()
    from datasets import load_dataset
    t0 = time.time()
    R = random.Random(7)
    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train")); R.shuffle(gsm_tr)
    gsm_te = list(load_dataset("openai/gsm8k", "main", split="test")); R.shuffle(gsm_te)
    dol = [d for d in load_dataset("databricks/databricks-dolly-15k", split="train") if 80 < len(d["response"]) < 2000]
    R.shuffle(dol)
    mbpp = list(load_dataset("google-research-datasets/mbpp", "full", split="train")); R.shuffle(mbpp)
    gq = lambda d: {"q": d["question"], "a": d["answer"].replace("####", "The answer is")}
    dq = lambda d: {"q": d["instruction"] + (("\n\n" + d["context"]) if d["context"] else ""), "a": d["response"]}
    trainset = (camel_train[:n_mix] + [gq(d) for d in gsm_tr[:n_mix]] + [dq(d) for d in dol[:n_mix]]
                + [{"q": d["text"] + "\nYour code should pass these tests:\n" + "\n".join(d["test_list"]), "a": d["code"]}
                   for d in mbpp[:n_mix]])
    evals = {"camel": camel_eval, "gsm8k": [gq(d) for d in gsm_te[:n_ev]], "dolly": [dq(d) for d in dol[-n_ev:]]}
    allmm = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test")); random.Random(1).shuffle(allmm)

    def mmq(ex):
        opts = "\n".join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(ex["options"]))
        return {"q": f"{ex['question']}\n\nOptions:\n{opts}", "gold": ex["answer"]}
    evals["mmlu_fysikk"] = [mmq(e) for e in allmm if e["category"] == "physics"][:n_mmlu]
    evals["mmlu_andre"] = [mmq(e) for e in allmm if e["category"] != "physics"][:n_other]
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
        M = new_mapper(dims[mode]); Ms[mode] = M
        path = f"{CK}/{mode}.pt"
        if os.path.exists(path):
            M.load_state_dict(torch.load(path)); info[mode] = json.load(open(path + ".json")); print(f"{mode} lastet"); continue
        opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=0.01)
        ce_l, kl_l, t1 = [], [], time.time()
        for ep in range(epochs):
            order = list(range(len(trainset))); random.Random(ep).shuffle(order)
            for step, i in enumerate(order):
                ids, P, La = ids_of(trainset[i])
                ids = ids[:, :P + 256]; La = min(La, 256)
                with torch.no_grad():
                    tl = tea(ids).logits[0, P - 1:P + La - 1, :V].float()
                lg = forward(mode, M, ids, P)[0, P - 1:P + La - 1, :V].float()
                tgt = ids[0, P:P + La]
                ce = F.cross_entropy(lg, tgt)
                kl = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean")
                ((0.5 * ce + 0.5 * kl) / 8).backward()
                if (step + 1) % 8 == 0:
                    opt.step(); opt.zero_grad()
                ce_l.append(float(ce)); kl_l.append(float(kl))
                if step % 500 == 0:
                    print(f"{mode} steg {step}: ce {np.mean(ce_l[-200:]):.4f} kl {np.mean(kl_l[-200:]):.4f} "
                          f"({time.time() - t1:.0f}s)", flush=True)
        info[mode] = {"ce start/slutt": [round(float(np.mean(ce_l[:200])), 4), round(float(np.mean(ce_l[-200:])), 4)],
                      "kl start/slutt": [round(float(np.mean(kl_l[:200])), 4), round(float(np.mean(kl_l[-200:])), 4)],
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
                        ll = torch.log_softmax(lg[0, -1].float()[letters], -1)
                        gi = "ABCDEFGHIJ".index(it["gold"])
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
    return {"res": out, "trening": info, "sek": round(time.time() - t0)}


@app.local_entrypoint()
def main(n_mix: int = 600, epochs: int = 1, n_eval: int = 300, n_ev: int = 200, n_mmlu: int = 200, n_other: int = 300,
         tag: str = "E6", train_modes: str = "t8,self"):
    import glob
    from sft import RESULTS_DIR
    D = "/mnt/HC_Volume_106406885/modell2/data"
    fs = sorted(glob.glob(f"{D}/camel_physics/raw/*.json")); random.Random(5).shuffle(fs)

    def load(ff):
        out = []
        for f in ff:
            d = json.load(open(f)); out.append({"q": d["message_1"], "a": d["message_2"]})
        return out
    R = run.remote(load(fs[:n_eval]), load(fs[5500:5500 + n_mix]), epochs=epochs, n_mix=n_mix, n_ev=n_ev,
                   n_mmlu=n_mmlu, n_other=n_other, tag=tag, train_modes=train_modes)
    print(json.dumps(R, indent=1, ensure_ascii=False))
    json.dump(R, open(f"{RESULTS_DIR}/{time.strftime('%Y%m%d-%H%M%S')}_teacher_map_{tag}.json", "w"), indent=1,
              ensure_ascii=False)
