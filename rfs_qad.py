"""Quantization-aware self-distillation (QAD) med Rotated Fourier Surrogate (arXiv:2612.00568)
vs. vanlig STE, på Modal.

Student: Qwen3-0.6B-Base med vekter kvantisert til INT{2,3} per gruppe (lærbar skala).
Lærer:  samme modell i bf16 (self-distillation, som BitDistiller-oppsettet i paperet).
Tap:    forward-KL(lærer || student) over hele vokabularet.
Eneste forskjell mellom kjøringene: A=0 (STE) vs A=0.184 (RFS) i backward til round().

  modal run rfs_qad.py --mode prep      # tokeniser data (CPU)
  modal run rfs_qad.py --mode smoke     # 10 steg, sjekk minne/throughput
  modal run rfs_qad.py --mode main --steps 600 --bits 2,3
"""
import json
import math
import os
import time

import modal

MODEL = "Qwen/Qwen3-0.6B-Base"
SEQ = 1024
GPU = "H100"
RESULTS_DIR = "/mnt/HC_Volume_106406885/modell2/results"

app = modal.App("rfs-qad")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers>=4.51,<5", "datasets==3.2.0", "numpy", "hf_transfer")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)


# ----------------------------------------------------------------------------- data
@app.function(image=image, volumes={"/cache": vol}, cpu=8, memory=16384, timeout=1800)
def prep(n_train_tokens: int = 24_000_000, n_val_tokens: int = 262_144):
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    os.makedirs("/cache/data", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = tok.eos_token_id

    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = np.array(tok("\n\n".join(wt["text"])).input_ids, dtype=np.uint32)
    np.save("/cache/data/wikitext2_test.npy", wt_ids)

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    need = n_val_tokens + n_train_tokens
    chunks, total, batch = [], 0, []
    for ex in ds:
        batch.append(ex["text"])
        if len(batch) == 512:
            for ids in tok(batch).input_ids:
                chunks.append(np.array(ids + [eos], dtype=np.uint32))
                total += len(ids) + 1
            batch = []
            if total >= need:
                break
    allt = np.concatenate(chunks)
    np.save("/cache/data/fw_val.npy", allt[:n_val_tokens])
    np.save("/cache/data/fw_train.npy", allt[n_val_tokens:need])
    vol.commit()
    return {"wikitext2_tokens": int(len(wt_ids)), "train_tokens": int(need - n_val_tokens)}


# ----------------------------------------------------------------------------- train
@app.function(image=image, volumes={"/cache": vol}, gpu=GPU, timeout=40 * 60)
def train(cfg: dict):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    t_start = time.time()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    A, bits, gs = cfg["A"], cfg["bits"], cfg["group"]
    qmax = 2**bits - 1
    C = math.sqrt(2) * math.pi * A

    class RoundRFS(torch.autograd.Function):
        """Forward: eksakt round. Backward: g = (1 - c cos(pi*theta)) / (1 + c cos(pi*theta)),
        theta = x - round(x), c = sqrt2*pi*A  (eq. 7). A=0 -> g=1 -> STE."""

        @staticmethod
        def forward(ctx, x):
            xq = torch.round(x)
            if C > 0:
                ctx.save_for_backward((x - xq).to(torch.bfloat16))
            return xq

        @staticmethod
        def backward(ctx, gout):
            if C == 0:
                return gout
            (theta,) = ctx.saved_tensors
            k = C * torch.cos(math.pi * theta.float())
            return gout * (1 - k) / (1 + k)

    class QLinear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            W = lin.weight.data.float()
            out, inn = W.shape
            Wg = W.view(out, inn // gs, gs)
            wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
            best_err = torch.full_like(wmin, float("inf"))
            best_s, best_z = torch.zeros_like(wmin), torch.zeros_like(wmin)
            for r in torch.linspace(1.0, 0.4, 25).tolist():  # klippe-søk på vekt-MSE (RTN-init)
                lo, hi = wmin * r, wmax * r
                s = ((hi - lo) / qmax).clamp(min=1e-8)
                z = torch.round(-lo / s)
                q = (torch.clamp(torch.round(Wg / s) + z, 0, qmax) - z) * s
                err = (q - Wg).pow(2).sum(-1, keepdim=True)
                m = err < best_err
                best_err, best_s, best_z = torch.where(m, err, best_err), torch.where(m, s, best_s), torch.where(m, z, best_z)
            self.weight = nn.Parameter(W)
            self.scale = nn.Parameter(best_s)
            self.register_buffer("zero", best_z)
            self.bias = lin.bias

        def qweight(self):
            out, inn = self.weight.shape
            x = self.weight.view(out, -1, gs) / self.scale
            q = torch.clamp(RoundRFS.apply(x) + self.zero, 0, qmax) - self.zero
            return (q * self.scale).view(out, inn)

        def forward(self, inp):
            return F.linear(inp, self.qweight().to(inp.dtype), None if self.bias is None else self.bias.to(inp.dtype))

    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
    student = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev)
    for layer in student.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in list(parent.named_children()):
                if isinstance(mod, nn.Linear):
                    setattr(parent, name, QLinear(mod))
    student.model.embed_tokens.weight.requires_grad_(False)  # bundet til lm_head, beholdes i bf16-presisjon

    data = {k: torch.from_numpy(np.load(f"/cache/data/{k}.npy").astype(np.int64))
            for k in ("fw_train", "fw_val", "wikitext2_test")}

    @torch.no_grad()
    def ppl(model, key):
        ids = data[key]
        n = min(len(ids) // SEQ, cfg.get("eval_chunks", 10**9))
        x = ids[: n * SEQ].view(n, SEQ)
        nll, cnt = 0.0, 0
        model.eval()
        for i in range(0, n, 8):
            b = x[i : i + 8].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(b).logits.float()
            nll += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item()
            cnt += b[:, 1:].numel()
        model.train()
        return math.exp(nll / cnt)

    def evaluate(step):
        r = {"step": step, "wikitext2_ppl": ppl(student, "wikitext2_test"), "fineweb_val_ppl": ppl(student, "fw_val")}
        print(json.dumps(r), flush=True)
        return r

    res = {"cfg": cfg, "evals": [], "loss": []}
    res["teacher"] = {"wikitext2_ppl": ppl(teacher, "wikitext2_test"), "fineweb_val_ppl": ppl(teacher, "fw_val")}
    print("teacher", res["teacher"], flush=True)
    res["evals"].append(evaluate(0))  # = RTN-kvantisert, før trening

    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.0)
    steps, micro, accum = cfg["steps"], cfg["micro"], cfg["accum"]
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    train_ids = data["fw_train"]
    tok_per_step = micro * accum * SEQ
    assert steps * tok_per_step <= len(train_ids), "for lite treningsdata"
    pos, t0 = 0, time.time()
    for step in range(1, steps + 1):
        tot = 0.0
        for _ in range(accum):
            b = train_ids[pos : pos + micro * SEQ].view(micro, SEQ).to(dev)
            pos += micro * SEQ
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tlog = teacher(b).logits
            with torch.autocast("cuda", dtype=torch.bfloat16):
                slog = student(b).logits
            V = slog.size(-1)
            loss = F.kl_div(F.log_softmax(slog.float().view(-1, V), -1), F.log_softmax(tlog.float().view(-1, V), -1),
                            log_target=True, reduction="batchmean") / accum
            loss.backward()
            tot += loss.item()
            del tlog, slog, loss
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        res["loss"].append(tot)
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step} kl {tot:.4f} gnorm {gn:.3f} tok/s {step * tok_per_step / el:,.0f}", flush=True)
        if cfg["eval_every"] and step % cfg["eval_every"] == 0 and step != steps:
            res["evals"].append(evaluate(step))
    res["evals"].append(evaluate(steps))
    res["train_tokens_per_s"] = steps * tok_per_step / (time.time() - t0)
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["wall_s"] = time.time() - t_start
    res["gpu_hours"] = res["wall_s"] / 3600
    return res


# ----------------------------------------------------------------------------- entry
@app.local_entrypoint()
def main(mode: str = "smoke", steps: int = 600, bits: str = "3", amp: float = 0.184, lr: float = 2e-5,
         eval_every: int = 150, tag: str = ""):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if mode == "prep":
        print(prep.remote())
        return
    base = dict(group=128, lr=lr, micro=4, accum=4, seed=0, eval_every=eval_every)
    if mode == "smoke":
        cfgs = [dict(base, bits=3, A=amp, steps=10, eval_every=0, eval_chunks=16, name="smoke_rfs")]
    else:
        cfgs = [dict(base, bits=b, A=a, steps=steps, name=f"w{b}_{'rfs' if a else 'ste'}")
                for b in map(int, bits.split(",")) for a in (0.0, amp)]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    total = 0.0
    for r in train.map(cfgs, return_exceptions=True):
        if isinstance(r, Exception):
            print("FEIL:", repr(r))
            continue
        total += r["gpu_hours"]
        path = f"{RESULTS_DIR}/{stamp}_{r['cfg']['name']}{tag}.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        e0, e1 = r["evals"][0], r["evals"][-1]
        print(f"{r['cfg']['name']}: wikitext2 PPL {e0['wikitext2_ppl']:.2f} -> {e1['wikitext2_ppl']:.2f} | "
              f"fineweb PPL {e0['fineweb_val_ppl']:.2f} -> {e1['fineweb_val_ppl']:.2f} | "
              f"lærer {r['teacher']['wikitext2_ppl']:.2f} | {r['train_tokens_per_s']:,.0f} tok/s | "
              f"{r['peak_mem_gb']:.1f} GB | {r['gpu_hours']:.2f} GPU-t  -> {path}")
    print(f"GPU-timer denne kjøringen: {total:.2f}")
