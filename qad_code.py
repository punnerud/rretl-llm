"""RFS vs STE kvantiseringsbevisst self-distillation av kode-resonneringsmodellen (etter SFT).

Lærer = SFT-modellen (bf16). Student = samme modell med INT{bits} vekter per gruppe (lærbar skala).
Data = SFT-sporene (pakket i blokker). Tap = forward-KL, chunket over tokens.
Lagrer avkvantisert bf16-sjekkpunkt (vekter = q*s) slik at sft.py-evalen (vLLM) måler den kvantiserte modellen.

  modal run qad_code.py --teacher /cache/ckpt/sft1 --bits 3 --steps 300
"""
import json
import math
import os
import time

import modal

SEQ = 2048
RESULTS_DIR = "/mnt/HC_Volume_106406885/modell2/results"
app = modal.App("qad-code")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers>=4.51,<5", "numpy", "safetensors")
    .env({"HF_HOME": "/cache/hf"})
)
vol = modal.Volume.from_name("rfs-cache", create_if_missing=True)


@app.function(image=image, volumes={"/cache": vol}, gpu="H100", timeout=3 * 3600)
def qad(cfg: dict):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    vol.reload()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    A, bits, gs = cfg["A"], cfg["bits"], cfg["group"]
    qmax = 2**bits - 1
    C = math.sqrt(2) * math.pi * A

    class RoundRFS(torch.autograd.Function):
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
        def __init__(self, lin):
            super().__init__()
            W = lin.weight.data.float()
            out, inn = W.shape
            Wg = W.view(out, inn // gs, gs)
            wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
            best_err = torch.full_like(wmin, float("inf"))
            best_s, best_z = torch.zeros_like(wmin), torch.zeros_like(wmin)
            for r in torch.linspace(1.0, 0.4, 25).tolist():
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

        def qweight(self):
            out, inn = self.weight.shape
            x = self.weight.view(out, -1, gs) / self.scale
            q = torch.clamp(RoundRFS.apply(x) + self.zero, 0, qmax) - self.zero
            return (q * self.scale).view(out, inn)

        def forward(self, inp):
            return F.linear(inp, self.qweight().to(inp.dtype))

    teacher = AutoModelForCausalLM.from_pretrained(cfg["teacher"], torch_dtype=torch.bfloat16).to(dev).eval()
    student = AutoModelForCausalLM.from_pretrained(cfg["teacher"], torch_dtype=torch.float32).to(dev)
    qlayers = []
    for layer in student.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in list(parent.named_children()):
                if isinstance(mod, nn.Linear):
                    assert mod.bias is None
                    ql = QLinear(mod)
                    setattr(parent, name, ql)
                    qlayers.append((parent, name, ql))
    student.model.embed_tokens.weight.requires_grad_(False)
    student.lm_head.weight.requires_grad_(False)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False

    ids = torch.from_numpy(np.load(f"{cfg['data']}/ids.npy").astype(np.int64))
    nblk = len(ids) // SEQ
    blocks = ids[: nblk * SEQ].view(nblk, SEQ)
    perm = torch.randperm(nblk, generator=torch.Generator().manual_seed(cfg["seed"]))
    blocks = blocks[perm]
    Wt, Ws = teacher.lm_head.weight, student.lm_head.weight

    def kl_chunk(hs, ht):
        ls = F.log_softmax(F.linear(hs, Ws.to(hs.dtype)).float(), -1)
        lt = F.log_softmax(F.linear(ht, Wt).float(), -1)
        return F.kl_div(ls, lt, log_target=True, reduction="sum")

    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.0)
    steps, micro, accum = cfg["steps"], cfg["micro"], cfg["accum"]
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    held = blocks[-32:].to(dev)  # holdt-ut blokker for KL-måling
    blocks = blocks[:-32]
    assert steps * micro * accum <= len(blocks), f"for lite data: {len(blocks)} blokker"

    @torch.no_grad()
    def held_kl():
        student.eval()
        tot = 0.0
        for i in range(0, len(held), 4):
            b = held[i : i + 4]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ht = teacher.model(b).last_hidden_state.reshape(-1, Wt.size(1))
                hs = student.model(b).last_hidden_state.reshape(-1, Wt.size(1))
                tot += sum(kl_chunk(hs[j : j + 2048], ht[j : j + 2048]).item() for j in range(0, len(hs), 2048))
        student.train()
        return tot / held.numel()

    res = {"cfg": cfg, "loss": [], "held_kl": [(0, held_kl())]}
    print("held-out KL steg 0 (RTN):", res["held_kl"][-1], flush=True)
    pos, t0 = 0, time.time()
    for step in range(1, steps + 1):
        tot = 0.0
        for _ in range(accum):
            b = blocks[pos : pos + micro].to(dev)
            pos += micro
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    ht = teacher.model(b).last_hidden_state.reshape(-1, Wt.size(1))
                hs = student.model(b).last_hidden_state.reshape(-1, Wt.size(1))
                loss = sum(checkpoint(kl_chunk, hs[j : j + 2048], ht[j : j + 2048], use_reentrant=False)
                           for j in range(0, len(hs), 2048)) / (b.numel() * accum)
            loss.backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        res["loss"].append(tot)
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{steps} kl {tot:.4f} gn {gn:.3f} tok/s {step * micro * accum * SEQ / (time.time() - t0):,.0f}", flush=True)
        if cfg["eval_every"] and step % cfg["eval_every"] == 0:
            res["held_kl"].append((step, held_kl()))
            print("held-out KL", res["held_kl"][-1], flush=True)
    if not cfg["eval_every"] or steps % cfg["eval_every"]:
        res["held_kl"].append((steps, held_kl()))
    print("held-out KL slutt", res["held_kl"][-1], flush=True)

    # avkvantiser og lagre som vanlig bf16-modell
    with torch.no_grad():
        for parent, name, ql in qlayers:
            lin = nn.Linear(ql.weight.size(1), ql.weight.size(0), bias=False, device=dev)
            lin.weight.copy_(ql.qweight())
            setattr(parent, name, lin)
    outdir = f"/cache/ckpt/{cfg['name']}"
    student.config.use_cache = True
    student.to(torch.bfloat16).save_pretrained(outdir, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["teacher"]).save_pretrained(outdir)
    vol.commit()
    wall = time.time() - t_start
    res.update(wall_s=wall, gpu_hours=wall / 3600, ckpt=outdir, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    return res


@app.local_entrypoint()
def main(teacher: str = "/cache/ckpt/sft1", data: str = "/cache/sft", bits: str = "3", steps: int = 300,
         amps: str = "0,0.184", lr: float = 1e-5, eval_every: int = 100, prefix: str = "q"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    base = dict(teacher=teacher, data=data, group=128, lr=lr, micro=4, accum=2, seed=0, eval_every=eval_every)
    cfgs = []
    for b in map(int, bits.split(",")):
        for a in map(float, amps.split(",")):
            tag = "rtn" if steps == 0 else ("rfs" if a else "ste")
            cfgs.append(dict(base, bits=b, A=a, steps=steps, name=f"{prefix}w{b}_{tag}"))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for r in qad.map(cfgs, return_exceptions=True):
        if isinstance(r, Exception):
            print("FEIL:", repr(r))
            continue
        path = f"{RESULTS_DIR}/{stamp}_qad_{r['cfg']['name']}.json"
        json.dump(r, open(path, "w"), indent=1)
        print(f"{r['cfg']['name']}: held-out KL {r['held_kl'][0][1]:.4f} -> {r['held_kl'][-1][1]:.4f} | "
              f"{r['peak_mem_gb']:.1f} GB | {r['gpu_hours']:.2f} GPU-t | ckpt {r['ckpt']} -> {path}")
