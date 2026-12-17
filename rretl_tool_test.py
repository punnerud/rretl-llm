"""Røyktest av det frittstående skriptet rretl_tool.py på en GPU (laster begge modellene og mapper.npz fra HF)."""
import modal

from sft import eval_image

app = modal.App("rretl-tool-test")
img = eval_image.add_local_python_source("rretl_tool", "physlib", "split_merge", "sft", "plan_split")


@app.function(image=img, gpu="A10G", timeout=2400)
def run(n_syn: int = 6, max_tokens: int = 2048):
    import random
    import time
    from split_merge import make_tree_problem
    import rretl_tool as S
    r0 = random.Random(0)
    probs = [make_tree_problem(r0, width=r0.choice([2, 3])) for _ in range(200)][:n_syn]
    qs = [(p["q"], p["answer"]) for p in probs] + [
        ("A 2.0 kg ball is dropped from rest from a height of 20 m. Neglecting air resistance, what is its speed just before it hits the ground?", 19.8),
        ("Write the derivative of x^3 sin(x).", None)]
    t0 = time.time()
    loop = S.ToolLoop()
    print(f"lastet på {time.time() - t0:.0f}s", flush=True)
    out = []
    for q, gold in qs:
        t = time.time()
        r = loop.answer(q, max_total=max_tokens)
        ok = None
        if gold is not None and r["answer"]:
            v = [x for _, _, x, _ in S.numbers(r["answer"])]
            ok = bool(v) and abs(v[0] - gold) <= 0.02 * abs(gold)
        out.append({"q": q[:80], "gold": gold, "svar": r["answer"], "riktig": ok, "tilbudt": r["tool_offered"],
                    "konf": r["confidence"], "kall": r["calls"], "tokens": r["tokens"], "s": round(time.time() - t)})
        print(out[-1], flush=True)
    print("--- eksempelspor ---\n" + loop.answer(qs[0][0], max_total=max_tokens)["trace"][:2500])
    return out


@app.local_entrypoint()
def main():
    run.remote()
