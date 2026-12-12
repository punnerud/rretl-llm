import modal
from sft import app, eval_image, run_program, load_code_tasks

@app.function(image=eval_image.add_local_python_source("sft"), cpu=8, timeout=3600)
def check_public():
    from concurrent.futures import ThreadPoolExecutor
    from datasets import load_dataset
    tasks = load_code_tasks()
    canon = [ex["prompt"] + ex["canonical_solution"] for ex in load_dataset("evalplus/humanevalplus", split="test")]
    canon += [ex["code"] for ex in load_dataset("evalplus/mbppplus", split="test")]
    assert len(canon) == len(tasks)
    progs = ["\n".join([t["imports"], c, "", t["public"]]) for t, c in zip(tasks, canon)]
    # negativ kontroll: tom funksjonskropp skal feile offentlig test
    bad = ["\n".join([t["imports"], c.split("def ")[0] + "def " + c.split("def ")[1].split(":")[0] + ":\n    return None\n", "", t["public"]])
           for t, c in zip(tasks, canon)]
    with ThreadPoolExecutor(8) as p:
        ok = list(p.map(lambda x: run_program(x, 10), progs))
        nb = list(p.map(lambda x: run_program(x, 10), bad))
    out = {}
    for t, a, b in zip(tasks, ok, nb):
        d = out.setdefault(t["task"], [0, 0, 0]); d[0] += a; d[1] += b; d[2] += 1
    return {k: {"canonical_pass_public": v[0], "return_None_pass_public": v[1], "n": v[2]} for k, v in out.items()}

@app.local_entrypoint()
def main():
    print(check_public.remote())
