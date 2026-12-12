"""Vektmerging (WiSE-FT / model soup) av ferdige sjekkpunkter, på CPU i Modal.

  modal run merge.py --out /cache/ckpt/m50_sft6 --models base,/cache/ckpt/sft6_mix --weights 0.5,0.5

Lineær interpolasjon av alle parametre: w = sum_i a_i * w_i. Med base + finjustert modell trekker det modellen
tilbake mot basen (mindre glemsel, kortere svar), mens mye av finjusteringen beholdes.
"""
import modal

from sft import BASE, train_image, vol

app = modal.App("merge")
img = train_image.add_local_python_source("sft")


@app.function(image=img, volumes={"/cache": vol}, cpu=8, memory=32768, timeout=1800)
def merge(out: str, models: list, weights: list):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    paths = [BASE if m == "base" else m for m in models]
    acc = None
    for p, a in zip(paths, weights):
        sd = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32).state_dict()
        if acc is None:
            acc = {k: v * a for k, v in sd.items()}
        else:
            for k in acc:
                acc[k] += sd[k] * a
        del sd
    model = AutoModelForCausalLM.from_pretrained(paths[-1], torch_dtype=torch.float32)
    model.load_state_dict(acc)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(paths[-1]).save_pretrained(out)
    vol.commit()
    return out


@app.local_entrypoint()
def main(out: str, models: str, weights: str):
    w = [float(x) for x in weights.split(",")]
    print(merge.remote(out, models.split(","), w))
