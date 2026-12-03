"""generate(prompt): the project's end product. Any prompt in, the closest image we can make out.

Loads the ONE final configuration chosen in Milestone 3 (results/m3/final_config.json:
sampler, steps, guidance, CLIP layer, unconditioned side) and the trained COCO LoRA
(results/m3/lora/coco_r8/final), on cuda, mps or cpu.

    from src.m3.generate import generate
    img = generate("A red bus parked beside a snowy mountain road", seed=7)
    img.save("bus.png")

  python -m src.m3.generate "a prompt" [--seed N] [--out file.png] [--lora-scale 1.0]

Limits that stay with any SD 1.5 + CLIP model (measured in Notebook 08): prompts are cut at
77 CLIP tokens, and counts, spatial relations and colour-to-object binding are often wrong.
"""
import argparse
import json
import random

from src.m3.sampling import M3_DIR, Condition, Generator

FINAL_CONFIG = M3_DIR / "final_config.json"
FINAL_LORA = M3_DIR / "lora" / "coco_r8" / "final"
_model = None


def load_model(lora_dir=FINAL_LORA):
    global _model
    if _model is None or _model.lora_dir != str(lora_dir):
        _model = Generator(lora_dir=lora_dir)
    return _model


def final_condition(**overrides):
    d = json.loads(FINAL_CONFIG.read_text())
    return Condition.from_dict({**d, **overrides})


def generate(prompt, seed=None, lora_scale=None, **overrides):
    """Return a 512x512 PIL image for `prompt`. seed=None picks a random seed (stored in
    img.info["seed"]); overrides (sampler, steps, guidance, layer, uncond) change one setting."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty text")
    seed = random.randrange(2 ** 31) if seed is None else int(seed)
    cond = final_condition(**overrides, **({} if lora_scale is None else
                                           {"lora_scale": lora_scale}))
    img, info = load_model()(prompt.strip(), seed, cond)
    img.info.update({"seed": seed, "condition": cond.key, "seconds": round(info["seconds"], 2),
                     "nsfw_flag": info["nsfw"]})
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prompt")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--lora-scale", type=float)
    ap.add_argument("--out", default="generated.png")
    a = ap.parse_args()
    im = generate(a.prompt, seed=a.seed, lora_scale=a.lora_scale)
    im.save(a.out)
    print(f"saved {a.out} · seed {im.info['seed']} · {im.info['condition']} · {im.info['seconds']}s")
