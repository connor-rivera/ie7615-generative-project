"""Milestone 3 evaluation images and metric files (Notebook 08 only reads what this writes).

All at the final configuration (results/m3/final_config.json), seed = image_id:

  main        the 1,000 held-out captions x {stock SD, LoRA x0.5, LoRA x1.0}
              -> FID (+ bootstrap), KID, IS, CLIP score; the LoRA-strength curve is these three.
  guidance    the 200 sensitivity captions x guidance {1, 4, 7.5, 10, 15} x {stock, LoRA x1.0}
              -> KID, FID (n = 200), IS, CLIP: the fidelity vs. diversity curves.
  reference   real-vs-real: 500 held-out photos vs the other 500, the floor that FID / KID at
              this sample size can reach.

The 12 hard-case captions are held-out images, so their grid images come from "main".

  python -m src.m3.evaluate generate [--lora DIR]
  python -m src.m3.evaluate metrics  [--lora DIR]
"""
import argparse
import json

import numpy as np

from src.m3.metrics import (clip_scores, evaluate_folder, fid, inception_features, kid,
                            paired_diff, real_paths, save_json)
from src.m3.sampling import IMAGES_DIR, M3_DIR, image_path, run_jobs
from src.m3.sets import load_sets
from src.m3.sweep import GUIDANCE, load_final_config
from src.prompts import load_prompts
from src.split import load_split

METRICS_DIR = M3_DIR / "metrics"
DEFAULT_LORA = M3_DIR / "lora" / "coco_r8" / "final"
STRENGTHS = [0.0, 0.5, 1.0]
CURVE_MODELS = {"stock": 0.0, "LoRA": 1.0}


def held_out_entries():
    P = load_prompts()
    return [{"image_id": i, "seed": i, "prompt": P[i]} for i in load_split()["held_out"]]


def main_conditions():
    base = load_final_config()
    return {s: base.replace(lora_scale=s) for s in STRENGTHS}


def guidance_conditions():
    base = load_final_config()
    return {(m, g): base.replace(guidance=g, lora_scale=s)
            for m, s in CURVE_MODELS.items() for g in GUIDANCE}


def generate(lora_dir=DEFAULT_LORA):
    held = held_out_entries()
    sens = load_sets()["sensitivity"]
    # one pipeline with the adapter loaded; stock = adapter disabled
    gen = run_jobs([(c, e) for c in [main_conditions()[0.0]] for e in held], "eval-main",
                   lora_dir=lora_dir)
    gen = run_jobs([(c, e) for (m, g), c in guidance_conditions().items() if m == "stock"
                    for e in sens], "eval-guidance", gen=gen, lora_dir=lora_dir)
    gen = run_jobs([(c, e) for s, c in main_conditions().items() if s for e in held],
                   "eval-main", gen=gen, lora_dir=lora_dir)
    run_jobs([(c, e) for (m, g), c in guidance_conditions().items() if m == "LoRA"
              for e in sens], "eval-guidance", gen=gen, lora_dir=lora_dir)


def metrics():
    P = load_prompts()
    held = load_split()["held_out"]
    sens_ids = [e["image_id"] for e in load_sets()["sensitivity"]]
    main = {}
    for s, c in main_conditions().items():
        name = "stock" if s == 0 else f"LoRA x{s:g}"
        main[name] = evaluate_folder(IMAGES_DIR / c.key, P, held, c.key)
        main[name]["condition"] = c.key
        print(name, {k: v for k, v in main[name].items() if k in ("FID", "KID_mean", "IS_mean",
                                                                 "CLIP_mean")}, flush=True)
    clip = {n: clip_scores([image_path(c, i) for i in held], [P[i] for i in held], c.key)
            for n, c in zip(main, main_conditions().values())}
    paired = {f"{n} - stock": dict(zip(("mean", "ci95"), paired_diff(clip[n], clip["stock"])))
              for n in main if n != "stock"}
    pilot = {}
    for c in ("stock", "lora"):
        pilot[c] = evaluate_folder(M3_DIR.parent / "eval" / c, P, held, f"pilot_{c}",
                                   fid_boot=False)
    save_json({"config": json.loads((M3_DIR / "final_config.json").read_text()),
               "n": len(held), "reference": "1,000 real held-out photos, 512 center crop",
               "results": main, "clip_paired": paired,
               "pilot_2026_11_20": {"settings": "Euler / 10 steps / guidance 10, \"\" uncond, "
                                                "LoRA rank 8 4,000 steps (connor/part2-lora)",
                                    "results": pilot}}, METRICS_DIR / "main.json")

    curves = []
    for (m, g), c in guidance_conditions().items():
        r = evaluate_folder(IMAGES_DIR / c.key, P, sens_ids, c.key, fid_boot=False)
        curves.append({"model": m, "guidance": g, "condition": c.key, **r})
        print(m, g, round(r["KID_mean"], 5), round(r["CLIP_mean"], 2), flush=True)
    save_json({"n": len(sens_ids), "note": "FID at n=200 is biased high; compare only within "
               "this table. KID is the main fidelity measure here.", "rows": curves},
              METRICS_DIR / "guidance.json")

    rp = real_paths()
    f = inception_features(rp, "real_heldout")["pool"]
    perm = np.random.RandomState(0).permutation(len(f))
    a, b = f[perm[:500]], f[perm[500:]]
    k_mean, k_std, _ = kid(a, b)
    a200, rest = f[perm[:200]], f[perm[200:]]
    save_json({"FID_500_vs_500": fid(a, b), "KID_500_vs_500": [k_mean, k_std],
               "FID_200_vs_800": fid(a200, rest), "KID_200_vs_800": list(kid(a200, rest)[:2]),
               "note": "real photos vs real photos: the floor these metrics reach at this n"},
              METRICS_DIR / "reference.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["generate", "metrics", "all"])
    ap.add_argument("--lora", default=str(DEFAULT_LORA))
    a = ap.parse_args()
    if a.cmd in {"generate", "all"}:
        generate(a.lora)
    if a.cmd in {"metrics", "all"}:
        metrics()
