"""Milestone 3 evaluation images and metric files (Notebook 08 only reads what this writes).

All at the final configuration (results/m3/final_config.json), seed = image_id:

  main        the 1,000 held-out captions x {stock SD, LoRA x0.5, LoRA x1.0}
              -> FID (+ bootstrap), KID, IS, CLIP score; the LoRA-strength curve is these three.
  guidance    the 200 sensitivity captions x guidance {1, 4, 7.5, 10, 15} x {stock, LoRA x1.0}
              -> KID, FID (n = 200), IS, CLIP: the fidelity vs. diversity curves.
  reference   real-vs-real at the same sample sizes: 1,000 (and 200) real TRAIN photos, seeded,
              vs the 1,000 real held-out photos: the floor FID / KID reach at that n.

The 12 hard-case captions are held-out images, so their grid images come from "main".

  python -m src.m3.evaluate generate [--lora DIR]
  python -m src.m3.evaluate metrics  [--lora DIR]
"""
import argparse
import json

import numpy as np
import torch

from src.m3.metrics import (clip_scores, evaluate_folder, fid, fid_paired_diff,
                            inception_features, kid, paired_diff, real_paths, save_json)
from src.m3.sampling import IMAGES_DIR, M3_DIR, image_path, read_runs, run_jobs
from src.m3.sets import load_sets
from src.m3.sweep import GUIDANCE, load_final_config
from src.prompts import load_prompts
from src.split import load_split

METRICS_DIR = M3_DIR / "metrics"
REAL_TRAIN_DIR = M3_DIR / "real_train"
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


def flagged(conditions):
    """{condition key: sorted image_ids} the SD safety checker blacked out (runs.csv)."""
    keys = {c.key for c in conditions}
    out = {k: [] for k in keys}
    for r in read_runs():
        if r["condition"] in keys and r["safety_checker_flag"].lower() in {"true", "1"}:
            out[r["condition"]].append(int(r["image_id"]))
    return {k: sorted(v) for k, v in out.items()}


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
    real_pool = inception_features(real_paths(), "real_heldout")["pool"]
    pools = {n: inception_features([image_path(c, i) for i in held], c.key)["pool"]
             for n, c in zip(main, main_conditions().values())}
    fid_paired = {f"{n} - stock": fid_paired_diff(pools[n], pools["stock"], real_pool)
                  for n in main if n != "stock"}
    # SD's safety checker returns an all-black image when it flags one (false positives on food,
    # animals and people included). Those images stay in the main numbers above (they are what
    # the system outputs); this re-scores every model on the captions flagged in NONE of them.
    flags = flagged(main_conditions().values())
    any_flag = sorted({i for v in flags.values() for i in v})
    kept = [i for i in held if i not in set(any_flag)]
    unflagged = {}
    for n, c in zip(main, main_conditions().values()):
        unflagged[n] = evaluate_folder(IMAGES_DIR / c.key, P, kept, c.key, fid_boot=False)
    unflagged_paired = {f"{n} - stock": dict(zip(("mean", "ci95"),
                        paired_diff(clip[n][[held.index(i) for i in kept]],
                                    clip["stock"][[held.index(i) for i in kept]])))
                        for n in main if n != "stock"}
    safety = {"flagged": {n: flags[c.key] for n, c in zip(main, main_conditions().values())},
              "n_flagged_any": len(any_flag), "n_kept": len(kept),
              "results_unflagged": unflagged, "clip_paired_unflagged": unflagged_paired}
    pilot = {}
    for c in ("stock", "lora"):
        pilot[c] = evaluate_folder(M3_DIR.parent / "eval" / c, P, held, f"pilot_{c}",
                                   fid_boot=False)
    save_json({"config": json.loads((M3_DIR / "final_config.json").read_text()),
               "n": len(held), "reference": "1,000 real held-out photos, 512 center crop",
               "results": main, "clip_paired": paired, "fid_paired": fid_paired,
               "safety_checker": safety,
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

    reference()


def reference(n=1000, n_small=200, seed=7615):
    """Real-vs-real floor at the sample sizes used: n seeded TRAIN photos (never generated
    from, never evaluated) vs the 1,000 real held-out photos, through the same 512 center crop."""
    from src.data import load_image, load_manifest
    from src.m3.coco_images import ensure_images
    train_ids = sorted(np.random.RandomState(seed).choice(load_split()["train"], n,
                                                          replace=False).tolist())
    ensure_images(train_ids)
    REAL_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {e["image_id"]: e for e in load_manifest()["images"]}
    paths = [REAL_TRAIN_DIR / f"img{i}.png" for i in train_ids]
    for i, p in zip(train_ids, paths):
        if not p.exists():
            load_image(by_id[i]).save(p)
    real = inception_features(real_paths(), "real_heldout")["pool"]
    tr = inception_features(paths, f"real_train{n}")["pool"]
    small = tr[torch.from_numpy(np.random.RandomState(seed).permutation(n)[:n_small])]
    save_json({f"FID_train{n}_vs_heldout": fid(tr, real),
               f"KID_train{n}_vs_heldout": list(kid(tr, real)[:2]),
               f"FID_train{n_small}_vs_heldout": fid(small, real),
               f"KID_train{n_small}_vs_heldout": list(kid(small, real)[:2]),
               "train_ids": train_ids,
               "note": f"real photos vs the 1,000 real held-out photos, at the generated sets' n "
                       f"({n} main, {n_small} guidance/embedding): the floor these metrics reach"},
              METRICS_DIR / "reference.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["generate", "metrics", "reference", "all"])
    ap.add_argument("--lora", default=str(DEFAULT_LORA))
    a = ap.parse_args()
    if a.cmd in {"generate", "all"}:
        generate(a.lora)
    if a.cmd in {"metrics", "all"}:
        metrics()
    if a.cmd == "reference":
        reference()
