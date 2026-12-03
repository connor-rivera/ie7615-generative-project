"""Milestone 3 scored sweep + embedding tests (Notebook 06_m3_scored_sweep).

Stage 1, sampling sweep (stock SD 1.5, 50 sweep captions, seed = image_id, "" unconditioned):
    guidance {1, 4, 7.5, 10, 15} x sampler {PNDM, DDIM, Euler} x steps {10, 20, 30}
    = 45 conditions, 2,250 images. Every image is CLIP-scored.

    Selection rule (written down before any result was seen, 2026-12-03; same spirit as the
    pilot's rule of 2026-11-20):
      1. best = the highest mean CLIP score over the 50 captions;
      2. candidates = conditions within 1% of best;
      3. pick the LOWEST guidance among them (high guidance buys alignment with saturation and
         lost diversity, which CLIP score does not see), then the FEWEST steps (speed for the
         thousands of evaluation images), then the higher CLIP score.

Stage 2, embedding choice (200 sensitivity captions, at the stage-1 winner), a 2 x 2 design:
    A: final CLIP layer vs penultimate (clip_skip=1)
    B: "" vs the Milestone 1-2 negative prompt on the unconditioned side of guidance
    Rule: a variant replaces the default (final, "") only if its paired CLIP gain over the default
    has a 95% CI above 0 AND its KID is no worse than the default's KID + 1 std. Among variants
    that pass, the highest mean CLIP wins. Otherwise the default stays.

Writes results/m3/sweep/{sweep_summary.csv, selection.json, embedding.json} and
results/m3/final_config.json (the one configuration used from here on).

  python -m src.m3.sweep generate      # stage 1 images
  python -m src.m3.sweep select        # score + choose sampler/steps/guidance
  python -m src.m3.sweep embedding     # stage 2 images + metrics + choice -> final_config.json
  python -m src.m3.sweep all
"""
import csv
import json
import sys
from collections import defaultdict
from itertools import product

import numpy as np

from src.m3.metrics import clip_scores, evaluate_folder, mean_ci, paired_diff
from src.m3.sampling import (IMAGES_DIR, M3_DIR, Condition, image_path, read_runs, run_jobs)
from src.m3.sets import load_sets

SWEEP_DIR = M3_DIR / "sweep"
FINAL_CONFIG = M3_DIR / "final_config.json"
GUIDANCE = [1.0, 4.0, 7.5, 10.0, 15.0]
SAMPLERS = ["PNDM", "DDIM", "Euler"]
STEPS = [10, 20, 30]
TOL = 0.01


def sweep_conditions():
    return [Condition(sampler=s, steps=n, guidance=g)
            for g, s, n in product(GUIDANCE, SAMPLERS, STEPS)]


def sweep_jobs():
    caps = load_sets()["sweep"]
    return [(c, e) for c in sweep_conditions() for e in caps]


def generate(gen=None):
    return run_jobs(sweep_jobs(), study="sweep", gen=gen)


def _seconds():
    """mean pipeline seconds per condition key, from runs.csv."""
    sec = defaultdict(list)
    for r in read_runs():
        sec[r["condition"]].append(float(r["pipeline_seconds"]))
    return {k: float(np.mean(v)) for k, v in sec.items()}


def summarize():
    caps = load_sets()["sweep"]
    secs = _seconds()
    rows = []
    for c in sweep_conditions():
        paths = [image_path(c, e["image_id"]) for e in caps]
        s = clip_scores(paths, [e["prompt"] for e in caps], c.key)
        m, ci = mean_ci(s)
        rows.append({"condition": c.key, "sampler": c.sampler, "steps": c.steps,
                     "guidance": c.guidance, "n": len(s), "clip_mean": m, "clip_lo": ci[0],
                     "clip_hi": ci[1], "seconds": secs.get(c.key, float("nan")),
                     "_scores": s})
    return rows


def choose(rows):
    best = max(r["clip_mean"] for r in rows)
    cands = [r for r in rows if r["clip_mean"] >= best * (1 - TOL)]
    win = sorted(cands, key=lambda r: (r["guidance"], r["steps"], -r["clip_mean"]))[0]
    return win, best, cands


def select():
    rows = summarize()
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    with open(SWEEP_DIR / "sweep_summary.csv", "w", newline="") as f:
        cols = [k for k in rows[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{k: r[k] for k in cols} for r in rows])
    win, best, cands = choose(rows)
    top = max(rows, key=lambda r: r["clip_mean"])
    d_mean, d_ci = paired_diff(top["_scores"], win["_scores"])
    out = {
        "rule": __doc__.split("Selection rule")[1].split("Stage 2")[0].strip(),
        "best_clip": best, "best_condition": top["condition"],
        "threshold": best * (1 - TOL),
        "candidates": [r["condition"] for r in cands],
        "winner": {"condition": win["condition"], "sampler": win["sampler"],
                   "steps": win["steps"], "guidance": win["guidance"],
                   "clip_mean": win["clip_mean"], "clip_ci95": [win["clip_lo"], win["clip_hi"]],
                   "seconds": win["seconds"]},
        "best_minus_winner_paired": {"mean": d_mean, "ci95": d_ci},
    }
    (SWEEP_DIR / "selection.json").write_text(json.dumps(out, indent=1))
    print(f"best {top['condition']} CLIP {best:.2f}; {len(cands)} within 1%; "
          f"winner {win['condition']} CLIP {win['clip_mean']:.2f}, {win['seconds']:.1f}s")
    return out


def winner_condition():
    w = json.loads((SWEEP_DIR / "selection.json").read_text())["winner"]
    return Condition(sampler=w["sampler"], steps=int(w["steps"]), guidance=float(w["guidance"]))


EMBEDDING_VARIANTS = {"default (final, \"\")": dict(layer="final", uncond="empty"),
                      "A: penultimate layer": dict(layer="penultimate", uncond="empty"),
                      "B: negative prompt": dict(layer="final", uncond="negative"),
                      "A+B": dict(layer="penultimate", uncond="negative")}


def embedding_conditions(base=None):
    base = base or winner_condition()
    return {name: base.replace(**kw) for name, kw in EMBEDDING_VARIANTS.items()}


def embedding(gen=None):
    sens = load_sets()["sensitivity"]
    conds = embedding_conditions()
    gen = run_jobs([(c, e) for c in conds.values() for e in sens], study="embedding", gen=gen)
    caps = {e["image_id"]: e["prompt"] for e in sens}
    ids = [e["image_id"] for e in sens]
    res = {}
    for name, c in conds.items():
        m = evaluate_folder(IMAGES_DIR / c.key, caps, ids, c.key, fid_boot=False)
        m["condition"] = c.key
        m["_clip"] = clip_scores([image_path(c, i) for i in ids], [caps[i] for i in ids], c.key)
        res[name] = m
    default = res['default (final, "")']
    passed = []
    for name, m in res.items():
        if m is default:
            continue
        m["clip_gain_vs_default"], m["clip_gain_ci95"] = paired_diff(m["_clip"], default["_clip"])
        m["passes_rule"] = bool(m["clip_gain_ci95"][0] > 0 and
                                m["KID_mean"] <= default["KID_mean"] + default["KID_std"])
        if m["passes_rule"]:
            passed.append(name)
    chosen = max(passed, key=lambda n: res[n]["CLIP_mean"]) if passed else 'default (final, "")'
    for m in res.values():
        m.pop("_clip")
    out = {"rule": __doc__.split("Stage 2")[1].split("Writes")[0].strip(),
           "n_captions": len(ids), "results": res, "chosen": chosen}
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    (SWEEP_DIR / "embedding.json").write_text(json.dumps(out, indent=1))
    final = conds[chosen]
    FINAL_CONFIG.write_text(json.dumps({
        "sampler": final.sampler, "steps": final.steps, "guidance": final.guidance,
        "layer": final.layer, "uncond": final.uncond, "lora_scale": 1.0,
        "why": {"sampling": "results/m3/sweep/selection.json",
                "embedding": "results/m3/sweep/embedding.json"},
        "lora": "results/m3/lora/coco_r8/final (set after Notebook 07_m3)"}, indent=1))
    print(f"embedding choice: {chosen} -> {final.key}")
    for n, m in res.items():
        print(f"  {n:24s} CLIP {m['CLIP_mean']:.2f}  KID {m['KID_mean']:.4f}±{m['KID_std']:.4f}"
              f"  FID(n=200) {m['FID']:.1f}" + (f"  gain {m['clip_gain_vs_default']:+.2f} "
                                                 f"{np.round(m['clip_gain_ci95'], 2).tolist()}"
                                                 if "clip_gain_vs_default" in m else ""))
    return out


def load_final_config():
    d = json.loads(FINAL_CONFIG.read_text())
    return Condition.from_dict(d)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in {"generate", "all"}:
        g = generate()
    else:
        g = None
    if cmd in {"select", "all"}:
        select()
    if cmd in {"embedding", "all"}:
        embedding(gen=g)
    if cmd not in {"generate", "select", "embedding", "all"}:
        sys.exit(__doc__)
