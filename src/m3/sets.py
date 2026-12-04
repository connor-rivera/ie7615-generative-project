"""Milestone 3 fixed caption sets, all drawn from the 1,000 HELD-OUT images (manifests/split.json).

Three disjoint sets, saved by image_id with their seeds (seed = image_id, the same convention as
the 1,000-image evaluation, so an image generated for a set at the final settings is the same
image the evaluation produces for that image_id):

  hard        12 hand-picked captions, 3 each: counts, colours, several objects, attribute
              binding. Visual grids only.
  sweep       50 seeded-random captions. Notebook 06b's scored sampler/steps/guidance sweep.
              (The plan said ~100; 50 keeps the 45-condition factorial at ~3.7 h on the Mac.
              Every condition sees the same captions and seeds, so comparisons are paired.)
  sensitivity 200 seeded-random captions, disjoint from the sweep so the settings are not
              judged on the captions that chose them. Guidance curves, embedding tests A/B.

The caption for every image is its prompts.json caption (one caption per image).

  python -m src.m3.sets          # writes manifests/m3_caption_sets.json (deterministic)
"""
import hashlib
import json
import random

from src.data import MANIFEST_DIR
from src.prompts import load_prompts
from src.split import SPLIT_PATH, load_split

SETS_PATH = MANIFEST_DIR / "m3_caption_sets.json"
SET_SEED = 7615
N_SWEEP, N_SENSITIVITY = 50, 200

# Picked by reading the held-out captions (2026-12-03). The caption is what makes it hard.
HARD_CASES = {
    "count": [389316, 41888, 396338],
    "colour": [193162, 309964, 39769],
    "several_objects": [209142, 453302, 513688],
    "attribute_binding": [27972, 157138, 163257],
}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_sets(seed=SET_SEED):
    prompts = load_prompts()
    held = load_split()["held_out"]
    hard_ids = [i for ids in HARD_CASES.values() for i in ids]
    assert set(hard_ids) <= set(held), "a hard case is not a held-out image"
    rest = [i for i in held if i not in set(hard_ids)]
    random.Random(seed).shuffle(rest)
    sweep = sorted(rest[:N_SWEEP])
    sens = sorted(rest[N_SWEEP:N_SWEEP + N_SENSITIVITY])
    entry = lambda i, **kw: {"image_id": i, "seed": i, "prompt": prompts[i], **kw}
    return {
        "note": __doc__.split("\n\n")[1],
        "split_sha256": sha256(SPLIT_PATH),
        "prompts_sha256": sha256(MANIFEST_DIR / "prompts.json"),
        "set_seed": seed,
        "seed_rule": "seed = image_id",
        "hard": [entry(i, type=t) for t, ids in HARD_CASES.items() for i in ids],
        "sweep": [entry(i) for i in sweep],
        "sensitivity": [entry(i) for i in sens],
    }


def check_sets(sets):
    held = set(load_split()["held_out"])
    groups = [{e["image_id"] for e in sets[k]} for k in ("hard", "sweep", "sensitivity")]
    assert [len(g) for g in groups] == [12, N_SWEEP, N_SENSITIVITY]
    assert all(g <= held for g in groups), "every set must come from the held-out split"
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]), \
        "sets must be disjoint"


def load_sets(path=SETS_PATH):
    return json.loads(path.read_text())


def main():
    sets = make_sets()
    check_sets(sets)
    SETS_PATH.write_text(json.dumps(sets, indent=1))
    for k in ("hard", "sweep", "sensitivity"):
        print(f"{k:12s} {len(sets[k]):4d} captions")
    for e in sets["hard"]:
        print(f"  [{e['type']}] {e['image_id']}: {e['prompt']}")
    print(f"Wrote {SETS_PATH}")


if __name__ == "__main__":
    main()
