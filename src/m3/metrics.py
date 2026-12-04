"""Milestone 3 metrics: FID, KID, Inception Score and CLIP score, with error bars.

Ported from connor/part2-lora (src/evaluate.py, src/clip_score.py) so that the numbers match the
pilot exactly, then split into "features once, metrics many times": Inception features and CLIP
scores are computed once per image and cached, so subsets (the 200-caption sensitivity set),
bootstraps and paired comparisons cost almost nothing.

  FID  torch-fidelity's Inception-v3 (inception-v3-compat, 2048-d pool features), Frechet
       distance to the 1,000 real held-out photos (512 center crop). Error bar: bootstrap std
       over the generated images (real statistics fixed); fid_paired_diff() compares two models
       on the same captions. Biased high at small n, so values at n=200
       are only comparable with other n=200 values.
  KID  same features, polynomial-kernel MMD^2, mean +- std over random subsets (torch-fidelity
       convention; subset size = min(500, n)). Unbiased, so it is the main fidelity number for
       the 200-caption studies.
  IS   torch-fidelity's logits_unbiased, 10 splits, mean +- std. Needs no real images.
  CLIP 100 * max(cos(image, caption), 0) with openai/clip-vit-large-patch14 (torchmetrics
       convention). Error bar: 95% bootstrap CI over captions; paired_diff() compares two
       conditions on the same captions. transformers 5 fix kept: get_image_features returns an
       object, so the score uses a full forward pass and reads image_embeds / text_embeds.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import PROJECT_ROOT

FEATURE_DIR = PROJECT_ROOT / "results" / "m3" / "features"
CLIP_CSV = PROJECT_ROOT / "results" / "m3" / "clip_scores.csv"
CLIP_ID = "openai/clip-vit-large-patch14"
KID_SUBSETS = 100
BOOT = 200
RNG_SEED = 2020


def _image_id(path):
    return int(Path(path).stem.replace("img", ""))


# ------------------------------------------------------------------------- Inception features
_extractor = None


def _inception():
    global _extractor
    if _extractor is None:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        _extractor = FeatureExtractorInceptionV3("inception-v3-compat",
                                                 ["2048", "logits_unbiased"]).eval()
    return _extractor


@torch.no_grad()
def inception_features(paths, cache_name, batch=50):
    """{"ids": [..], "pool": (N, 2048) float64, "logits": (N, 1008) float64} for these files,
    in the order given. Cached in results/m3/features/<cache_name>.pt (keyed by image_id; the
    cache is per folder, so delete it if the folder's images are regenerated)."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = FEATURE_DIR / f"{cache_name}.pt"
    cache = torch.load(cpath) if cpath.exists() else {}
    paths = [Path(p) for p in paths]
    todo = [p for p in paths if _image_id(p) not in cache]
    if todo:
        fe = _inception()  # CPU: deterministic and avoids mps memory growth; ~20-40 img/s
        for k in range(0, len(todo), batch):
            chunk = todo[k:k + batch]
            x = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)
                             for p in chunk])
            pool, logits = fe(x)
            for p, f, l in zip(chunk, pool, logits):
                cache[_image_id(p)] = (f.double(), l.double())
        torch.save(cache, cpath)
    ids = [_image_id(p) for p in paths]
    return {"ids": ids, "pool": torch.stack([cache[i][0] for i in ids]),
            "logits": torch.stack([cache[i][1] for i in ids])}


def fid(pool_gen, pool_real):
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
    return fid_statistics_to_metric(fid_features_to_statistics(pool_gen),
                                    fid_features_to_statistics(pool_real), False
                                    )["frechet_inception_distance"]


def _fid_stats(pool):
    from torch_fidelity.metric_fid import fid_features_to_statistics
    return fid_features_to_statistics(pool)


def _fid_from_stats(a, b):
    from torch_fidelity.metric_fid import fid_statistics_to_metric
    return fid_statistics_to_metric(a, b, False)["frechet_inception_distance"]


def fid_bootstrap(pool_gen, pool_real, n_boot=BOOT, seed=RNG_SEED):
    """FID's spread (std) when the generated set is resampled with the real statistics fixed.

    Only the spread is reported. A resample repeats some images, which FID reads as lost
    diversity, so every bootstrap FID sits above the observed one (about +15 at n = 1,000):
    percentiles of the bootstrap values are NOT a confidence interval for FID."""
    real = _fid_stats(pool_real)
    rng = np.random.RandomState(seed)
    vals = [_fid_from_stats(_fid_stats(pool_gen[torch.from_numpy(
        rng.randint(0, len(pool_gen), len(pool_gen)))]), real) for _ in range(n_boot)]
    return float(np.std(vals))


def fid_paired_diff(pool_a, pool_b, pool_real, n_boot=BOOT, seed=RNG_SEED):
    """FID(a) - FID(b) for two generated sets made from the same captions and seeds (row i of
    both pools is the same caption). Each bootstrap resamples the captions once and applies the
    same indices to both sets, so the repeat bias above cancels in the difference.
    Returns observed difference, bootstrap std and observed +- 1.96 std."""
    real = _fid_stats(pool_real)
    obs = _fid_from_stats(_fid_stats(pool_a), real) - _fid_from_stats(_fid_stats(pool_b), real)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = torch.from_numpy(rng.randint(0, len(pool_a), len(pool_a)))
        diffs.append(_fid_from_stats(_fid_stats(pool_a[idx]), real)
                     - _fid_from_stats(_fid_stats(pool_b[idx]), real))
    sd = float(np.std(diffs))
    return {"mean": float(obs), "std": sd, "ci95": [float(obs - 1.96 * sd), float(obs + 1.96 * sd)]}


def kid(pool_gen, pool_real, subset_size=500, subsets=KID_SUBSETS):
    from torch_fidelity.metric_kid import kid_features_to_metric
    size = min(subset_size, len(pool_gen), len(pool_real))
    m = kid_features_to_metric(pool_gen, pool_real, kid_subsets=subsets, kid_subset_size=size,
                               kid_degree=3, kid_gamma=None, kid_coef0=1, rng_seed=RNG_SEED,
                               verbose=False)
    return m["kernel_inception_distance_mean"], m["kernel_inception_distance_std"], size


def inception_score(logits, splits=10):
    from torch_fidelity.metric_isc import isc_features_to_metric
    m = isc_features_to_metric(logits, splits=splits, shuffle=True, rng_seed=RNG_SEED)
    return m["inception_score_mean"], m["inception_score_std"]


# --------------------------------------------------------------------------------- CLIP score
class ClipScorer:
    def __init__(self, device=None):
        from transformers import CLIPModel, CLIPProcessor
        from src.m3.sampling import select_device
        self.device = device or select_device()
        self.model = CLIPModel.from_pretrained(CLIP_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_ID)

    @torch.inference_mode()
    def score(self, images, captions, batch_size=16):
        out = []
        for i in range(0, len(images), batch_size):
            imgs = [Image.open(x).convert("RGB") if not isinstance(x, Image.Image) else x
                    for x in images[i:i + batch_size]]
            inputs = self.processor(text=captions[i:i + batch_size], images=imgs,
                                    return_tensors="pt", padding=True, truncation=True,
                                    max_length=77).to(self.device)
            o = self.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                           pixel_values=inputs["pixel_values"])
            img = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
            txt = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
            out += (100 * (img * txt).sum(-1).clamp(min=0)).float().cpu().tolist()
        return out


_scorer = None


def clip_scores(paths, captions, key):
    """Per-image CLIP scores, cached in results/m3/clip_scores.csv under (key, image_id)."""
    global _scorer
    cache = {}
    if CLIP_CSV.exists():
        for r in csv.DictReader(open(CLIP_CSV)):
            cache[(r["key"], int(r["image_id"]))] = float(r["clip_score"])
    paths = [Path(p) for p in paths]
    todo = [(p, c) for p, c in zip(paths, captions) if (key, _image_id(p)) not in cache]
    if todo:
        _scorer = _scorer or ClipScorer()
        scores = _scorer.score([p for p, _ in todo], [c for _, c in todo])
        new = not CLIP_CSV.exists()
        CLIP_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(CLIP_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["key", "image_id", "clip_score"])
            for (p, _), s in zip(todo, scores):
                w.writerow([key, _image_id(p), f"{s:.4f}"])
                cache[(key, _image_id(p))] = s
    return np.array([cache[(key, _image_id(p))] for p in paths])


def mean_ci(x, n_boot=2000, seed=RNG_SEED):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    boots = x[rng.randint(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def paired_diff(a, b, n_boot=2000, seed=RNG_SEED):
    """mean(a - b) over the same captions, with a 95% bootstrap CI."""
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), n_boot, seed)


# ------------------------------------------------------------------------------ one condition
def real_paths(image_ids=None):
    from src.m3.sampling import REAL_DIR
    from src.split import load_split
    ids = image_ids if image_ids is not None else load_split()["held_out"]
    return [REAL_DIR / f"img{i}.png" for i in ids]


def ensure_real_images():
    """The 1,000 real held-out photos at 512 (center crop), the FID/KID reference."""
    from src.data import load_image, load_manifest
    from src.m3.sampling import REAL_DIR
    from src.split import load_split
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {e["image_id"]: e for e in load_manifest()["images"]}
    made = 0
    for i in load_split()["held_out"]:
        p = REAL_DIR / f"img{i}.png"
        if not p.exists():
            load_image(by_id[i]).save(p)
            made += 1
    return made


def evaluate_folder(folder, captions_by_id, image_ids, key, fid_boot=True, with_fid=True):
    """All metrics for one set of generated images vs the 1,000 real held-out photos.

    folder: directory of img<id>.png; image_ids: which images to score (all must exist)."""
    folder = Path(folder)
    gen_paths = [folder / f"img{i}.png" for i in image_ids]
    missing = [p for p in gen_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing in {folder}, e.g. {missing[0]}")
    real = inception_features(real_paths(), "real_heldout")
    gen = inception_features(gen_paths, key)
    out = {"key": key, "n": len(gen_paths)}
    if with_fid:
        out["FID"] = fid(gen["pool"], real["pool"])
        if fid_boot:
            out["FID_std"] = fid_bootstrap(gen["pool"], real["pool"])
    out["KID_mean"], out["KID_std"], out["KID_subset_size"] = kid(gen["pool"], real["pool"])
    out["IS_mean"], out["IS_std"] = inception_score(gen["logits"])
    clip = clip_scores(gen_paths, [captions_by_id[i] for i in image_ids], key)
    out["CLIP_mean"], out["CLIP_ci95"] = mean_ci(clip)
    return out


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
