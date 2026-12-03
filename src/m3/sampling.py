"""Shared image generation for Milestone 3 (notebooks 06b, 08 and the evaluation runs).

One function generates every Milestone 3 image, so the sweep, the embedding tests, the guidance
curves and the 1,000-image evaluation differ only in their settings. It keeps Notebook 06's
conventions (Mihir, Milestone 2):

  - SD 1.5 at the pinned revision, float16, safety checker kept and its flag logged;
  - a fresh scheduler per image built from the checkpoint's own config (same beta schedule,
    prediction type, steps offset and timestep spacing); DDIM with eta 0;
  - explicit CLIP conditioning (prompt_embeds / negative_prompt_embeds, Notebook 05);
  - the initial latent drawn on the CPU in float32 from the image's seed, cast to float16, and
    its SHA-256 logged, so every condition for one image starts from the same noise;
  - one row per image in runs.csv with Notebook 06's columns, plus Milestone 3's columns.

What a "condition" is (Condition below): sampler, steps, guidance, the embedding choice
(A: CLIP layer, B: what goes on the unconditioned side of guidance) and the LoRA scale.
Images live in results/m3/images/<condition key>/img<image_id>.png. A (condition, image) pair is
generated once and reused by every study that asks for it; an interrupted run resumes.

Device: cuda (Colab) or mps (Mac) or cpu, chosen automatically.
"""
import csv
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import diffusers
import torch
import transformers
from diffusers import (DDIMScheduler, EulerDiscreteScheduler, PNDMScheduler,
                       StableDiffusionPipeline)

from src.data import PROJECT_ROOT

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"  # pinned in Notebooks 05-07
NEGATIVE_PROMPT = "blurry, distorted, low quality, duplicate, text, watermark"  # Milestones 1-2
IMAGE_SIZE = 512
LATENT_SHAPE = (1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8)

M3_DIR = PROJECT_ROOT / "results" / "m3"
IMAGES_DIR = M3_DIR / "images"
RUNS_CSV = M3_DIR / "runs.csv"
REAL_DIR = PROJECT_ROOT / "results" / "eval" / "real"  # 1,000 held-out photos, 512 center crop

SAMPLERS = {"PNDM": PNDMScheduler, "DDIM": DDIMScheduler, "Euler": EulerDiscreteScheduler}

# Notebook 06's runs.csv columns, in order, then Milestone 3's additions.
NB06_COLUMNS = (
    "run_id", "phase", "image_id", "prompt", "seed", "conditioning", "width", "height",
    "scheduler", "scheduler_class", "requested_steps", "actual_steps", "actual_timesteps",
    "guidance_scale", "cfg_enabled", "negative_prompt_policy_text", "negative_prompt_applied",
    "eta", "num_images_per_prompt", "guidance_rescale", "clip_skip", "output_type",
    "initial_noise_sha256", "initial_noise_sigma", "pipeline_seconds", "safety_checker_flag",
    "image_path", "model_id", "model_revision", "dtype", "use_safetensors", "gpu", "cuda",
    "python", "torch_version", "diffusers_version", "transformers_version", "packages",
    "scheduler_config",
)
M3_COLUMNS = ("timestamp_utc", "study", "condition", "embedding_layer", "unconditional",
              "lora", "lora_scale", "device")
CSV_COLUMNS = NB06_COLUMNS + M3_COLUMNS


@dataclass(frozen=True)
class Condition:
    sampler: str = "Euler"
    steps: int = 10
    guidance: float = 7.5
    layer: str = "final"      # A: "final" CLIP layer, or "penultimate" (clip_skip=1)
    uncond: str = "empty"     # B: "empty" prompt "" or "negative" (NEGATIVE_PROMPT)
    lora_scale: float = 0.0   # 0 = stock SD 1.5

    def __post_init__(self):
        assert self.sampler in SAMPLERS, self.sampler
        assert self.layer in {"final", "penultimate"} and self.uncond in {"empty", "negative"}

    @property
    def key(self):
        return (f"{self.sampler.lower()}_s{self.steps}_g{self.guidance:g}_{self.layer}_"
                f"{self.uncond}_lora{self.lora_scale:g}")

    @property
    def clip_skip(self):
        return 1 if self.layer == "penultimate" else None

    def replace(self, **kw):
        return Condition(**{**asdict(self), **kw})

    @classmethod
    def from_dict(cls, d):
        return cls(sampler=d["sampler"], steps=int(d["steps"]), guidance=float(d["guidance"]),
                   layer=d.get("layer", "final"), uncond=d.get("uncond", "empty"),
                   lora_scale=float(d.get("lora_scale", 0.0)))


def image_path(cond, image_id):
    return IMAGES_DIR / cond.key / f"img{image_id}.png"


# ----------------------------------------------------------------------------------- device
def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def free_device_memory(device):
    """On mps the allocator keeps differently-shaped buffers and can grow past physical memory
    (seen 2026-11-20); return them after each batch of work."""
    import gc
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------- pipeline
def final_layer_norm(text_encoder):
    """CLIP's final LayerNorm. transformers 5 moved it from text_model.final_layer_norm to the
    top level, which breaks diffusers 0.42's own clip_skip path (pipe(..., clip_skip=1) raises
    AttributeError), so Milestone 3 applies the layer choice here instead."""
    tm = getattr(text_encoder, "text_model", text_encoder)
    return tm.final_layer_norm


class Generator:
    """SD 1.5 pipeline + our explicit CLIP conditioning + optional COCO LoRA."""

    def __init__(self, lora_dir=None, device=None, attention_slicing=False):
        self.device = device or select_device()
        self.dtype = torch.float16 if self.device.type in {"cuda", "mps"} else torch.float32
        self.pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, torch_dtype=self.dtype,
            use_safetensors=True).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        if attention_slicing:  # off by default: the pilot generated 1,000s of images on mps without it
            self.pipe.enable_attention_slicing()
        self.base_scheduler_config = dict(self.pipe.scheduler.config)
        assert isinstance(self.pipe.scheduler, PNDMScheduler), "checkpoint scheduler must be PNDM"
        self.lora_dir = str(lora_dir) if lora_dir else None
        if self.lora_dir:
            self.pipe.load_lora_weights(self.lora_dir, adapter_name="coco")
            self.pipe.disable_lora()
        self._cache = {}
        self._versions = {"python": platform.python_version(), "torch": torch.__version__,
                          "diffusers": diffusers.__version__,
                          "transformers": transformers.__version__}
        self._gpu = (torch.cuda.get_device_name(self.device) if self.device.type == "cuda"
                     else platform.processor() or platform.machine())

    # ---- schedulers (Notebook 06's fresh_scheduler)
    def fresh_scheduler(self, name):
        cfg = self.base_scheduler_config
        return SAMPLERS[name].from_config(cfg, timestep_spacing=cfg["timestep_spacing"])

    # ---- conditioning (Notebook 05's explicit CLIP path; layer choice = diffusers' clip_skip)
    @torch.inference_mode()
    def encode(self, text, layer="final"):
        key = (text, layer)
        if key not in self._cache:
            tok = self.pipe.tokenizer([text], padding="max_length", truncation=True,
                                      max_length=self.pipe.tokenizer.model_max_length,
                                      return_tensors="pt")
            enc = self.pipe.text_encoder
            if layer == "final":
                h = enc(tok.input_ids.to(self.device))[0]
            else:  # penultimate layer + the final LayerNorm, as diffusers' clip_skip=1 does
                out = enc(tok.input_ids.to(self.device), output_hidden_states=True)
                h = final_layer_norm(enc)(out.hidden_states[-2])
            h = h.to(self.dtype)
            assert h.shape == (1, 77, 768) and torch.isfinite(h).all()
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[key] = h
        return self._cache[key]

    def conditioning(self, prompt, cond):
        """(caption embeds, unconditioned embeds). Like diffusers, the layer choice applies to
        the caption; the unconditioned side always uses the final layer."""
        c = self.encode(prompt, cond.layer)
        u = self.encode("" if cond.uncond == "empty" else NEGATIVE_PROMPT, "final")
        return c, u

    def set_lora(self, scale):
        if scale and not self.lora_dir:
            raise ValueError("this Generator was built without a LoRA")
        if self.lora_dir:
            if scale:
                self.pipe.enable_lora()
                self.pipe.set_adapters(["coco"], adapter_weights=[float(scale)])
            else:
                self.pipe.disable_lora()

    @staticmethod
    def initial_noise(seed):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(LATENT_SHAPE, generator=g, dtype=torch.float32).half().contiguous()
        return noise, hashlib.sha256(noise.numpy().tobytes()).hexdigest()

    @torch.inference_mode()
    def __call__(self, prompt, seed, cond):
        """Returns (PIL image, info dict)."""
        self.pipe.scheduler = self.fresh_scheduler(cond.sampler)
        self.set_lora(cond.lora_scale)
        c, u = self.conditioning(prompt, cond)
        noise, noise_hash = self.initial_noise(seed)
        synchronize(self.device)
        t0 = time.perf_counter()
        out = self.pipe(prompt_embeds=c, negative_prompt_embeds=u,
                        latents=noise.to(self.device, self.dtype),
                        num_inference_steps=cond.steps, guidance_scale=cond.guidance,
                        height=IMAGE_SIZE, width=IMAGE_SIZE, eta=0.0, guidance_rescale=0.0)
        synchronize(self.device)
        secs = time.perf_counter() - t0
        ts = [int(t) for t in self.pipe.scheduler.timesteps]
        flag = out.nsfw_content_detected[0] if out.nsfw_content_detected else None
        return out.images[0], {"seconds": secs, "noise_sha256": noise_hash, "timesteps": ts,
                               "init_sigma": float(self.pipe.scheduler.init_noise_sigma),
                               "nsfw": flag}

    # ---- logging (Notebook 06's runs.csv row)
    def row(self, study, phase, image_id, prompt, seed, cond, info, path):
        sched = self.pipe.scheduler
        cfg_on = cond.guidance > 1.0
        return {
            "run_id": f"{cond.key}-img{image_id}", "phase": phase, "image_id": image_id,
            "prompt": prompt, "seed": seed, "conditioning": "explicit CLIP prompt_embeds",
            "width": IMAGE_SIZE, "height": IMAGE_SIZE, "scheduler": cond.sampler,
            "scheduler_class": type(sched).__name__, "requested_steps": cond.steps,
            "actual_steps": len(info["timesteps"]), "actual_timesteps": json.dumps(info["timesteps"]),
            "guidance_scale": cond.guidance, "cfg_enabled": cfg_on,
            "negative_prompt_policy_text": NEGATIVE_PROMPT if cond.uncond == "negative" else "",
            "negative_prompt_applied": cfg_on and cond.uncond == "negative",
            "eta": 0.0, "num_images_per_prompt": 1, "guidance_rescale": 0.0,
            "clip_skip": cond.clip_skip if cond.clip_skip is not None else "",
            "output_type": "pil", "initial_noise_sha256": info["noise_sha256"],
            "initial_noise_sigma": info["init_sigma"],
            "pipeline_seconds": f"{info['seconds']:.3f}", "safety_checker_flag": info["nsfw"],
            "image_path": str(path.relative_to(M3_DIR)), "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION, "dtype": str(self.dtype).replace("torch.", ""),
            "use_safetensors": True, "gpu": self._gpu,
            "cuda": torch.version.cuda or "", "python": self._versions["python"],
            "torch_version": self._versions["torch"],
            "diffusers_version": self._versions["diffusers"],
            "transformers_version": self._versions["transformers"],
            "packages": json.dumps(self._versions, sort_keys=True),
            "scheduler_config": json.dumps(dict(sched.config), sort_keys=True, default=str),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "study": study, "condition": cond.key, "embedding_layer": cond.layer,
            "unconditional": cond.uncond, "lora": self.lora_dir or "",
            "lora_scale": cond.lora_scale, "device": self.device.type,
        }


# ----------------------------------------------------------------------------------- runner
def missing(jobs):
    """jobs: [(cond, entry)] with entry = {"image_id", "seed", "prompt"}."""
    return [(c, e) for c, e in jobs if not image_path(c, e["image_id"]).exists()]


def run_jobs(jobs, study, gen=None, lora_dir=None, phase="experiment", log_every=25):
    """Generate every (condition, caption) pair that has no image yet. Returns the Generator."""
    todo = missing(jobs)
    print(f"[{study}] {len(jobs) - len(todo)} of {len(jobs)} images exist; {len(todo)} to make",
          flush=True)
    if not todo:
        return gen
    if any(c.lora_scale for c, _ in todo) and not (lora_dir or (gen and gen.lora_dir)):
        raise ValueError("LoRA conditions need lora_dir")
    gen = gen or Generator(lora_dir=lora_dir)
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not RUNS_CSV.exists()
    # group by condition so the scheduler / adapter state changes rarely
    todo.sort(key=lambda ce: (ce[0].key, ce[1]["image_id"]))
    t_all = time.time()
    with open(RUNS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        for n, (cond, e) in enumerate(todo, 1):
            path = image_path(cond, e["image_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            img, info = gen(e["prompt"], e["seed"], cond)
            tmp = path.with_suffix(".tmp.png")
            img.save(tmp)
            tmp.replace(path)
            w.writerow(gen.row(study, phase, e["image_id"], e["prompt"], e["seed"], cond, info,
                               path))
            f.flush()
            if n % log_every == 0 or n == len(todo):
                rate = (time.time() - t_all) / n
                print(f"  [{study}] {n}/{len(todo)}  {rate:.1f}s/img  "
                      f"~{rate * (len(todo) - n) / 60:.0f} min left", flush=True)
            if n % 200 == 0:
                free_device_memory(gen.device)
    return gen


def read_runs(path=RUNS_CSV):
    """runs.csv as a list of dicts, keeping the LAST row per (condition, image)."""
    if not Path(path).exists():
        return []
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[(r["condition"], r["image_id"])] = r
    return list(rows.values())
