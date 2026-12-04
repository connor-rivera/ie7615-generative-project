"""COCO LoRA for SD 1.5: the training code behind Notebook 07_m3_lora_coco.

Built from Notebook 07 (Mihir, Milestone 2) and src/train_lora.py (connor/part2-lora pilot):

  kept from Notebook 07:   PEFT LoRA rank 8 on the U-Net attention projections (to_q, to_k, to_v,
                           to_out.0; 1,594,368 parameters); frozen CLIP, VAE and U-Net; DDPM
                           noise-prediction MSE in float32; AdamW 1e-4; gradient clipping at 1;
                           CUDA float16 autocast + GradScaler with float32 adapter weights;
                           a gradient sanity check and 5 smoke updates with frozen-weight guards;
                           fingerprinted checkpoints (adapter safetensors + optimizer, scaler,
                           RNG state, data cursor, logs) and exact resume; verification that the
                           saved adapter loads into a fresh pipeline unchanged.
  swapped in (Milestone 3 plan, decisions of 2026-12-03):
    data      the 3,785 TRAIN images of our seeded by-image split of the cleaned val2017 set
              (manifests/split.json), not 500 food images from train2017. Same center crop +
              bicubic 512 as Milestone 1. Every caption of an image is used (one drawn at
              random per step); 10% of captions are dropped to "" so classifier-free guidance
              keeps working.
    validation  every 250 updates: denoising loss on the 200 held-out sensitivity images with
              FIXED timesteps {100, 300, 500, 700, 900}, latent draws and noise, so the curve
              moves only when the weights do; plus the same loss on 64 training images ("probe":
              probe falling while val rises = overfitting). Step 0 = stock SD.
    samples   8 held-out hard-case captions rendered at every checkpoint (step 0 = stock).
    length    4,000 updates of 4 images (about 4.2 passes over the training images), cosine
              learning rate with 100 warmup updates.
    speed     VAE latents cached once (posterior mean and std; a fresh latent is drawn every
              step), as in the pilot.

The final adapter is the LAST checkpoint. Validation is monitored, not used to pick a checkpoint,
because every held-out image is also an evaluation image.

Runs on cuda (Colab) or mps (Mac). On mps everything is float32 (no GradScaler).
"""
import csv
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import PROJECT_ROOT, load_image, load_manifest
from src.m3.sampling import (MODEL_ID, MODEL_REVISION, IMAGE_SIZE, LATENT_SHAPE,
                             free_device_memory, select_device, synchronize)
from src.m3.sets import HARD_CASES, load_sets
from src.split import SPLIT_PATH, load_split

LORA_ROOT = PROJECT_ROOT / "results" / "m3" / "lora"
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
WEIGHT_NAME = "pytorch_lora_weights.safetensors"
ADAPTER = "coco_train"
EXPECTED_TRAINABLE = 1_594_368  # rank 8, Notebook 07

DEFAULTS = dict(
    run="coco_r8", rank=8, lr=1e-4, warmup=100, lr_schedule="cosine",
    batch_size=4, grad_accumulation=1, max_steps=4000, smoke_steps=5,
    checkpoint_every=500, val_every=250, caption_dropout=0.1, seed=7615,
    n_probe=64, val_timesteps=[100, 300, 500, 700, 900], gradient_checkpointing=False,
    sample_steps=20, sample_guidance=7.5, sample_sampler="Euler",
)
# 2 per hard-case category, rendered at every checkpoint
SAMPLE_IDS = [ids[k] for ids in HARD_CASES.values() for k in (0, 1)]


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)


class NullScaler:
    """GradScaler stand-in for float32 training (mps / cpu)."""
    def scale(self, x): return x
    def unscale_(self, opt): pass
    def step(self, opt): opt.step()
    def update(self): pass
    def get_scale(self): return 1.0
    def state_dict(self): return {}
    def load_state_dict(self, d): pass


class Trainer:
    def __init__(self, **overrides):
        self.cfg = {**DEFAULTS, **overrides}
        self.device = select_device()
        self.cuda = self.device.type == "cuda"
        self.weight_dtype = torch.float16 if self.cuda else torch.float32
        self.run_dir = LORA_ROOT / self.cfg["run"]
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.sample_dir = self.run_dir / "samples"
        for d in (self.ckpt_dir, self.sample_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.progress = {"step": 0, "microbatches": 0, "elapsed_seconds": 0.0,
                         "skipped_overflows": 0, "sessions": 0}
        self.history, self.val_history = [], []

    # ------------------------------------------------------------------------------ setup
    def setup(self):
        from diffusers import AutoencoderKL, DDPMScheduler, PNDMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from transformers import CLIPTextModel, CLIPTokenizer
        c, dev, wd = self.cfg, self.device, self.weight_dtype
        kw = {"revision": MODEL_REVISION, "use_safetensors": True}
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer",
                                                       revision=MODEL_REVISION)
        self.text_encoder = CLIPTextModel.from_pretrained(
            MODEL_ID, subfolder="text_encoder", dtype=wd, **kw).to(dev)
        self.vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", dtype=wd, **kw).to(dev)
        self.unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", dtype=wd,
                                                         **kw).to(dev)
        self.text_encoder.requires_grad_(False).eval()
        self.vae.requires_grad_(False).eval()
        self.unet.requires_grad_(False)
        self.unet.add_adapter(LoraConfig(r=c["rank"], lora_alpha=c["rank"],
                                         target_modules=LORA_TARGETS, init_lora_weights="gaussian",
                                         lora_dropout=0.0, bias="none"), adapter_name=ADAPTER)
        if self.cuda:
            from diffusers.training_utils import cast_training_params
            cast_training_params(self.unet, dtype=torch.float32)
        if c["gradient_checkpointing"]:
            self.unet.enable_gradient_checkpointing()
        self.trainable = [p for p in self.unet.parameters() if p.requires_grad]
        n = sum(p.numel() for p in self.trainable)
        assert all(".lora_" in k for k, p in self.unet.named_parameters() if p.requires_grad)
        assert all(p.dtype == torch.float32 for p in self.trainable)
        if c["rank"] == 8:
            assert n == EXPECTED_TRAINABLE, n
        self.n_trainable = n
        self.n_unet = sum(p.numel() for p in self.unet.parameters())
        self.scheduler_config = dict(PNDMScheduler.from_pretrained(
            MODEL_ID, subfolder="scheduler", revision=MODEL_REVISION).config)
        self.noise_scheduler = DDPMScheduler.from_config(self.scheduler_config)
        assert self.noise_scheduler.config.prediction_type == "epsilon"
        self.modules = {"clip": self.text_encoder, "vae": self.vae, "unet": self.unet}

        self.optimizer = torch.optim.AdamW(self.trainable, lr=c["lr"], weight_decay=1e-2)
        from diffusers.optimization import get_scheduler
        self.lr_sched = get_scheduler(c["lr_schedule"], self.optimizer,
                                      num_warmup_steps=c["warmup"],
                                      num_training_steps=c["max_steps"])
        self.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12) if self.cuda else NullScaler()
        self.training_rng = torch.Generator().manual_seed(c["seed"])  # CPU: same on every device
        self._data()
        self.fingerprint = _hash({"config": {k: v for k, v in c.items() if k != "run"},
                                  "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
                                  "train_ids": self.train_ids})
        print(f"device {dev} · weights {str(wd).replace('torch.', '')} · trainable LoRA "
              f"{n:,} of {self.n_unet:,} U-Net parameters ({100 * n / self.n_unet:.2f}%)")
        return self

    def _data(self):
        c = self.cfg
        split = load_split()
        self.by_id = {e["image_id"]: e for e in load_manifest()["images"]}
        self.train_ids = split["train"]
        held = set(split["held_out"])
        assert not set(self.train_ids) & held
        sens = load_sets()["sensitivity"]
        self.val_ids = [e["image_id"] for e in sens]
        self.val_caps = [e["prompt"] for e in sens]
        self.probe_ids = sorted(random.Random(2).sample(self.train_ids, c["n_probe"]))
        self.batches_per_epoch = len(self.train_ids) // c["batch_size"]

    def config_record(self):
        c = self.cfg
        return {**c, "device": str(self.device),
                "precision": ("float16 frozen weights + float32 LoRA, autocast, GradScaler"
                              if self.cuda else "float32 throughout"),
                "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                "train_images": len(self.train_ids),
                "train_captions": sum(len(self.by_id[i]["captions"]) for i in self.train_ids),
                "val_images": len(self.val_ids), "probe_images": len(self.probe_ids),
                "trainable_params": self.n_trainable, "unet_params": self.n_unet,
                "lora_targets": LORA_TARGETS, "loss": "MSE(predicted noise, true noise), float32",
                "noise_schedule": "DDPM scaled_linear, 1000 steps (SD 1.5's own)",
                "effective_batch": c["batch_size"] * c["grad_accumulation"],
                "epochs": c["max_steps"] * c["batch_size"] * c["grad_accumulation"] / len(self.train_ids),
                "fingerprint": self.fingerprint}

    # ----------------------------------------------------------------------- latent cache
    @torch.no_grad()
    def build_latent_cache(self, batch=8):
        path = self.run_dir.parent / "latent_cache.pt"
        need = sorted(set(self.train_ids) | set(self.val_ids))
        if path.exists():
            cache = torch.load(path)
            if all(i in cache["mean"] for i in need):
                self.cache = cache
                print(f"latent cache: {len(need)} images (cached)")
                return
        from src.m3.coco_images import ensure_images
        ensure_images(need)
        mean, std, t0 = {}, {}, time.time()
        for k in range(0, len(need), batch):
            chunk = need[k:k + batch]
            x = torch.stack([to_tensor(load_image(self.by_id[i])) for i in chunk])
            dist = self.vae.encode(x.to(self.device, self.weight_dtype)).latent_dist
            for j, i in enumerate(chunk):
                mean[i] = dist.mean[j].half().cpu()
                std[i] = dist.std[j].half().cpu()
            if k % 800 == 0:
                print(f"  encoded {k + len(chunk)}/{len(need)} ({time.time() - t0:.0f}s)", flush=True)
        self.cache = {"mean": mean, "std": std}
        torch.save(self.cache, path)
        print(f"latent cache: {len(need)} images in {time.time() - t0:.0f}s -> {path}")

    def latents(self, ids, gen):
        m = torch.stack([self.cache["mean"][i] for i in ids]).float()
        s = torch.stack([self.cache["std"][i] for i in ids]).float()
        eps = torch.randn(m.shape, generator=gen)
        return (m + s * eps) * self.vae.config.scaling_factor

    # ------------------------------------------------------------------------------- data
    def batch_ids(self, microbatch):
        """Deterministic in the cursor alone: epoch e uses permutation(seed + e)."""
        B = self.cfg["batch_size"]
        epoch, off = divmod(microbatch, self.batches_per_epoch)
        order = torch.randperm(len(self.train_ids),
                               generator=torch.Generator().manual_seed(self.cfg["seed"] + epoch))
        return [self.train_ids[j] for j in order[off * B:(off + 1) * B].tolist()]

    def captions(self, ids, microbatch):
        out = []
        for i in ids:
            r = random.Random(f"{self.cfg['seed']}:{microbatch}:{i}")
            out.append("" if r.random() < self.cfg["caption_dropout"]
                       else r.choice(self.by_id[i]["captions"]))
        return out

    @torch.no_grad()
    def encode_text(self, caps):
        ids = self.tokenizer(caps, padding="max_length", truncation=True,
                             max_length=self.tokenizer.model_max_length,
                             return_tensors="pt").input_ids.to(self.device)
        return self.text_encoder(ids)[0]

    def data_check(self):
        ids = self.batch_ids(0)
        x = torch.stack([to_tensor(load_image(self.by_id[i])) for i in ids])
        caps = self.captions(ids, 0)
        tok = self.tokenizer(caps, padding="max_length", truncation=True, max_length=77,
                             return_tensors="pt").input_ids
        assert x.shape == (len(ids), 3, IMAGE_SIZE, IMAGE_SIZE) and -1 <= x.min() <= x.max() <= 1
        assert tok.shape == (len(ids), 77) and all(i in set(self.train_ids) for i in ids)
        lat = self.latents(ids, torch.Generator().manual_seed(0))
        assert lat.shape == (len(ids), *LATENT_SHAPE[1:])
        print(f"data check · pixels {tuple(x.shape)} in [{x.min():.2f}, {x.max():.2f}] · tokens "
              f"{tuple(tok.shape)} · latents {tuple(lat.shape)} · captions e.g. {caps[0]!r}")
        return ids, caps

    # ------------------------------------------------------------------------------- loss
    def diffusion_loss(self, ids, caps):
        x0 = self.latents(ids, self.training_rng).to(self.device, self.weight_dtype)
        eps = torch.randn(x0.shape, generator=self.training_rng).to(self.device, self.weight_dtype)
        ts = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (len(ids),),
                           generator=self.training_rng).to(self.device)
        text = self.encode_text(caps)
        noisy = self.noise_scheduler.add_noise(x0, eps, ts)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
            pred = self.unet(noisy, ts, encoder_hidden_states=text).sample
        loss = F.mse_loss(pred.float(), eps.float())
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite diffusion loss")
        return loss

    def build_fixed_evals(self):
        """Fixed latents / timesteps / noise for the val and probe denoising losses."""
        self.fixed = {}
        for name, ids, caps in (("val", self.val_ids, self.val_caps),
                                ("probe", self.probe_ids,
                                 [self.by_id[i]["captions"][0] for i in self.probe_ids])):
            g = torch.Generator().manual_seed(1234)
            lat = self.latents(ids, g)
            noise = torch.randn(len(self.cfg["val_timesteps"]), *lat.shape, generator=g)
            self.fixed[name] = (lat, noise, self.encode_text(caps).cpu())

    @torch.no_grad()
    def fixed_loss(self, name, batch=8):
        lat, noise, text = self.fixed[name]
        total, n = 0.0, 0
        for ti, t in enumerate(self.cfg["val_timesteps"]):
            for k in range(0, len(lat), batch):
                x0 = lat[k:k + batch].to(self.device, self.weight_dtype)
                eps = noise[ti, k:k + batch].to(self.device, self.weight_dtype)
                ts = torch.full((len(x0),), t, device=self.device, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
                    pred = self.unet(self.noise_scheduler.add_noise(x0, eps, ts), ts,
                                     encoder_hidden_states=text[k:k + batch].to(self.device)).sample
                total += F.mse_loss(pred.float(), eps.float(), reduction="sum").item()
                n += eps.numel()
        return total / n

    def validate(self, step):
        was = self.unet.training
        self.unet.eval()
        free_device_memory(self.device)
        v, p = self.fixed_loss("val"), self.fixed_loss("probe")
        self.unet.train(was)
        free_device_memory(self.device)
        self.val_history = [r for r in self.val_history if r["step"] != step]
        self.val_history.append({"step": step, "val_loss": v, "probe_loss": p})
        print(f"  step {step}: val {v:.6f}  probe {p:.6f}", flush=True)
        return v, p

    # -------------------------------------------------------------------- checks + fitting
    def frozen_guards(self):
        return [p._version for m in self.modules.values() for p in m.parameters()
                if not p.requires_grad]

    def gradient_check(self, ids, caps):
        """Forward + backward without an update: finite, nonzero LoRA grads; no frozen grads."""
        rng_state = self.training_rng.get_state()
        loss = self.diffusion_loss(ids, caps)
        self.scaler.scale(loss).backward()
        grads = [p.grad for p in self.trainable]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), "bad LoRA gradient"
        assert any(g.abs().sum() > 0 for g in grads), "all LoRA gradients are zero"
        assert all(p.grad is None for m in self.modules.values() for p in m.parameters()
                   if not p.requires_grad), "a frozen parameter received a gradient"
        self.optimizer.zero_grad(set_to_none=True)
        self.training_rng.set_state(rng_state)
        print(f"gradient check passed · loss {loss.item():.5f}")

    def fit(self, target_step, checkpoint=True):
        c = self.cfg
        self.unet.train()
        while self.progress["step"] < target_step:
            if self.cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(c["grad_accumulation"]):
                mb = self.progress["microbatches"]
                ids = self.batch_ids(mb)
                loss = self.diffusion_loss(ids, self.captions(ids, mb))
                self.scaler.scale(loss / c["grad_accumulation"]).backward()
                loss_sum += loss.item()
                self.progress["microbatches"] += 1
            self.scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
            before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            synchronize(self.device)
            self.progress["elapsed_seconds"] += time.perf_counter() - t0
            if self.scaler.get_scale() < before:  # fp16 overflow: update skipped
                self.progress["skipped_overflows"] += 1
                continue
            if not math.isfinite(gn.item()):
                raise FloatingPointError("non-finite gradient norm")
            self.lr_sched.step()
            self.progress["step"] += 1
            step = self.progress["step"]
            loss_mean = loss_sum / c["grad_accumulation"]
            ema = loss_mean if not self.history else 0.98 * self.history[-1]["loss_ema"] + 0.02 * loss_mean
            self.history.append({
                "optimizer_step": step, "phase": "smoke" if step <= c["smoke_steps"] else "train",
                "loss": loss_mean, "loss_ema": ema,
                "learning_rate": self.optimizer.param_groups[0]["lr"], "grad_norm": gn.item(),
                "elapsed_seconds": self.progress["elapsed_seconds"],
                "peak_allocated_gib": (torch.cuda.max_memory_allocated(self.device) if self.cuda
                                       else torch.mps.driver_allocated_memory()
                                       if self.device.type == "mps" else 0) / 2 ** 30,
                "skipped_overflows": self.progress["skipped_overflows"],
                "runtime_session": self.progress["sessions"]})
            if step % 25 == 0:
                rate = self.progress["elapsed_seconds"] / step
                print(f"step {step}/{c['max_steps']} · loss_ema {ema:.5f} · {rate:.2f}s/update",
                      flush=True)
                self.write_logs()
            if step % c["val_every"] == 0 or step == c["max_steps"]:
                self.validate(step)
            if checkpoint and (step % c["checkpoint_every"] == 0 or step == c["max_steps"]
                               or step == c["smoke_steps"]):
                self.save_checkpoint()
                if step % c["checkpoint_every"] == 0 or step == c["max_steps"]:
                    self.render_samples(step)
        self.write_logs()

    def smoke_test(self, ids, caps):
        c = self.cfg
        if self.progress["step"] >= c["smoke_steps"]:
            print(f"smoke updates already done (restored at step {self.progress['step']})")
            return
        guards = self.frozen_guards()
        probes = [next(p for p in m.parameters() if not p.requires_grad) for m in self.modules.values()]
        frozen_vals = [p.detach().flatten()[:16].cpu().clone() for p in probes]
        before = [p.detach().cpu().clone() for p in self.trainable]
        self.gradient_check(ids, caps)
        self.fit(c["smoke_steps"])
        assert self.frozen_guards() == guards, "a frozen parameter was modified in place"
        assert all(torch.equal(v, p.detach().flatten()[:16].cpu()) for v, p in zip(frozen_vals, probes))
        changed = sum(not torch.equal(b, p.detach().cpu()) for b, p in zip(before, self.trainable))
        assert changed > 0, "the adapter did not change"
        print(f"smoke test passed · {changed}/{len(before)} adapter tensors changed · frozen "
              f"weights untouched · losses {[round(h['loss'], 4) for h in self.history]}")

    # ------------------------------------------------------------------------ checkpoints
    def write_logs(self):
        for name, rows in (("train_log.csv", self.history), ("val_log.csv", self.val_history)):
            if not rows:
                continue
            tmp = self.run_dir / (name + ".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            tmp.replace(self.run_dir / name)
        (self.run_dir / "progress.json").write_text(json.dumps(self.progress, indent=1))

    def save_checkpoint(self):
        from diffusers import StableDiffusionPipeline
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft.utils import get_peft_model_state_dict
        dest = self.ckpt_dir / f"step-{self.progress['step']:06d}"
        if dest.is_dir():
            return dest
        tmp = self.ckpt_dir / f"pending-{self.progress['step']:06d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        w = convert_state_dict_to_diffusers(get_peft_model_state_dict(self.unet, adapter_name=ADAPTER))
        StableDiffusionPipeline.save_lora_weights(
            str(tmp), unet_lora_layers={k: v.detach().cpu().contiguous() for k, v in w.items()},
            weight_name=WEIGHT_NAME, safe_serialization=True)
        torch.save({"fingerprint": self.fingerprint, "optimizer": self.optimizer.state_dict(),
                    "lr_sched": self.lr_sched.state_dict(), "scaler": self.scaler.state_dict(),
                    "training_rng": self.training_rng.get_state(),
                    "progress": dict(self.progress), "history": list(self.history),
                    "val_history": list(self.val_history)}, tmp / "training_state.pt")
        tmp.rename(dest)
        self.write_logs()
        print(f"  checkpoint -> {dest.name}", flush=True)
        return dest

    def latest_checkpoint(self):
        done = sorted(self.ckpt_dir.glob("step-*/training_state.pt"))
        return done[-1].parent if done else None

    def restore(self):
        from diffusers.utils.state_dict_utils import convert_unet_state_dict_to_peft
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        path = self.latest_checkpoint()
        if path is None:
            return False
        st = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
        if st["fingerprint"] != self.fingerprint:
            raise RuntimeError(f"{path} was made with other settings or data; use a new run name")
        portable = load_file(path / WEIGHT_NAME)
        peft_w = convert_unet_state_dict_to_peft({k.removeprefix("unet."): v for k, v in portable.items()})
        if set(peft_w) != set(get_peft_model_state_dict(self.unet, adapter_name=ADAPTER)):
            raise RuntimeError("checkpoint adapter keys do not match the U-Net")
        set_peft_model_state_dict(self.unet, peft_w, adapter_name=ADAPTER)
        self.optimizer.load_state_dict(st["optimizer"])
        self.lr_sched.load_state_dict(st["lr_sched"])
        self.scaler.load_state_dict(st["scaler"])
        self.training_rng.set_state(st["training_rng"])
        self.progress, self.history = st["progress"], st["history"]
        self.val_history = st["val_history"]
        print(f"resumed from {path.name} (step {self.progress['step']})")
        return True

    def start(self):
        """Restore the latest checkpoint if there is one; otherwise step-0 validation + samples."""
        resumed = self.restore()
        self.progress["sessions"] += 1
        (self.run_dir / "config.json").write_text(json.dumps(self.config_record(), indent=1))
        if not resumed:
            self.validate(0)
            self.render_samples(0)
            self.write_logs()
        return resumed

    # ---------------------------------------------------------------------------- samples
    def sample_settings(self):
        p = PROJECT_ROOT / "results" / "m3" / "final_config.json"
        if p.exists():
            d = json.loads(p.read_text())
            return d["sampler"], int(d["steps"]), float(d["guidance"]), d.get("uncond", "empty")
        c = self.cfg
        return c["sample_sampler"], c["sample_steps"], c["sample_guidance"], "empty"

    @torch.no_grad()
    def render_samples(self, step):
        from diffusers import StableDiffusionPipeline
        from src.m3.sampling import NEGATIVE_PROMPT, SAMPLERS
        from src.prompts import load_prompts
        sampler, steps, guidance, uncond = self.sample_settings()
        prompts = load_prompts()
        was = self.unet.training
        self.unet.eval()
        free_device_memory(self.device)
        pipe = StableDiffusionPipeline(
            vae=self.vae, text_encoder=self.text_encoder, tokenizer=self.tokenizer, unet=self.unet,
            scheduler=SAMPLERS[sampler].from_config(self.scheduler_config),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        neg = NEGATIVE_PROMPT if uncond == "negative" else ""
        for i in SAMPLE_IDS:
            noise = torch.randn(LATENT_SHAPE, generator=torch.Generator().manual_seed(i))
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
                img = pipe(prompts[i], negative_prompt=neg, num_inference_steps=steps,
                           guidance_scale=guidance,
                           latents=noise.half().to(self.device, self.weight_dtype)).images[0]
            img.save(self.sample_dir / f"step{step:05d}_img{i}.png")
        (self.sample_dir / "settings.json").write_text(json.dumps(
            {"sampler": sampler, "steps": steps, "guidance": guidance, "uncond": uncond,
             "image_ids": SAMPLE_IDS, "seed_rule": "seed = image_id"}, indent=1))
        del pipe
        self.unet.train(was)
        free_device_memory(self.device)

    # ----------------------------------------------------------------------------- finish
    def export_final(self):
        """Copy the last checkpoint's adapter to <run>/final/ (what evaluation loads)."""
        last = self.latest_checkpoint()
        assert last and int(last.name.split("-")[1]) == self.cfg["max_steps"], "training not finished"
        final = self.run_dir / "final"
        final.mkdir(exist_ok=True)
        shutil.copy2(last / WEIGHT_NAME, final / WEIGHT_NAME)
        (final / "source.json").write_text(json.dumps({"checkpoint": last.name,
                                                       "fingerprint": self.fingerprint}, indent=1))
        return final

    def release(self):
        for k in ("unet", "vae", "text_encoder", "optimizer", "trainable", "modules", "fixed"):
            self.__dict__.pop(k, None)
        free_device_memory(self.device)


def verify_final(final_dir):
    """Notebook 07's check: the saved adapter loads into a fresh fp16 pipeline unchanged."""
    from diffusers.utils.state_dict_utils import convert_unet_state_dict_to_peft
    from peft import get_model_status
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file
    from src.m3.sampling import Generator
    g = Generator(lora_dir=final_dir)
    expected = convert_unet_state_dict_to_peft(
        {k.removeprefix("unet."): v for k, v in load_file(Path(final_dir) / WEIGHT_NAME).items()})
    loaded = get_peft_model_state_dict(g.pipe.unet, adapter_name="coco")
    assert set(expected) == set(loaded), "adapter keys differ"
    assert all(torch.equal(loaded[k].detach().cpu(), expected[k].to(loaded[k].dtype)) for k in expected)
    g.set_lora(1.0)
    st = get_model_status(g.pipe.unet)
    assert st.enabled is True and st.active_adapters == ["coco"]
    n = sum(v.numel() for v in expected.values())
    print(f"verified {len(expected)} adapter tensors ({n:,} parameters) in {st.num_adapter_layers} "
          f"LoRA layers")
    return g
