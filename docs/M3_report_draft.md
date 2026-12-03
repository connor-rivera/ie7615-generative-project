# From Words to Worlds: Milestone 3 draft report

**IE 7615 Group 2 · Text-to-image generation with Stable Diffusion 1.5 conditioned on CLIP
embeddings of COCO captions**

Status: DRAFT. Methods are complete. Every number marked `{{…}}` is filled from
`results/m3/metrics/` once the runs finish; every figure is produced by Notebook 08 (M3) into
`results/m3/figures/`.

---

## 1. Goal

Take a text prompt and produce an image as close to it as possible, through one function,
`generate(prompt)` (`src/m3/generate.py`), and measure how close: image fidelity (FID, Inception
Score, KID), prompt–image alignment (CLIP score and inspection), and sensitivity to guidance
scale and embedding choice, for pretrained Stable Diffusion 1.5 with and without a LoRA adapter
we trained on COCO.

## 2. Methods

### 2.1 Data and cleaning (Milestone 1)
- COCO 2017 **val** split: 5,000 photos, 25,014 captions. Downloaded from the official server and
  verified (1:1 image–annotation mapping, no corrupt files).
- Cleaning rules (`src/clean.py`): drop grayscale images (single-channel files, and colour files
  whose 99th-percentile per-pixel chroma is < 15: 165 images); drop images with aspect ratio
  > 2.0 (53); remove duplicate captions per image (case- and punctuation-insensitive; 13).
  Result: **4,785 images, 23,925 captions** (`manifests/manifest.json`; the SHA-256 of every
  original JPEG is in `manifests/val2017_sha256.json`).
- Transform at load time, never written to disk: center-crop to a square, bicubic resize to
  512 × 512. The same transform is used for training images and for the real photos FID compares
  against.
- Known limitation: the grayscale threshold is fuzzy for toned or sepia prints (about 20–30
  images either way).

### 2.2 Split
- A seeded **by-image** split of the cleaned set (`src/split.py`, seed 7615): **3,785 train /
  1,000 held out**. Every caption of an image is on the same side, so no training caption
  describes a held-out photo.
- Training uses only the train side. Everything that is evaluated uses only the held-out side:
  one caption per image (`manifests/prompts.json`), seed = image_id.
- Fixed caption sets inside the held-out 1,000 (`manifests/m3_caption_sets.json`, disjoint):
  50 for the sampling sweep, 200 for the sensitivity studies, and 12 hard cases (3 each: counts,
  colours, several objects, attribute binding) for the visual grids.
- No non-COCO prompts or images are used anywhere.

### 2.3 Model
- Stable Diffusion 1.5 (`stable-diffusion-v1-5`, revision `451f4fe`), float16 for generation.
  Its three parts: the CLIP ViT-L/14 text encoder (caption → 77 tokens × 768), the U-Net
  (~860M parameters, denoises in a 64 × 64 × 4 latent and reads the text through
  cross-attention), and the VAE (512 × 512 image ↔ latent).
- SD's own safety checker is kept; its flags are logged ({{n flagged}} of {{N}} images).

### 2.4 CLIP conditioning
- Captions are encoded explicitly with SD's own CLIP tokenizer and text encoder and passed to the
  U-Net as `prompt_embeds`; the unconditioned side of classifier-free guidance is passed as
  `negative_prompt_embeds`. Milestone 2 showed this gives the same latents and pixels as plain
  text prompts; Milestone 3 re-checks it for all three samplers and both unconditioned options
  (maximum pixel difference 0).
- Classifier-free guidance: ε̂ = ε(uncond) + w · (ε(caption) − ε(uncond)), with w the guidance
  scale; w = 1 turns guidance off.
- **Embedding choice** (what goes into the U-Net's text input) is tested two ways: **A** the
  final CLIP layer vs the penultimate layer (`clip_skip = 1`), and **B** the empty prompt `""`
  vs the negative prompt *"blurry, distorted, low quality, duplicate, text, watermark"* on the
  unconditioned side. Under transformers 5, diffusers 0.42's own `clip_skip` path fails (the
  CLIP LayerNorm moved), so the penultimate-layer embeddings are computed explicitly.
- BERT is not used: SD 1.5's U-Net was trained on CLIP ViT-L/14 embeddings and cannot read
  another encoder's space without retraining.

### 2.5 Choosing the sampling settings (Notebook 06, M3)
- Full grid on the 50 sweep captions: guidance {1, 4, 7.5, 10, 15} × sampler {PNDM, DDIM,
  Euler} × steps {10, 20, 30}: 45 conditions, 2,250 images, each CLIP-scored.
- Rule fixed before the run: among conditions within 1% of the best mean CLIP score, take the
  lowest guidance, then the fewest steps.
- Result: {{sampler}}, {{steps}} steps, guidance {{w}} (CLIP {{…}}, {{…}} s/image), vs the best
  condition {{…}} (CLIP {{…}}).
- Embedding tests A, B and A+B on the 200 sensitivity captions at those settings; a variant
  replaces the default only if its paired CLIP gain has a 95% CI above 0 and its KID is no worse
  than the default's by more than 1 std. Result: {{chosen}}.

### 2.6 LoRA fine-tuning (Notebook 07, M3)
- Low-rank adapters (rank 8, α = 8) on the U-Net's attention projections (`to_q`, `to_k`,
  `to_v`, `to_out.0`, self- and cross-attention): **1,594,368 trainable parameters, 0.19% of
  the U-Net**. CLIP, VAE and U-Net weights are frozen.
- Objective: the standard noise-prediction loss. Encode an image to a latent, add noise at a
  random timestep t ~ U{0, …, 999} (SD's scaled-linear DDPM schedule), and minimize
  MSE(ε̂, ε) in float32.
- Data: the 3,785 train images; at each step one of the image's 3–7 captions is drawn, and 10%
  of captions are replaced by `""` so guidance keeps working.
- 4,000 updates × 4 images (≈ 4.2 passes), AdamW (lr 1e-4, weight decay 0.01), cosine schedule
  with 100 warmup updates, gradient-norm clip 1.0. VAE latents cached (posterior mean and std;
  a fresh latent is drawn each step). Float32 on Apple M4 Max (`mps`); the notebook switches to
  fp16 autocast + GradScaler on a CUDA GPU.
- Monitoring: denoising loss with fixed latents, timesteps {100, 300, 500, 700, 900} and noise on
  the 200 held-out sensitivity images (val) and 64 training images (probe), every 250 updates;
  8 hard-case captions rendered at every checkpoint.
- The final adapter is the last checkpoint. Validation is not used to choose a checkpoint because
  the held-out images are also the evaluation images.
- Checks: a gradient check, 5 smoke updates with frozen-weight guards, fingerprinted checkpoints
  with exact resume, and reload verification (every tensor of the saved adapter equals what a
  fresh pipeline loads).
- Framing: a rank-8 adapter can shift style and subject matter toward the training domain; it
  cannot make SD broadly better. We report it as **adapting a pretrained model to a target
  domain, and measuring the effect**.

### 2.7 Evaluation protocol
- Final configuration for all evaluation images; one image per held-out caption, seed =
  image_id, identical across models.
- **Main comparison**, 1,000 held-out captions: stock SD, LoRA ×0.5, LoRA ×1.0.
- **Guidance sensitivity**, 200 sensitivity captions × w ∈ {1, 4, 7.5, 10, 15}, stock and LoRA.
- Metrics (`src/m3/metrics.py`, torch-fidelity's Inception-v3):
  - **FID** against the 1,000 real held-out photos, ± bootstrap std over generated images;
  - **KID** (polynomial-kernel MMD², 100 subsets of min(500, n)), unbiased at small n;
  - **IS** (10 splits);
  - **CLIP score** (ViT-L/14, 100 · max(cos, 0)) with 95% bootstrap CIs and paired differences.
- Reference floor: real-vs-real FID/KID at the same n.
- Caveats: FID at n = 1,000 reads high and is not comparable with published FID-30k numbers; CLIP
  score shares its text encoder with SD (home-field judge).

## 3. Results

### 3.1 Sampling settings (pilot + sweep)
- **Figure:** `sweep_clip_vs_guidance.png`, `sweep_clip_vs_seconds.png`, the three comparison
  grids.
- {{one paragraph: where CLIP saturates with guidance; sampler differences; steps beyond 20}}

### 3.2 Main comparison (Table 1)
| Model | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP ↑ |
|---|---|---|---|---|
| Stock SD 1.5 | {{…}} | {{…}} | {{…}} | {{…}} |
| + LoRA ×0.5 | {{…}} | {{…}} | {{…}} | {{…}} |
| + LoRA ×1.0 (final) | {{…}} | {{…}} | {{…}} | {{…}} |
| real vs real (500/500) | {{…}} | {{…}} | — | — |

- Pilot study (2026-11-20, Euler / 10 / w 10, `""`; separate LoRA): stock FID 69.95 /
  KID 0.0064 ± 0.0006 / IS 21.2 / CLIP 26.58; LoRA 67.66 / 0.0053 ± 0.0007 / 22.7 / 27.08.
  Recomputed with the M3 metric code: identical FID and CLIP.
- **Figure:** `lora_strength.png`.

### 3.3 Guidance sensitivity: fidelity vs diversity
- **Figure:** `guidance_curves.png` (KID, FID, CLIP vs w; KID–CLIP trade-off).
- {{paragraph}}

### 3.4 Embedding choice
- **Table:** `embedding_table.csv`. {{paragraph}}

### 3.5 Training
- **Figure:** `lora_training_curves.png`, `lora_training_samples.png`. Val {{…}} → {{…}},
  probe {{…}} → {{…}}.

### 3.6 Qualitative alignment and failure cases
- **Figures:** `hard_cases_1.png`, `hard_cases_2.png`, `failures_lowest_clip.png`,
  `failures_lora_drop.png`.
- {{notes per category: counts, colours, several objects, binding}}

## 4. Discussion
- **Fidelity vs diversity.** Guidance trades variety and realism for caption match; the chosen w
  sits {{where}} on the curve.
- **Limits of CLIP conditioning.** CLIP encodes a caption as a bag of loosely bound concepts:
  counts, colour-to-object binding and spatial relations are weak; captions beyond 77 tokens are
  cut. No LoRA on the U-Net can fix what the frozen text encoder does not separate.
- **What the LoRA does and does not do.** {{measured effect size, with error bars}};
  domain adaptation toward COCO's everyday-photo look, not broad improvement.
- **Ethics.** Dataset bias: COCO's captions and photos over-represent some people, places and
  activities, and SD's LAION pre-training adds web-scale bias and possible memorization; a COCO
  LoRA moves outputs toward COCO's own distribution. Misuse: photorealistic generation can make
  deceptive images; we keep SD's safety checker on, release no new weights beyond a small
  adapter, and the work is research-only. Evaluation bias: Inception and CLIP features carry
  their own training biases.
- **Limitations.** One seed per caption; n = 1,000 for FID; one sampler family per run; one
  machine's timings.

## 5. Reproducibility
- Branch `connor/m3`; notebooks 06_m3, 07_m3, 08_m3; code in `src/m3/`; every image's settings,
  noise hash and timing in `results/m3/runs.csv`.
- Commands: `python -m src.m3.sweep all` → Notebook 07_m3 → `python -m src.m3.evaluate all` →
  Notebook 08_m3.
