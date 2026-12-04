# From Words to Worlds: Milestone 3 draft report

**IE 7615 Group 2 · Text-to-image generation with Stable Diffusion 1.5 conditioned on CLIP
embeddings of COCO captions**

Status: DRAFT with results (runs finished 2026-12-04). Every number comes from
`results/m3/metrics/` and `results/m3/sweep/`, and every figure is produced by Notebook 08 (M3)
into `results/m3/figures/`. Prose still to be edited for the final report.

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
- SD's own safety checker is kept; its flags are logged. It flagged 82 of the 7,400 M3 images
  (1.1%) and returned them all black; the flagged prompts include food and animals (pizza,
  pancakes, giraffes), so these are false positives (§3.2).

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
- Result: **PNDM, 20 steps, guidance 7.5**: CLIP 26.69 [25.80, 27.54], 7.3 s/image. The best
  condition was DDIM / 30 / 7.5 (CLIP 26.93). The paired difference best − chosen is +0.24
  [−0.33, +0.82], which cannot be told apart on 50 captions. 9 of the 45 conditions were within
  1%.
- Embedding tests A, B and A+B on the 200 sensitivity captions at those settings; a variant
  replaces the default only if its paired CLIP gain has a 95% CI above 0 and its KID is no worse
  than the default's by more than 1 std. Result: **the default (final layer, `""`) stays**; no
  variant passed (§3.4).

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
    model differences as a paired bootstrap (same resampled captions for both models);
  - **KID** (polynomial-kernel MMD², 100 subsets of min(500, n)), unbiased at small n;
  - **IS** (10 splits);
  - **CLIP score** (ViT-L/14, 100 · max(cos, 0)) with 95% bootstrap CIs and paired differences.
- Reference floor: real-vs-real FID/KID at the same n (1,000 seeded train photos, and a
  200-photo subset, against the 1,000 real held-out photos).
- Caveats: FID at n = 1,000 reads high and is not comparable with published FID-30k numbers; CLIP
  score shares its text encoder with SD (home-field judge).

## 3. Results

### 3.1 Sampling settings (pilot + sweep)
- **Figure:** `sweep_clip_vs_guidance.png`, `sweep_clip_vs_seconds.png`, the three comparison
  grids.
- Guidance does most of the work. Turning guidance on lifts CLIP from about 21 (w = 1) to about
  26 at w = 4. From w = 7.5 to 15 the curves are flat within their confidence bands, so most of
  the alignment is bought by w ≈ 7.5.
- Samplers agree at 20–30 steps. DDIM and Euler reach the same plateau, and PNDM matches them at
  20 and 30 steps. The one clear sampler effect is **PNDM at 10 steps, which degrades as guidance
  rises** (CLIP 25.6 at w = 7.5, 24.9 at 10, 23.9 at 15). Its multistep start does not settle in
  so few steps at strong guidance.
- Going from 20 to 30 steps changes nothing measurable but costs 45% more time (7.3 → 10.6
  s/image). At w = 1 an image takes about 2 s, because diffusers skips the unconditioned pass
  when guidance is off.

### 3.2 Main comparison (Table 1)
| Model | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP ↑ |
|---|---|---|---|---|
| Stock SD 1.5 | 66.46 ± 1.29 | 3.37 ± 0.50 | 23.89 ± 1.71 | 26.20 [25.99, 26.40] |
| + LoRA ×0.5 | 64.78 ± 1.18 | 3.23 ± 0.55 | 23.77 ± 2.57 | 26.75 [26.55, 26.95] |
| + LoRA ×1.0 (final) | 64.80 ± 1.38 | 3.33 ± 0.63 | 23.81 ± 1.73 | 26.96 [26.74, 27.16] |
| real vs real (1,000 train photos vs the 1,000 held-out) | 59.41 | 0.10 ± 0.22 | — | — |

n = 1,000 held-out captions, one image each (seed = image_id), at PNDM / 20 / 7.5 / final layer /
`""`. FID ± is the bootstrap std over the generated images (spread only: resampling repeats
images, which inflates FID, so bootstrap percentiles are not an interval for FID). KID is the mean ±
std over 100 subsets of 500, IS is over 10 splits, and CLIP is given with a 95% bootstrap CI.

- **Alignment: a clear LoRA gain.** Paired CLIP difference on the same captions and seeds: LoRA
  ×0.5 − stock **+0.55 [+0.41, +0.70]**, and LoRA ×1.0 − stock **+0.76 [+0.58, +0.94]**. The gain
  grows with adapter strength.
- **Fidelity: a small improvement that is not significant.** Paired FID difference: LoRA ×0.5 −
  stock −1.68 ± 0.99 (≈95% [−3.62, +0.27]), and LoRA ×1.0 − stock −1.66 ± 1.27 (≈95% [−4.14,
  +0.83]). KID moves by less than its std, and IS does not change. All three models sit well
  above the real-vs-real floor (FID 59.4, KID ≈ 0), so the gap to real photos is about 7 FID
  points for stock and about 5.4 for the LoRA.
- **Safety checker.** It blacked out 8 (stock), 8 (×0.5) and 12 (×1.0) of the 1,000 images, 19
  captions in all. Re-scored on the 981 captions flagged in none of the three: FID 65.01 / 63.26 /
  62.16, KID ×1000 3.13 / 2.94 / 2.91, CLIP 26.29 / 26.84 / 27.11. The paired CLIP gain of
  ×1.0 over stock is +0.82 [+0.65, +0.98]. The conclusions do not change.

- Pilot study (2026-11-20, Euler / 10 / w 10, `""`; separate LoRA): stock FID 69.95 /
  KID 0.0064 ± 0.0006 / IS 21.2 / CLIP 26.58; LoRA 67.66 / 0.0053 ± 0.0007 / 22.7 / 27.08.
  Recomputed with the M3 metric code: identical FID and CLIP. The pilot's CLIP gain (+0.49) is
  reproduced and slightly exceeded here (+0.76), with a separately trained adapter, at different
  sampler settings, through a separately written training pipeline.
- **Figure:** `lora_strength.png`.

### 3.3 Guidance sensitivity: fidelity vs diversity
- **Figure:** `guidance_curves.png` (KID, FID, CLIP vs w; KID–CLIP trade-off).

| w | stock KID ×1000 | stock CLIP | LoRA KID ×1000 | LoRA CLIP |
|---|---|---|---|---|
| 1 | 21.12 ± 2.38 | 21.88 | 20.60 ± 2.48 | 21.66 |
| 4 | **2.22 ± 0.71** | 26.38 | **2.39 ± 0.98** | 26.87 |
| 7.5 | 3.11 ± 0.91 | 26.54 | 5.21 ± 1.44 | 26.95 |
| 10 | 3.63 ± 0.80 | **26.96** | 4.62 ± 1.19 | **27.18** |
| 15 | 4.89 ± 0.53 | 26.54 | 3.82 ± 0.74 | 27.13 |

n = 200 sensitivity captions per cell; the real-vs-real floor at n = 200 is KID ≈ 0
(−0.12 ± 0.36), FID 131.6.

- Without guidance (w = 1), images are far from real photos (KID ×1000 ≈ 21) and from their
  captions (CLIP ≈ 22): most "realism" in SD samples comes from guidance.
- **Fidelity is best at w = 4. Above that, stock KID rises steadily with w** (2.2 → 3.1 → 3.6 →
  4.9) while CLIP gains under 1 point and peaks around w = 10. That is the fidelity-vs-diversity
  trade-off: stronger guidance pulls every image toward its caption and narrows and saturates the
  set. The LoRA curve has the same shape at n = 200, but it is noisier and not monotone (its KID
  std is 1–1.4).
- At every w > 1, the LoRA's CLIP is 0.2–0.6 above stock.

### 3.4 Embedding choice
- **Table:** `embedding_table.csv` (200 captions, PNDM / 20 / 7.5).

| Variant | CLIP | Paired gain vs default [95% CI] | KID ×1000 | Passes rule |
|---|---|---|---|---|
| default (final layer, `""`) | 26.54 | — | 3.11 ± 0.91 | — |
| A: penultimate layer | 26.02 | −0.53 [−0.94, −0.10] | 2.81 ± 0.96 | no |
| B: negative prompt | 26.63 | +0.08 [−0.29, +0.46] | 4.44 ± 1.13 | no |
| A+B | 25.81 | −0.73 [−1.22, −0.25] | 3.31 ± 1.00 | no |

- **A** (penultimate layer) is significantly *worse* at alignment. It gives slightly more
  realistic, lower-KID images (and the lowest FID at this n, 134.9 vs 143.2), but within KID's
  std. That fits the penultimate layer being less specific: SD 1.5 was trained on the final layer.
- **B** (negative prompt) does not change alignment measurably and raises KID: the negative prompt
  pushes images away from a "low-quality photo" look that real COCO snapshots often have.
- A and B together are worse than either alone. The default stays.

### 3.5 Training
- **Figure:** `lora_training_curves.png`, `lora_training_samples.png`. Fixed-noise denoising
  loss, held-out val **0.14862 → 0.14841** and train probe **0.15033 → 0.15004**, every 250
  updates.
- Both curves fall at every check, most in the first 500 updates, and flatten as the cosine
  schedule takes the learning rate to 0. Validation never rises, so there is no sign of
  overfitting. The relative drop is small (0.14% val), as expected for a rank-8 adapter on a
  model already trained on far more data; the generation metrics in §3.2 show it is enough to move
  CLIP by +0.76.
- Training ran on the M4 Max: 4,000 updates in 1 h 41 min of training (2 h 58 min wall time with
  validation and sample rendering). There were no fp16 overflows, one session, and the smoke
  test, gradient check, resume check and reload verification all passed.

### 3.6 Qualitative alignment and failure cases
- **Figures:** `hard_cases_1.png`, `hard_cases_2.png`, `failures_lowest_clip.png`,
  `failures_lora_drop.png`.
- **Counts** are approximate: two elephants are right, but "three turkeys" gives four (both
  models) and "three men" gives four (stock) or two (LoRA).
- **Colours** can take over a whole image: "a black and white cow … lush green field" comes out
  entirely grayscale in both models, and the "massive blue umbrella" is magenta with a blue band.
  Simple single-object colours ("cats on a pink blanket") work.
- **Several objects:** the main objects appear, but secondary ones are often dropped (utensils,
  the toaster, the phone) or merged (stock fuses the mouse and phone into one object).
- **Attribute binding fails in all three cases.** "A red shirt … yellow surfboard" becomes a blue
  shirt on a red surfboard. "White cake on a red plate" becomes a red cake (LoRA: on a white
  plate, a full swap). "Neon green shirt, black pants, pink umbrella": the pink spreads to the
  clothes. The colours exist but are bound to the wrong objects: CLIP's text embedding does not
  keep "which colour goes with which noun".
- **Lowest CLIP with the final model:** mostly a dropped secondary subject (the moon beside the
  jet, the cat watching the laptop, the tall building), plus vague captions ("a picture of an
  outside territory").
- **Largest drop from stock to the LoRA:** unreadable sign text (both), a skiers-not-shadows
  rendering that people might prefer but CLIP scores lower, and dropped produce. The LoRA keeps
  each image's composition (same seed) and moves the look toward plain everyday snapshots, but it
  fixes none of the binding failures.

## 4. Discussion
- **Fidelity vs diversity.** Guidance trades variety and realism for caption match; the chosen w
  sits just past the fidelity optimum (w = 4) and just before the alignment peak (w = 10): it
  gives up about 0.9 KID ×1000 against w = 4 for +0.16 CLIP, and about 0.4 CLIP against w = 10
  for 0.5 lower KID. Raising w further only lowers fidelity.
- **Limits of CLIP conditioning.** CLIP encodes a caption as a bag of loosely bound concepts:
  counts, colour-to-object binding and spatial relations are weak; captions beyond 77 tokens are
  cut. No LoRA on the U-Net can fix what the frozen text encoder does not separate.
- **What the LoRA does and does not do.** It raises caption alignment by +0.76 CLIP [+0.58,
  +0.94] on 1,000 unseen captions, and fidelity by about −1.7 FID, which is within the noise
  (±1.3), with no change in KID or IS. It moves images toward COCO's everyday-photo look. It does
  not fix counting or attribute binding, which the frozen CLIP text encoder decides. This is
  domain adaptation, not broad improvement.
- **Ethics.** Dataset bias: COCO's captions and photos over-represent some people, places and
  activities, and SD's LAION pre-training adds web-scale bias and possible memorization; a COCO
  LoRA moves outputs toward COCO's own distribution. Misuse: photorealistic generation can make
  deceptive images; we keep SD's safety checker on, release no new weights beyond a small
  adapter, and the work is research-only. Evaluation bias: Inception and CLIP features carry
  their own training biases.
- **Limitations.** One seed per caption; n = 1,000 for FID (and n = 200 for the guidance and
  embedding studies, where KID is the measure to read); one adapter rank and one training length;
  one machine's timings; CLIP score shares its text encoder with SD; the safety checker blacks out
  about 1% of images, so we report the metrics both with and without those images.

## 5. Reproducibility
- Branch `connor/m3`; notebooks 06_m3, 07_m3, 08_m3; code in `src/m3/`; every image's settings,
  noise hash and timing in `results/m3/runs.csv`.
- Commands: `python -m src.m3.sweep all` → Notebook 07_m3 → `python -m src.m3.evaluate all` →
  Notebook 08_m3.
