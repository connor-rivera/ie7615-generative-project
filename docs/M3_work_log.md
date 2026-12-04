# Milestone 3: what was done, start to finish

Log of the Milestone 3 work, from the planning session (2026-12-03) to the finished runs
(2026-12-04). It explains what was decided, what was built, what was run, what went wrong and how
it was fixed, and what the results are. The report draft is `docs/M3_report_draft.md`. The
original plan is `Semester Projects/Generative Project M3 plan.md`, outside the repo.

---

## 1. Starting point

### What existed before Milestone 3
- **Milestone 1:** the cleaned COCO 2017 val set, 4,785 images and 23,925 captions, from
  `src/clean.py` and `manifests/manifest.json`. It drops 165 grayscale images, 53 images with
  aspect ratio above 2.0, and 13 duplicate captions.
- **Milestone 2, Mihir, on `main`:**
  - **Notebook 05:** passing CLIP embeddings into SD explicitly gives the same pixels as plain
    text prompts.
  - **Notebook 06:** an exploratory sweep that changed one setting at a time, on 3 prompts with
    1 seed and no score.
  - **Notebook 07:** a rank-8 LoRA on 500 food images from train2017, trained for 300 updates on
    a Colab T4. It had no validation loss and no metric.
- **Connor's pilot (`connor/part2-lora`, unmerged):**
  - A sweep scored with CLIP picked Euler, 10 steps, guidance 10.
  - A rank-8 LoRA was trained for 4,000 steps on a seeded split of the cleaned set.
  - On 1,000 held-out captions: stock FID 69.95 and CLIP 26.58; LoRA FID 67.66 and CLIP 27.08.

### Milestone 3 requirements
- FID and Inception Score.
- Prompt–image alignment, judged by eye and backed up by CLIP score.
- Sensitivity to guidance scale and to embedding choice.
- A comparison of models.
- An evaluation notebook with tables and plots, and a draft report of methods and results.
- **End goal:** one `generate(prompt)` function that gives the closest image it can for any
  prompt.

### Decisions from the planning session (user, 2026-12-03)
1. Build on Mihir's notebooks 05–07 and swap in Connor's methods where they help, so there is
   one track, not two.
2. **The trained LoRA stays in the final model**, with its training fully documented, even if it
   scores about the same as stock SD. A rank-8 adapter (about 1.6M parameters on an ~860M U-Net)
   can shift style and subject matter but can't make SD broadly better. It is framed as
   *adapting a pretrained model to a target domain, and measuring the effect*.
3. **Don't train for "anything."** Quality on arbitrary prompts comes from pretrained SD plus
   tuned settings.
4. **COCO only.** Everything comes from the cleaned val2017 set: training, evaluation, sweep
   prompts and grids. There are no non-COCO images, captions or prompts. The LoRA trains on a
   seeded by-image split (3,785 train / 1,000 held out). "Unseen prompts" means the 1,000
   held-out captions.
5. **No BERT.** SD 1.5's U-Net only understands CLIP ViT-L/14 embeddings.
6. **Embedding choice** means what goes into the U-Net's text input:
   - **A:** the final CLIP layer vs the penultimate one.
   - **B:** the empty prompt `""` vs Mihir's negative prompt on the unconditioned side of
     guidance.
7. **One configuration only:** one sampler setting and one LoRA. Mihir's food LoRA becomes "the
   early exploratory run".

### How the plan changed when the work started
The plan assumed Colab for the long runs and had the user running git. At the start of the work
session the user changed three things:

| Plan said | Changed to | Why |
|---|---|---|
| The user runs every git command | **Claude runs git**: commit, merge, branch. **Never push.** No Claude co-author line in commits | The user was on a stable connection and wanted it done in one go |
| Long runs on Colab, started by the user | **Long runs on the Mac** (M4 Max, `mps`) under `caffeinate`. Every notebook still runs on Colab's `cuda` too | No Colab sessions or Drive juggling; one machine for everything |
| Check in after step 2 | **Run straight through to completion** | The user asked for it |

The user also approved these choices:
- Commit the docx edit and `Project Proposal/`.
- Delete the scratch folders.
- Keep the pilot image folders untracked.
- Merge only `connor/part2-lora`, and leave Thavishka's branch for a PR because of a docx
  conflict.
- Test embedding choices A and B.

---

## 2. Git work

All on the local machine. **Nothing has been pushed.**

| Commit | Branch | What |
|---|---|---|
| `a6c9c71` | `connor/part2-lora` | Procedures and Findings one-pager edit + `Project Proposal/` |
| `54310ad` | `main` (local) | Merge of `connor/part2-lora` into `main` (clean merge, no overlapping files) |
| `13df448` | `connor/m3` | Phase 1 drafts (all new files, see §3) |
| `c87c766` | `connor/m3` | Metric fixes after the runs (see §6) |
| `09efabe` | `connor/m3` | Results, executed notebooks, figures, final adapter, filled report draft |

Housekeeping:
- **Scratch folders deleted:** `results/lora/{memtest, smoke, smoke_mislabelled_4000}` and the
  old latent caches.
- **iCloud duplicates:** iCloud had created 138 files named `… 2.png` / `… 2.ipynb` during the
  checkout. All 138 were byte-identical to their originals, so they were moved out of the repo.
- **Co-author lines:** the first two commits went in with a Claude co-author line, against the
  user's rule. Nothing had been pushed, so the commits were rewritten without it before the work
  continued.

---

## 3. Phase 1: what was built

Everything is new. Mihir's notebooks 05–07 are untouched, and the M3 versions are separate files.

### Step 1: the split
- Rebuilding the by-image split from seed 7615 gives exactly the saved `manifests/split.json`:
  3,785 train / 1,000 held out, no overlap.
- Every caption of an image is on the same side, so no training caption describes a held-out
  photo.
- `manifests/val2017_sha256.json` records the SHA-256 of all 4,785 original JPEGs.
- `src/m3/coco_images.py` verifies the JPEGs against those hashes, or downloads them by ID from
  COCO's official server. A downloaded file was checked byte-identical to the local copy. So
  Colab needs no uploads.

### Step 2: fixed caption sets (`src/m3/sets.py` → `manifests/m3_caption_sets.json`)
All from the held-out 1,000, disjoint, seed = image_id:
- **12 hard cases**, picked by hand, 3 for each of four categories:
  - counts (2 elephants, 3 turkeys, 3 men)
  - colours (black-and-white cow, blue umbrella, pink blanket)
  - several objects (vegetables with utensils, kitchen appliances, desk items)
  - attribute binding (red shirt + yellow surfboard, white cake + red plate, green shirt +
    black pants + pink umbrella)
- **50 sweep captions**, a seeded draw. The plan said about 100; 50 kept the full 45-condition
  grid at about 3.7 h on the Mac instead of about 7.5 h.
- **200 sensitivity captions**, a seeded draw. Used for the embedding tests, the guidance curves
  and the LoRA's validation loss.

The file also stores SHA-256s of the split and of the prompts file, and `check_sets()` verifies
them, so a changed split can't slip through unnoticed.

### Step 3: shared sampling code and the scored sweep
**`src/m3/sampling.py`:** one `Generator` used by every stage.
- SD 1.5 pinned to revision `451f4fe`, float16.
- Captions are encoded explicitly with SD's own CLIP and passed in as `prompt_embeds` /
  `negative_prompt_embeds`.
- Each image gets a fresh scheduler built from the checkpoint config.
- The initial noise is drawn on the CPU in float32 with seed = image_id, then cast to fp16. Its
  SHA-256 is logged.
- The LoRA strength can be changed without reloading the model.
- `run_jobs()` resumes after interruption and writes each image atomically. Each image gets one
  row in `results/m3/runs.csv`, which extends Mihir's Notebook 06 schema with M3 columns.

**`src/m3/sweep.py` + `notebooks/06_m3_scored_sweep.ipynb`:**
- The grid is guidance {1, 4, 7.5, 10, 15} × sampler {PNDM, DDIM, Euler} × steps {10, 20, 30}:
  45 conditions × 50 captions = 2,250 images, each scored with CLIP.
- **Selection rule, written down before any result was seen:** among conditions within 1% of
  the best mean CLIP score, take the lowest guidance, then the fewest steps.
- The embedding tests (default, A, B, A+B) then run on the 200 sensitivity captions at the
  winning settings.
- **Rule for the embedding tests:** a variant replaces the default only if its paired CLIP gain
  has a 95% CI above 0 *and* its KID is no worse than the default's KID + 1 std.

### Step 4: LoRA training (`src/m3/train.py` + `notebooks/07_m3_lora_coco.ipynb`)
- **Adapter:** rank 8, α = 8, on `to_q`, `to_k`, `to_v` and `to_out.0`: 1,594,368 trainable
  parameters, the same count as Mihir's Notebook 07.
- **Objective:** the standard noise-prediction (DDPM) MSE.
- **Optimizer:** AdamW, lr 1e-4, cosine schedule with 100 warmup updates, gradient clip 1.0.
- **Length:** 4,000 updates × batch 4 (about 4.2 passes over the data).
- **Captions:** a random one of the image's 3–7 captions each step. 10% of captions are replaced
  by `""` so guidance keeps working.
- **VAE latents** are cached (the posterior mean and std of the 3,785 train images and the 200
  validation images), and a fresh latent
  is sampled each step.
- **Validation:** a denoising loss with fixed latents, noise and timesteps {100, 300, 500, 700,
  900}, every 250 updates. It runs on the 200 held-out sensitivity images ("val") and on 64
  training images ("probe"). Fixed noise is what makes the curve readable, unlike the noisy
  training loss.
- **Samples:** the 8 hard-case captions are rendered at every checkpoint.
- **Checkpoints:** fingerprinted, every 500 updates, with exact resume.
- **Guards:**
  - a gradient check
  - a 5-update smoke test with checks that frozen weights stay frozen
  - reload verification: a fresh pipeline loads the saved adapter, and every tensor is compared
- **Precision:** float32 on the Mac (`mps`). On Colab (`cuda`) the notebook switches to fp16
  autocast + GradScaler.
- **Checkpoint choice:** the final adapter is the last checkpoint. Validation is not used to pick
  a checkpoint, because the held-out images are also the evaluation images.

### Step 5: metrics (`src/m3/metrics.py`)
Ported from `connor/part2-lora`, then restructured so features are computed once and reused:
- **FID, KID and IS** use torch-fidelity's Inception-v3. FID is measured against the 1,000 real
  held-out photos (512 center crop).
- **CLIP score** uses ViT-L/14 with the transformers 5 fix (a full forward pass).
- Inception features and CLIP scores are cached per image. So subsets, bootstraps and paired
  comparisons cost almost nothing.
- Error bars: bootstrap for FID; subsets for KID; splits for IS; a 95% bootstrap CI for CLIP,
  plus paired differences on the same captions.
- **Check:** recomputing the pilot images gave identical FID (69.9457 / 67.6577) and CLIP
  (26.585 / 27.076).

### Step 6: evaluation and `generate(prompt)`
- **`src/m3/evaluate.py`:** generates every evaluation image and writes the metric files:
  - **main:** 1,000 held-out captions × {stock, LoRA ×0.5, LoRA ×1.0}
  - **guidance:** 200 sensitivity captions × 5 guidance values × {stock, LoRA}
  - **reference:** the real-vs-real floor
- **`notebooks/08_m3_evaluation.ipynb`:** reads the saved results and doesn't generate. It
  covers the sets and the configuration, the main table, guidance curves, the embedding table,
  the LoRA-strength curve, hard-case grids (real | stock | LoRA) with notes, failure cases, a
  training recap, and a `generate()` demo. Figures go to `results/m3/figures/`.
- **`src/m3/generate.py`:** `generate(prompt, seed=None, lora_scale=None, **overrides)`. It
  loads `results/m3/final_config.json` and the final LoRA, and runs on `cuda`, `mps` or `cpu`.
  It also has a command-line version.

### Step 7: report draft (`docs/M3_report_draft.md`)
Methods written in full, results as placeholders until the runs finished (filled in on
2026-12-04).

### Running it all: `scripts/run_m3.sh`
Runs the stages sweep → nb06 → nb07 → eval → metrics → nb08 in order, under `caffeinate`, logging
to `results/m3/logs/`. Every stage resumes, and `STAGES="…"` reruns only some of them.

---

## 4. Checks before the long runs
| Check | Result |
|---|---|
| Split rebuilt from seed 7615 equals `split.json` | identical |
| Explicit CLIP conditioning vs diffusers' text path, all 3 samplers, both unconditioned options | maximum pixel difference 0 |
| Penultimate-layer embeddings computed by hand vs the reference | identical, pixel difference 0 |
| M3 metric code on the pilot images | identical FID and CLIP |
| LoRA parameter count | 1,594,368, the same as Mihir's |
| Training smoke test | passed in 1,099 s: gradient check OK, all 256 adapter tensors changed, frozen weights untouched, resume restored step 8, reload verified 256 tensors in 128 layers |

### Bugs found and fixed during Phase 1
- **diffusers' own `clip_skip` crashes under transformers 5**, because the CLIP LayerNorm
  moved. That's the very option test A needs. Fix: `final_layer_norm()` finds the LayerNorm in
  either place, and the penultimate-layer embeddings are computed explicitly.
- **Attention slicing slowed generation.** The pilot ran without it, so it is off by default.

---

## 5. The long runs (all on the Mac)

| Stage | Start | End | What happened |
|---|---|---|---|
| Sweep, 2,250 images | 12-03 14:37 | 18:40 | Finished, about 6.6 s/image. A few images had been made before an intentional pause for the smoke test, and it resumed cleanly |
| Notebook 06 | 18:40 | **failed** | `pandas` was not installed in the venv. Installed 3.1.2, added it to `requirements.txt`, and restarted from nb06 (the sweep was not redone) |
| Notebook 06 (retry) | 18:41 | 20:22 | Selection + 800 embedding-test images |
| Notebook 07 | 20:22 | 23:20 | 4,000 updates: 1 h 41 min of training, 2 h 58 min wall time with validation and samples |
| Evaluation images | 23:20 | 12-04 07:57 | About 4,400 new images, about 7.2 s/image |
| Metrics + notebook 08 | 07:57 | 08:16 | All done |
| Metric fixes, rerun of metrics + nb08 | about 08:30 | 08:50 | See §6 |

In total, 7,400 M3 images were generated.

---

## 6. Problems found in the first results, and the fixes
Reading the first finished output turned up three problems in how the numbers were reported. The
images and the scores per image were fine.

1. **The FID "confidence interval" didn't contain the FID.** Stock FID was 66.46, but its "95%
   interval" was 81.8–86.7. Bootstrap resampling repeats images, and FID reads repeats as lost
   diversity, so every resample scores worse.
   - **Fix:** report only the bootstrap std (a fair measure of spread).
   - **Added:** a *paired* FID difference between models, which resamples the same captions for
     both, so the bias cancels.
2. **The real-vs-real floor was at the wrong sample size.** It compared 500 photos with 500 and
   gave FID 97, which looked worse than our generated images (66 at 1,000 vs 1,000).
   - **Fix:** compare 1,000 seeded *train* photos with the 1,000 held-out photos (FID 59.4), plus
     a 200-photo subset for the n = 200 studies.
3. **The safety checker's black images were treated as model failures.** SD's safety checker had
   replaced 82 of the 7,400 images (1.1%) with black. The flagged prompts were harmless (pizza,
   pancakes, giraffes). In the main set it flagged 8 stock, 8 LoRA ×0.5 and 12 LoRA ×1.0 images.
   Black images dominated the "failure case" grids.
   - **Fix:** the main numbers keep them, because they are what the system outputs. A second set
     of numbers covers the 981 captions flagged in none of the models, and the failure grids
     exclude flagged images.

After the fixes, the metrics and notebook 08 were rerun. The features were cached, so nothing had
to be regenerated.

---

## 7. Results

### Settings chosen by the sweep: PNDM, 20 steps, guidance 7.5
- **Chosen setting:** CLIP 26.69, 7.3 s/image.
- **Best single condition:** DDIM / 30 / 7.5, CLIP 26.93. The paired difference was +0.24
  [−0.33, +0.82], so the two can't be told apart. 9 of the 45 conditions were within 1%.
- **Guidance does most of the work:** CLIP is about 21 at w = 1 and about 26 at w = 4, then flat
  from 7.5 to 15.
- **Samplers:** they agree at 20–30 steps. The exception is PNDM at 10 steps, which degrades as
  guidance rises (CLIP 23.9 at w = 15).
- **30 steps vs 20:** nothing measurable gained, for 45% more time.

### Embedding choice: the default stays (final layer, `""`)
| Variant | Paired CLIP gain [95% CI] | KID ×1000 | Verdict |
|---|---|---|---|
| default | — | 3.11 ± 0.91 | kept |
| A: penultimate layer | −0.53 [−0.94, −0.10] | 2.81 ± 0.96 | worse alignment |
| B: negative prompt | +0.08 [−0.29, +0.46] | 4.44 ± 1.13 | no gain, worse KID |
| A+B | −0.73 [−1.22, −0.25] | 3.31 ± 1.00 | worse alignment |

### Training
- **Validation loss:** 0.14862 → 0.14841. **Probe loss:** 0.15033 → 0.15004.
- Both fell at every check, with no overfitting and no fp16 overflows.
- The drop is small, as expected for a rank-8 adapter.

### Main comparison (1,000 held-out captions, final settings)
| Model | FID ↓ | KID ×1000 ↓ | IS ↑ | CLIP ↑ [95% CI] |
|---|---|---|---|---|
| Stock SD 1.5 | 66.46 ± 1.29 | 3.37 ± 0.50 | 23.89 | 26.20 [25.99, 26.40] |
| + LoRA ×0.5 | 64.78 ± 1.18 | 3.23 ± 0.55 | 23.77 | 26.75 [26.55, 26.95] |
| + LoRA ×1.0 (final) | 64.80 ± 1.38 | 3.33 ± 0.63 | 23.81 | 26.96 [26.74, 27.16] |
| Real vs real, same n | 59.41 | 0.10 ± 0.22 | — | — |

- **Alignment:** the LoRA's gain is clear and grows with strength. Paired CLIP gain:
  **+0.55** [+0.41, +0.70] at ×0.5 and **+0.76** [+0.58, +0.94] at ×1.0.
- **Fidelity:** the improvement is small and not significant. Paired FID difference at ×1.0:
  −1.66 ± 1.27. KID and IS don't change.
- **Without safety-flagged captions** (981 captions): the conclusions don't change. The CLIP gain
  at ×1.0 is +0.82 [+0.65, +0.98].
- **Pilot:** this matches the pilot's direction (+0.49 CLIP), with a different adapter, different
  settings and a separately written pipeline.

### Guidance: the fidelity-vs-diversity trade-off
- Stock KID is lowest at w = 4 (2.2) and rises steadily with w (3.1 → 3.6 → 4.9). CLIP peaks
  near w = 10.
- The chosen w = 7.5 sits between the fidelity optimum and the alignment peak.

### What the grids show
- **Counts:** approximate, often off by one.
- **Colour words:** they can take over a whole image (an all-grayscale scene for a "black and
  white cow").
- **Several objects:** secondary objects get dropped (utensils, the toaster, the phone).
- **Attribute binding:** fails in all three cases. Colours appear but on the wrong objects:
  "red shirt, yellow surfboard" becomes a blue shirt on a red surfboard. This is a limit of the
  CLIP text encoder, which a U-Net LoRA can't fix.
- **The LoRA** keeps each image's composition and shifts its look toward everyday snapshots.

---

## 8. Where everything is
| What | Where |
|---|---|
| Report draft (numbers filled in) | `docs/M3_report_draft.md` |
| This log | `docs/M3_work_log.md` |
| Code | `src/m3/` (sets, sampling, sweep, train, metrics, evaluate, generate, coco_images) |
| Notebooks (executed, outputs saved) | `notebooks/06_m3_scored_sweep.ipynb`, `07_m3_lora_coco.ipynb`, `08_m3_evaluation.ipynb` |
| Final settings | `results/m3/final_config.json` (why: `results/m3/sweep/{selection,embedding}.json`) |
| Final LoRA | `results/m3/lora/coco_r8/final/` (+ `config.json`, `train_log.csv`, `val_log.csv`) |
| Metrics | `results/m3/metrics/` (`main.json`, `guidance.json`, `reference.json`, tables) |
| Figures | `results/m3/figures/` |
| Per-image record (settings, noise hash, timing, safety flag) | `results/m3/runs.csv`, `results/m3/clip_scores.csv` |
| Local only, not in git (about 4.3 GB, all regenerable) | `results/m3/images/`, `features/`, `logs/`, `real_train/`, LoRA checkpoints and samples, the latent cache |

To reproduce everything: `caffeinate -i bash scripts/run_m3.sh`, or on Colab run notebooks 06 →
07 → 08 (M3) in order. Every stage resumes.

To make an image:
```python
from src.m3.generate import generate
generate("A red bus parked beside a snowy mountain road", seed=7).save("bus.png")
```

---

## 9. Still open (for the user)
1. **Push:** `git push -u origin connor/m3`. For `main`, either `git push origin main` (it has
   the local part2-lora merge) or open a PR from `connor/m3` so the team reviews it.
2. **Thavishka's `thavishka/findings-revision`:** open a PR for it, and resolve the docx conflict
   there.
3. **README:** fix the Milestone 2 line about "selected individual generated images".
4. **Report prose:** the numbers and findings are in, but the writing is still a draft.
5. **Team:** tell them the direction (general COCO LoRA, cleaned split, one configuration) and
   share these results.
