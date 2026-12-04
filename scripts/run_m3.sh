#!/usr/bin/env bash
# Milestone 3 long runs, in order, on one machine (used on the Mac, mps). Every stage resumes:
# rerun the script after an interruption and finished work is skipped.
#
#   caffeinate -i bash scripts/run_m3.sh            # all stages
#   STAGES="eval metrics nb08" bash scripts/run_m3.sh
#
# Stages: sweep (2,250 images) -> nb06 (selection + embedding tests A/B, 800 images) ->
#         nb07 (LoRA training, 4,000 updates) -> eval (~5,000 images) -> metrics -> nb08
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
LOG=results/m3/logs/pipeline.log
mkdir -p results/m3/logs
STAGES=${STAGES:-"sweep nb06 nb07 eval metrics nb08"}

stamp() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
nbrun() {
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=t2i-diffusion "$1" \
    >> "results/m3/logs/$(basename "$1" .ipynb).log" 2>&1
}

for s in $STAGES; do
  stamp "start $s"
  case $s in
    sweep)   python -u -m src.m3.sweep generate >> results/m3/logs/sweep_generate.log 2>&1 ;;
    nb06)    nbrun notebooks/06_m3_scored_sweep.ipynb ;;
    nb07)    nbrun notebooks/07_m3_lora_coco.ipynb ;;
    eval)    python -u -m src.m3.evaluate generate >> results/m3/logs/eval_generate.log 2>&1 ;;
    metrics) python -u -m src.m3.evaluate metrics >> results/m3/logs/eval_metrics.log 2>&1 ;;
    nb08)    nbrun notebooks/08_m3_evaluation.ipynb ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac
  stamp "done $s"
done
stamp "ALL DONE"
