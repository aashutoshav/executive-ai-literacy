#!/usr/bin/env bash
# 5-fold CV across all 337 re-annotated calls using one fixed config:
#   Gemma 4 12B-it LoRA, prompt v9 (with [n_AI_sentences], cosine LR).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm outputs outputs/adapters

CSV=data/coding_n337_reannotated.csv
SPLIT=data/split_n337_cv5.csv

for FOLD in 0 1 2 3 4; do
  jid=$(sbatch --parsable --gres=gpu:l40s:1 --time=01:45:00 --job-name="ail_cv5_f${FOLD}" \
    --export=ALL,SIZE=12b,CSV=$CSV,SPLIT_CSV=$SPLIT,CV_FOLD=$FOLD,PROMPT_VERSION=v9,TAG="12b_v9_cv5_f${FOLD}" \
    scripts/run_lora_gemma.sbatch)
  echo "queued fold ${FOLD} (l40s) -> job ${jid}"
done
