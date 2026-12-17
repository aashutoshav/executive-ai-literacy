#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm outputs outputs/adapters

CSV=data/coding_n337_reannotated.csv
SPLIT=data/split_n337_ft80.csv

j1=$(sbatch --parsable --gres=gpu:a100:1 --time=02:00:00 --job-name=ail_lora12_re \
  --export=ALL,SIZE=12b,CSV=$CSV,SPLIT_CSV=$SPLIT,PROMPT_VERSION=v8,TAG=12b_v8_reann \
  scripts/run_lora_gemma.sbatch)
j2=$(sbatch --parsable --gres=gpu:a100:1 --time=03:00:00 --job-name=ail_conc_re \
  --export=ALL,DIM=conceptual,CSV=$CSV,SPLIT_CSV=$SPLIT,PROMPT_VERSION=v8,EPOCHS=4,CLASS_POWER=0.85,TAG=conc_12b_v8_reann_5f \
  scripts/run_lora_cls.sbatch)
j3=$(sbatch --parsable --gres=gpu:l40s:1 --time=03:30:00 --job-name=ail_gov_re \
  --export=ALL,DIM=governance,CSV=$CSV,SPLIT_CSV=$SPLIT,PROMPT_VERSION=v8,EPOCHS=5,CLASS_POWER=0.75,TAG=gov_12b_v8_reann_5f \
  scripts/run_lora_cls.sbatch)

echo "queued 12B LoRA (a100)            -> job ${j1}"
echo "queued 5-fold conceptual (a100)   -> job ${j2}"
echo "queued 5-fold governance (l40s)   -> job ${j3}"
