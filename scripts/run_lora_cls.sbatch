#!/bin/bash
#SBATCH --job-name=ai_lit_cls
#SBATCH --partition=ice-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/%j.out
#SBATCH --error=slurm/%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm outputs

export HF_HOME="${HF_HOME:-/home/hice1/av84/scratch/hf_cache}"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME/hub"

if command -v module >/dev/null 2>&1; then
  module load "${CUDA_MODULE:-cuda}" 2>/dev/null || module load cuda/12.1 2>/dev/null || module load cuda/12.4 2>/dev/null || true
fi

nvidia-smi
PYTHON_EXEC="/home/hice1/av84/scratch/conda_envs/ai_literacy/bin/python"

srun "$PYTHON_EXEC" -m src.train_lora_cls \
  --dim "${DIM:-conceptual}" \
  --csv "${CSV:-data/coding_n337_reannotated.csv}" \
  --split-csv "${SPLIT_CSV:-data/split_n337_ft80.csv}" \
  --model-id "${MODEL_ID:-google/gemma-4-12B-it}" \
  --prompt-version "${PROMPT_VERSION:-v8}" \
  --folds "${FOLDS:-5}" \
  --epochs "${EPOCHS:-4}" \
  --lr "${LR:-1.5e-4}" \
  --class-power "${CLASS_POWER:-0.85}" \
  --tag "${TAG:-conc_12b_v8_reann_5f}"
