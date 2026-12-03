#!/bin/bash
#SBATCH --job-name=plant-root-all-aug
#SBATCH --output=logs/root_all_aug_%j.out
#SBATCH --error=logs/root_all_aug_%j.err
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:55:00
#SBATCH --signal=USR1@120

set -euo pipefail

PROJECT=${PLANTSEG_ROOT:-/share/maize/ntanduk/plantsegmenter}
ENV_PREFIX=${PLANTSEG_ENV:-/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu}
PY="$ENV_PREFIX/bin/python"

test -n "${SLURM_JOB_ID:-}" || { echo "Submit with sbatch; do not run training on the login node." >&2; exit 2; }
test -x "$PY" || { echo "Missing environment Python: $PY" >&2; exit 2; }
cd "$PROJECT"
test -f hpc/root_train_all_aug.json

module load cuda
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PROJECT/cache/huggingface" TORCH_HOME="$PROJECT/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

nvidia-smi
"$PY" hpc/check_root_gpu.py
"$PY" app/root_dataset.py check --work "$PROJECT/root_dataset" --source-root "$PROJECT/root_images"

# Slurm maps the allocated GPU to cuda:0. Do not override CUDA_VISIBLE_DEVICES.
srun --kill-on-bad-exit=1 "$PY" -u app/root_trainer.py \
  --config hpc/root_train_all_aug.json \
  --run-dir "$PROJECT/root_runs/all_aug_${SLURM_JOB_ID}"
