#!/bin/bash
#SBATCH --job-name=plant-root-gpu-check
#SBATCH --output=logs/root_gpu_check_%j.out
#SBATCH --error=logs/root_gpu_check_%j.err
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:rtx_6000_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail
PROJECT=${PLANTSEG_ROOT:-/share/maize/ntanduk/plantsegmenter}
ENV_PREFIX=${PLANTSEG_ENV:-/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$PROJECT"
nvidia-smi
"${PLANTSEG_PY:-$ENV_PREFIX/bin/python}" hpc/check_root_gpu.py
