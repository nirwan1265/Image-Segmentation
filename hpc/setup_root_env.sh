#!/bin/bash
# Run once on a network-enabled setup/login node, never in BioDesignGPT/base.
set -euo pipefail
PROJECT=${1:-/share/maize/ntanduk/plantsegmenter}
PREFIX=${2:-${PLANTSEG_ENV:-/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu}}
case "$PREFIX" in
  /*) ;;
  *) echo "Use an absolute Conda environment prefix." >&2; exit 2 ;;
esac
if [ "$PREFIX" = / ]; then echo "Do not install into the filesystem root." >&2; exit 2; fi
test -f "$PROJECT/requirements-root-hpc.txt" || { echo "Copy the project source/requirements first." >&2; exit 2; }
if [ -e "$PREFIX" ]; then
  echo "Refusing to overwrite $PREFIX. Use its Python, or pass a new prefix as the second argument." >&2
  exit 2
fi
command -v conda >/dev/null || { echo "Load your site's Conda/Miniforge module first." >&2; exit 2; }
conda create --yes --prefix "$PREFIX" --override-channels --channel conda-forge python=3.11 pip tk
PY="$PREFIX/bin/python"
export PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=false
unset PYTHONPATH PYTHONHOME
"$PY" -m pip --isolated install --upgrade pip
# Matched Linux CUDA 12.8 wheels; driver compatibility is checked in a GPU job.
"$PY" -m pip --isolated install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip --isolated install -r "$PROJECT/requirements-root-hpc.txt"
"$PY" -m pip --isolated check
"$PY" -m pip --isolated freeze > "$PROJECT/root_environment_freeze.txt"
mkdir -p "$PROJECT/logs" "$PROJECT/cache/torch" "$PROJECT/cache/huggingface"
echo "Created separate environment: $PREFIX"
echo "Activate: conda activate $PREFIX"
echo "GPU test: sbatch $PROJECT/hpc/check_root_gpu.slurm"
echo "GUI (interactive desktop/X forwarding only): $PY $PROJECT/app/plant_segmenter.py"
