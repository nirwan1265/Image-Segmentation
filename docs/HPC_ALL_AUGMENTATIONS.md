# HPC Pilot With All Augmentation Types

This is the independent native tiled U-Net/ResNet34 trainer. It needs reviewed
binary masks, not a SAM2 bundle or YOLO weights. No job is submitted by the app
or by generating a kit. Run training through Slurm, not on a login node.

## 1. Transfer Reviewed Labels From Your Mac

Run locally, after saving every open label review:

```bash
rsync -av --progress \
  /Users/nirwantandukar/Documents/Github/Image-Segmentation/root_dataset/ \
  ntanduk@login.hpc.ncsu.edu:/share/maize/ntanduk/plantsegmenter/root_dataset/
```

The workspace is ignored by Git, so `git pull` does not transfer approvals or
corrected masks. The corresponding original `root_images/` must already exist
on the server with the same relative filenames and file contents. A server
`--source-root` override rebases the manifest's Mac source path without rewriting
the local manifest. No `rsync --delete` is required.

## 2. Create Or Reuse The Separate Server Conda Prefix

Run on the server after connecting with your usual SSH login:

```bash
cd /share/maize/ntanduk/plantsegmenter
git pull --ff-only

ENV_PREFIX=/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu

# First installation only. If this environment already exists, skip creation.
conda env create -p "$ENV_PREFIX" -f environment-root-hpc.yml

conda activate "$ENV_PREFIX"
export PLANTSEG_ENV="$ENV_PREFIX" PLANTSEG_PY="$ENV_PREFIX/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p logs

python app/root_dataset.py check \
  --work root_dataset --source-root root_images
```

`-p` selects the exact environment directory; `-f` selects the YAML definition.
The Linux GPU YAML installs Python 3.11, exact PyTorch 2.11.0+cu128 /
torchvision 0.26.0+cu128 builds and headless training requirements. It does not
install into base or `biodes-gpu`. It is not the macOS/full-GUI environment.
If the prefix already exists, skip `conda env create` and just activate it;
do not remove or overwrite it. `hpc/setup_root_env.sh` remains an alternative,
not an additional required step. If Conda is unavailable, load your site's module.
If the existing environment is incomplete, stop and choose a new prefix rather
than deleting or overwriting it. The server must have network access during
initial installation; native training itself does not download pretrained weights.

The YAML/prefix/pin checks and existing HPC-export/setup checks passed (eight
focused tests). CUDA wheels were checked against the official PyTorch indexes.
A fresh Linux environment install is not run from the Mac; creation and the
GPU preflight still happen in the user's authenticated HPC session.

The earlier GPU probe passed on the user's RTX PRO 6000 Blackwell allocation.
This publication does not rerun that server test; each generated Slurm script
runs the GPU preflight before fitting.

## 3. Generate A Fresh All-Augmentation Job

Run from the project root in that activated server environment:

```bash
JOB_SCRIPT=$(python - <<'PY'
from pathlib import Path
from uuid import uuid4
import sys

project = Path('/share/maize/ntanduk/plantsegmenter')
sys.path.insert(0, str(project / 'app'))
from root_hpc import export_job

name = 'roots_all_aug_' + uuid4().hex[:8]
kit = project / ('hpc_job_' + name)
export_job(
    kit,
    work=project / 'root_dataset',
    source_root=project / 'root_images',
    remote_root=str(project),
    remote_env='/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu',
    remote_config=str(kit / 'root_train.json'),
    remote_run=str(project / 'root_runs' / name),
    steps=1000, tile=512, batch=2,
    preview_every=100, preview_count=3,
    connectivity_weight=0.2,
    augmentations={
        'horizontal_flip': True, 'vertical_flip': True,
        'quarter_turns': True, 'brightness_contrast': True,
        'zoom': True, 'zoom_min': 0.9, 'zoom_max': 1.1,
        'zoom_probability': 0.5,
        'width': True, 'width_pixels': 1,
        'width_probability': 0.25, 'width_direction': 'both',
    },
)
print(kit / 'train_roots.slurm')
PY
) && sbatch "$JOB_SCRIPT"
```

Each invocation uses a unique job-kit and run directory, so earlier pilots are
not overwritten. `remote_config` makes the Slurm script read this kit's JSON,
not a stale `hpc_job/root_train.json`. Both `hpc_job_*/` and `root_runs/` are
ignored. No environment or model weights are committed.

Defaults: one `gpu:rtx_6000_pro:1` in `gpu_partners` / `short_gpu`, eight CPUs,
96 GB RAM and a **01:55:00** wall limit. Confirm these site resources still
apply. This is a **1,000-step pilot**, not a convergence or runtime guarantee.
The trainer uses allocated logical `cuda:0`, with AMP, validation previews every
100 steps and atomic `best.pth` / `last.pth` checkpoints. Slurm requests a
checkpoint-saving stop before the time limit; abrupt kills can still prevent
a final save. Monitor with `squeue -u "$USER"` and `logs/root_JOBID.out`.

All augmentation **types** are enabled, not all transformations on every crop:
flips have independent 50% chances, quarter-turns include 0 degrees, zoom has a
50% chance and experimental thickness a 25% chance. Some delicate regions or
entire thickness attempts may be protected/skipped. Keep modest defaults rather
than forcing every tiny root to change. Validation and test data are unchanged.

## 4. Check Results Before A Longer Run

The prepared 48-image pilot uses 31 training, 11 validation and 6 test images.
Only approved training-split images are fitted; the native crop sampler creates
many training patches. Do not move held-out images into training just to use
every image. Use fixed validation previews for tuning and independent test data
for final evaluation. Augmentation does not add new biological samples.

Look in the printed job kit's `root_train.json` for the exact run path, then
inspect `status.json`, `metrics.csv`, `preview.png`, `best.pth` and `last.pth`.
For genuine changes in augmentations/data/settings use a new experiment; resume
requires the saved contract to match. Add more carefully labelled, independent
images if predictions expose missing root types, backgrounds or imaging conditions.

Local publication checks verified all 48 approvals, hashes and dimensions.
The server check must pass after transfer too. No GPU training was submitted
on the user's behalf during preparation of these instructions.
