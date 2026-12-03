"""Generate explicit Slurm jobs; never connect, install, or submit implicitly."""

import json
from pathlib import Path, PurePosixPath
import re
import shlex

from root_dataset import atomic_json, reviewed_entries
from training_augmentation import as_dict as augmentation_dict


DEFAULT_REMOTE = '/share/maize/ntanduk/plantsegmenter'
DEFAULT_ENV = '/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu'


def export_job(destination, *, work, source_root=None, **options):
    """App export remains gated by reviewed labels, including content hashes."""
    reviewed_entries(work, source_root=source_root)
    return write_job_template(destination, **options)


def write_job_template(destination, *, remote_root=DEFAULT_REMOTE,
               remote_env=DEFAULT_ENV,
               remote_source=None, remote_work=None, remote_run=None, remote_config=None,
               partition='gpu_partners', qos='short_gpu', gres='gpu:rtx_6000_pro:1',
               time_limit='01:55:00', steps=1000, tile=512, batch=2, lr=.0001,
               preview_every=100, preview_count=3, connectivity_weight=.2,
               arch='unet_resnet34', seed=0, resume=False, augmentations=None):
    """Write files only. The Slurm preflight/trainer still require reviewed labels.

    Used by the starter installer before review; it never starts a process or
    marks labels approved. The app's export_job verifies labels before calling.
    """
    for value in (remote_root, remote_env, remote_source, remote_work, remote_run, remote_config):
        if value is not None and (not str(value).startswith('/') or
                not re.fullmatch(r'/[A-Za-z0-9_./-]+', str(value)) or '..' in PurePosixPath(value).parts):
            raise ValueError('Server paths must be absolute Linux paths without spaces or shell syntax.')
    for value in (partition, qos, gres):
        if not re.fullmatch(r'[A-Za-z0-9_:.,-]+', value):
            raise ValueError('Invalid Slurm partition/QOS/GRES.')
    if not re.fullmatch(r'(?:\d+-)?\d{1,3}:[0-5]\d:[0-5]\d', time_limit):
        raise ValueError('Use a Slurm time such as 01:55:00.')
    if steps < 1 or tile < 64 or tile > 2048 or tile % 32 or batch < 1 or preview_every < 1 or not 1 <= preview_count <= 12:
        raise ValueError('Invalid training dimensions or preview interval/count.')
    if not 0 < lr < 1 or not 0 <= connectivity_weight <= 1 or seed < 0:
        raise ValueError('Invalid learning rate, connectivity weight, or seed.')
    if arch not in ('unet_resnet34', 'unet_small'):
        raise ValueError('Choose a supported root architecture.')
    selected_augmentations = augmentation_dict(augmentations)
    root = str(remote_root).rstrip('/')
    if root == '': raise ValueError('Do not use the filesystem root as the server project.')
    remote_config = str(remote_config or root+'/hpc_job/root_train.json')
    if PurePosixPath(remote_config).name != 'root_train.json':
        raise ValueError('Remote config filename must be root_train.json; its job-kit directory may vary.')
    config = dict(work=remote_work or root+'/root_dataset', source_root=remote_source or root+'/root_images',
                  run_dir=remote_run or root+'/root_runs/pilot', steps=steps, tile=tile, batch=batch,
                  lr=lr, preview_every=preview_every, preview_count=preview_count,
                  connectivity_weight=connectivity_weight, arch=arch, seed=seed,
                  device='cuda:0', amp=True, resume=bool(resume), environment_prefix=str(remote_env),
                  augmentations=selected_augmentations)
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Choose a new empty job-kit folder.')
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination/'root_train.json', config)
    directives = f'''#!/bin/bash
#SBATCH --job-name=plant-root-pilot
#SBATCH --output={root}/logs/root_%j.out
#SBATCH --error={root}/logs/root_%j.err
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH --gres={gres}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time={time_limit}
#SBATCH --signal=USR1@120
'''
    body = f'''
set -euo pipefail
PROJECT={shlex.quote(root)}
ENV_PREFIX="${{PLANTSEG_ENV:-{remote_env}}}"
PY="${{PLANTSEG_PY:-$ENV_PREFIX/bin/python}}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-8}}" MPLBACKEND=Agg
export HF_HOME="$PROJECT/cache/huggingface" TORCH_HOME="$PROJECT/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$PROJECT"
test -x "$PY" || {{ echo "Create the separate plant-segmenter environment first." >&2; exit 2; }}
test -n "${{SLURM_JOB_ID:-}}" || {{ echo "Submit with sbatch, not bash on a login node." >&2; exit 2; }}
"$PY" hpc/check_root_gpu.py
"$PY" app/root_dataset.py check --work {shlex.quote(config['work'])} --source-root {shlex.quote(config['source_root'])}
# Slurm signals the srun step; the trainer saves last.pth between steps.
srun --kill-on-bad-exit=1 "$PY" -u app/root_trainer.py --config {shlex.quote(remote_config)}
'''
    (destination/'train_roots.slurm').write_text(directives+body)
    setup_source = Path(__file__).resolve().parents[1]/'hpc'
    for name in ('setup_root_env.sh', 'check_root_gpu.py'):
        (destination/name).write_text((setup_source/name).read_text())
    (destination/'README.txt').write_text(
        'ROOT GPU JOB FILES - review preflight is mandatory before training\n\n'
        f'1. Copy current app/, hpc/, requirements-root-hpc.txt and environment-root-hpc.yml to {root}.\n'
        f'2. Copy original root_images/ to {config["source_root"]}.\n'
        f'3. Copy the reviewed label workspace (manifest.json + masks/) to {config["work"]}.\n'
        f'4. Copy this kit to {PurePosixPath(remote_config).parent} (config: {remote_config}).\n'
        f'5. On the setup/login node: cd {root}; mkdir -p logs\n'
        f'   First installation only: conda env create -p {remote_env} -f environment-root-hpc.yml\n'
        '   If the environment already exists, skip creation and activate it.\n'
        f'   Activate: conda activate {remote_env}\n'
        f'6. Submit: sbatch {PurePosixPath(remote_config).parent}/train_roots.slurm\n'
        f'7. Results: {config["run_dir"]}. Copy back best.pth, preview.png, status.json, metrics.csv.\n'
        '8. Open Model training > One foreground mask per image > Evaluate & Use for results.\n'
        '   Training-only augmentation selections are saved in root_train.json and the resume contract.\n\n'
        'No job was submitted by exporting this kit. No environment was modified.\n'
        'Confirm partition/QOS/GRES and GPU driver using the GPU probe first.\n'
        'Do not run training or install into BioDesignGPT/base. No SAM2/YOLO weights needed.\n')
    return config
