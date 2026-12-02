"""Install the Git-tracked UNREVIEWED starter into ignored working directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))

from PIL import Image

from root_dataset import atomic_json, child, digest, load_manifest
from root_hpc import DEFAULT_ENV, write_job_template


def install_pilot(project, *, source_root=None, starter=None, env_prefix=DEFAULT_ENV):
    project = Path(project).resolve()
    source = Path(source_root).resolve() if source_root else project/'root_images'
    starter = Path(starter).resolve() if starter else project/'examples/root_pilot'
    work, jobs = project/'root_dataset', project/'hpc_job'
    if not (project/'app/root_trainer.py').is_file():
        raise ValueError('Run from the updated plantsegmenter Git checkout, or specify --project.')
    # Never replace reviewed masks, user configs, or an existing partial workspace.
    for target in (work, jobs):
        if target.exists():
            raise ValueError(f'{target} already exists. Nothing overwritten. Keep your corrections/job settings.')
    data = load_manifest(starter)
    if not data['entries']:
        raise ValueError('The starter manifest has no images.')
    if not (starter/'NOTICE.md').is_file():
        raise ValueError('Starter attribution NOTICE.md is missing.')
    for e in data['entries']:
        if e['review'] != 'unreviewed' or e.get('image_sha256') or e.get('mask_sha256'):
            raise ValueError('Starter labels must be explicitly unreviewed, without approval hashes.')
        image, mask = child(source, e['image']), child(starter, e['mask'])
        for path, key in ((image, 'proposal_image_sha256'), (mask, 'proposal_mask_sha256')):
            if not path.is_file():
                raise ValueError(f'Missing source image or starter mask: {path}')
            if not e.get(key) or digest(path) != e[key]:
                raise ValueError(f'Content does not match the published starter: {path}')
            with Image.open(path) as im:
                if im.size != (e['width'], e['height']):
                    raise ValueError(f'Starter/source dimensions differ: {path}')
    data['source_root'] = str(source)
    data['label_note'] = 'UNREVIEWED threshold proposals. Inspect/correct each label in the app before training.'
    # Validate and stage both directories before installing either. No Slurm,
    # network, pip/Conda, or approval operations are performed by this installer.
    with tempfile.TemporaryDirectory(prefix='.root-pilot-', dir=project) as temp:
        staging = Path(temp)
        labels = staging/'root_dataset'; labels.mkdir()
        for e in data['entries']:
            target = child(labels, e['mask']); target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(child(starter, e['mask']), target)
        shutil.copyfile(starter/'NOTICE.md', labels/'NOTICE.md')
        atomic_json(labels/'manifest.json', data)
        write_job_template(staging/'hpc_job', remote_root=str(project),
                           remote_source=str(source), remote_env=env_prefix)
        labels.rename(work)
        (staging/'hpc_job').rename(jobs)
    return dict(work=str(work), jobs=str(jobs), labels=len(data['entries']),
                approved=0, submitted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--source-root')
    parser.add_argument('--starter')
    parser.add_argument('--env-prefix', default=DEFAULT_ENV)
    args = vars(parser.parse_args())
    try:
        result = install_pilot(**args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f'Root starter: {exc}\n')
    print(json.dumps(result, indent=2))
    print('Created root_dataset/manifest.json, hpc_job/root_train.json and hpc_job/train_roots.slurm.')
    print('All labels are UNREVIEWED. Review in Model training > Roots / HPC before training.')
    print('No GPU job was submitted. No environment was installed or changed.')


if __name__ == '__main__':
    main()
