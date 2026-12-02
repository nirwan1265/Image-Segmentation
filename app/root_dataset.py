"""Portable, explicitly reviewed root labels. No neural-network/GUI imports."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image


SCHEMA = 'plant-segmenter-roots-v1'
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def child(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if p == root or root not in p.parents:
        raise ValueError(f'Path must remain inside {root}: {relative}')
    return p


def collection_and_group(relative):
    """Conservative grouping for these public scans; user must verify plant IDs."""
    p = Path(relative)
    collection = '/'.join(p.parts[:-1]) or 'images'
    stem = p.stem
    if 'RootCrowns' in collection:
        sample = stem.split('_')[1] if stem.startswith('I_') else stem.split('_')[0]
    elif 'maize' in collection.lower():
        sample = stem.split('-')[0]
    elif 'trees' in collection.lower():
        sample = re.sub(r'\d.*$', '', stem) or stem
    else:
        sample = re.split(r'_R|_', stem)[0]
    return collection, collection + ':' + sample


def grouped_splits(entries, seed=0):
    """Split before tiling, keeping related views/scans together."""
    by_collection = defaultdict(set)
    for e in entries:
        by_collection[e['collection']].add(e['group'])
    result = {}
    for collection in sorted(by_collection):
        groups = sorted(by_collection[collection])
        random.Random(f'{seed}:{collection}').shuffle(groups)
        n = len(groups)
        nv = max(1, round(n * .15)) if n >= 3 else 0
        nt = max(1, round(n * .15)) if n >= 3 else 0
        for i, group in enumerate(groups):
            result[group] = 'test' if i < nt else 'val' if i < nt + nv else 'train'
    return result


def load_manifest(work):
    p = Path(work)
    if p.is_dir():
        p = p / 'manifest.json'
    data = json.loads(p.read_text())
    if data.get('schema') != SCHEMA or not isinstance(data.get('entries'), list):
        raise ValueError('Not a root training manifest.')
    ids = [e['id'] for e in data['entries']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate entry IDs in root manifest.')
    for e in data['entries']:
        child(p.parent, e['mask'])
        child(Path(data['source_root']), e['image'])
        if e['split'] not in ('train', 'val', 'test'):
            raise ValueError('Splits must be train, val or test.')
    split_groups = defaultdict(set)
    for e in data['entries']:
        split_groups[e['group']].add(e['split'])
    if any(len(s) > 1 for s in split_groups.values()):
        raise ValueError('Related groups cross dataset splits. Correct the manifest first.')
    return data


def entry_paths(work, data, entry, source_root=None):
    return (child(source_root or data['source_root'], entry['image']),
            child(work, entry['mask']))


def prepare_dataset(source, work, *, limit=48, threshold=205, seed=0, progress=None):
    source, work = Path(source).resolve(), Path(work).resolve()
    if not source.is_dir():
        raise ValueError('Choose an existing root image directory.')
    if work == source or source in work.parents or work in source.parents:
        raise ValueError('Keep the label workspace separate from the original images.')
    if work.exists() and any(work.iterdir()):
        raise ValueError('Choose a new, empty label workspace; existing work is never overwritten.')
    if not 0 <= threshold <= 255 or limit < 3 or seed < 0:
        raise ValueError('Use threshold 0-255, pilot size >= 3, and seed >= 0.')
    by = defaultdict(list)
    for p in sorted(source.rglob('*')):
        if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith('.'):
            relative = p.relative_to(source).as_posix()
            collection, group = collection_and_group(relative)
            by[collection].append(dict(image=relative, collection=collection, group=group))
    # Prefer distinct groups before adding repeated views. Balance collections.
    for key, entries in by.items():
        rng = random.Random(f'{seed}:{key}')
        rng.shuffle(entries)
        group_sizes = Counter(e['group'] for e in entries)
        entries.sort(key=lambda e: group_sizes[e['group']])
        unique, repeated, seen = [], [], set()
        for e in entries:
            (repeated if e['group'] in seen else unique).append(e)
            seen.add(e['group'])
        by[key] = unique + repeated
    selected = []
    while len(selected) < limit:
        changed = False
        for key in sorted(by):
            if by[key] and len(selected) < limit:
                selected.append(by[key].pop(0)); changed = True
        if not changed:
            break
    if len(selected) < 3:
        raise ValueError('At least three images are needed.')
    splits = grouped_splits(selected, seed)
    work.mkdir(parents=True, exist_ok=True)
    (work / 'masks').mkdir()
    data = dict(schema=SCHEMA, source_root=str(source), seed=seed,
                grouping_note='Heuristic groups; verify plant/repeated-view IDs before training.',
                label_note='Threshold proposals are NOT ground truth. Explicit review is required.',
                entries=[])
    for i, e in enumerate(selected):
        image = child(source, e['image'])
        eid = hashlib.sha256(e['image'].encode()).hexdigest()[:20]
        with Image.open(image) as im:
            size = im.size
            # Convert palette images to intensities, never threshold palette indexes.
            gray = np.asarray(im.convert('L'))
            mask = (gray < threshold).astype(np.uint8) * 255
            dpi = im.info.get('dpi')
        mp = work / 'masks' / f'{eid}.png'
        Image.fromarray(mask).save(mp)
        e.update(id=eid, mask=f'masks/{eid}.png', width=size[0], height=size[1],
                 split=splits[e['group']], review='unreviewed', threshold=threshold,
                 header_dpi=[float(x) for x in dpi] if dpi else None,
                 image_sha256='', mask_sha256='')
        data['entries'].append(e)
        atomic_json(work / 'manifest.json', data)
        if progress:
            progress(f'Proposed label {i+1}/{len(selected)}: {e["image"]}')
    return data


def save_review(work, entry_id, *, mask=None, approved=True, source_root=None):
    work = Path(work)
    data = load_manifest(work)
    e = next(e for e in data['entries'] if e['id'] == entry_id)
    image, mp = entry_paths(work, data, e, source_root)
    with Image.open(image) as im:
        size = im.size
    if size != (e['width'], e['height']):
        raise ValueError('Source image dimensions changed; regenerate/review its label.')
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (size[1], size[0]):
            raise ValueError('Corrected mask must exactly match source dimensions. No resizing.')
        tmp = mp.with_suffix('.tmp.png')
        Image.fromarray((mask > 0).astype(np.uint8) * 255).save(tmp)
        tmp.replace(mp)
    with Image.open(mp) as im:
        if im.size != size or im.mode not in ('1', 'L'):
            raise ValueError('Mask must be a same-size binary grayscale image.')
        values = np.unique(np.asarray(im))
        if not set(values.tolist()) <= {0, 1, 255, False, True}:
            raise ValueError('Mask must contain only binary foreground/background values.')
    e['review'] = 'approved' if approved else 'rejected'
    e['image_sha256'], e['mask_sha256'] = digest(image), digest(mp)
    atomic_json(work / 'manifest.json', data)
    return data


def reviewed_entries(work, *, source_root=None, require_test=True):
    data = load_manifest(work)
    approved = [e for e in data['entries'] if e['review'] == 'approved']
    for e in approved:
        image, mask = entry_paths(work, data, e, source_root)
        if not e.get('image_sha256') or digest(image) != e['image_sha256']:
            raise ValueError(f'Source changed after review: {e["image"]}')
        if not e.get('mask_sha256') or digest(mask) != e['mask_sha256']:
            raise ValueError(f'Mask changed after review: {e["image"]}. Review again.')
        for p in (image, mask):
            with Image.open(p) as im:
                if im.size != (e['width'], e['height']):
                    raise ValueError(f'Dimension mismatch: {p}')
    counts = Counter(e['split'] for e in approved)
    required = ('train', 'val', 'test') if require_test else ('train', 'val')
    if any(not counts[s] for s in required):
        raise ValueError('Approve independent images in every split first: ' + str(dict(counts)))
    return data, approved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--source', required=True); prep.add_argument('--work', required=True)
    prep.add_argument('--limit', type=int, default=48); prep.add_argument('--threshold', type=int, default=205)
    prep.add_argument('--seed', type=int, default=0)
    check = commands.add_parser('check')
    check.add_argument('--work', required=True); check.add_argument('--source-root')
    args = vars(parser.parse_args()); command = args.pop('command')
    if command == 'prepare':
        data = prepare_dataset(**args, progress=print)
        print(f'{len(data["entries"])} UNREVIEWED labels prepared. Review in the app before training.')
    else:
        _, entries = reviewed_entries(**args)
        print('Verified reviewed labels:', dict(Counter(e['split'] for e in entries)))


if __name__ == '__main__':
    main()
