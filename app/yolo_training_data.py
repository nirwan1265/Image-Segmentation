"""Checked instance-mask to YOLO polygon export; source annotations stay untouched."""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image
import yaml

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def _rgb(path):
    with Image.open(path) as image:
        if image.width*image.height > 100_000_000:
            raise ValueError(f'{path.name}: image exceeds the 100-million-pixel limit.')
        return np.asarray(image.convert('RGB'))


def _binary(path, shape):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim == 3 and mask.shape[2] == 4 and not np.all(mask[..., 3] == 255):
        raise ValueError(f'{path.name}: use an opaque binary mask; transparency is ambiguous.')
    if mask.ndim == 3 and mask.shape[2] in (3, 4):
        if not np.array_equal(mask[..., 0], mask[..., 1]) or not np.array_equal(mask[..., 0], mask[..., 2]):
            raise ValueError(f'{path.name}: use a binary instance mask, not a colored overlay.')
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.shape != shape:
        raise ValueError(f'{path.name}: mask/image dimensions differ; do not resize a cropped mask to force alignment.')
    values = set(np.unique(mask).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f'{path.name}: expected a binary 0/1 or 0/255 mask.')
    binary = np.asarray(mask > 0, np.uint8)
    if not binary.any():
        raise ValueError(f'{path.name}: empty instance mask. Use an explicit *_nomask.txt image marker instead.')
    return binary


def _join_parts(parts):
    # Join contours by zero-width bridges; this is an explicit approximation,
    # never multiple object labels for disconnected fragments of one instance.
    polygon = parts[0]
    for part in parts[1:]:
        best = None
        for start in range(0, len(part), 64):
            distances = ((part[start:start+64, None].astype(np.float64)-polygon[None])**2).sum(axis=2)
            flat = int(distances.argmin()); a, b = np.unravel_index(flat, distances.shape)
            candidate = (float(distances[a, b]), start+a, b)
            if best is None or candidate < best:
                best = candidate
        _, j, i = best
        ring = np.concatenate((part[j:], part[:j+1]))
        polygon = np.concatenate((polygon[:i+1], ring, polygon[i:]))
    return polygon


def polygon_label(binary, name, allow_approximation=False):
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        raise ValueError(f'{name}: empty instance mask.')
    parents = hierarchy[0, :, 3]
    parts = [contour.reshape(-1, 2) for contour, parent in zip(contours, parents) if parent < 0]
    holes = int((parents >= 0).sum())
    if (holes or len(parts)>1) and not allow_approximation:
        raise ValueError(f'{name}: {len(parts)} outer components and {holes} holes. YOLO polygon labels '
                         'cannot preserve this topology exactly; clean the annotation or explicitly allow polygon approximation.')
    if any(len(part)<3 or abs(cv2.contourArea(part))<.5 for part in parts):
        raise ValueError(f'{name}: a component is too thin/small to form a valid polygon.')
    polygon = _join_parts(parts)
    h, w = binary.shape
    normalized = polygon.astype(np.float64)/np.array([w, h])
    label = '0 '+' '.join(f'{value:.8f}' for value in normalized.ravel())
    raster = np.zeros_like(binary); cv2.fillPoly(raster, [polygon.astype(np.int32)], 1)
    union = int(np.count_nonzero(raster | binary))
    iou = float(np.count_nonzero(raster & binary)/max(1, union))
    return label, dict(outer_components=len(parts), holes=holes,
                      approximate=bool(holes or len(parts)>1), polygon_mask_iou=iou)


def _source_groups(images_dir):
    manifest = images_dir.parent/'manifest.json'
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text(encoding='utf-8'))
    result = {}
    for entry in data.get('examples', []):
        if entry.get('source_image') and entry.get('image'):
            result[Path(entry['image']).name] = str(entry['source_image'])
    return result


def _pixel_hash(rgb):
    return hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()


def inspect_dataset(images_dir, masks_dir, *, allow_empty=True, allow_approximation=False):
    images_dir, masks_dir = Path(images_dir).resolve(), Path(masks_dir).resolve()
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise ValueError('Pick a dataset with images/ and masks/ directories.')
    sources = _source_groups(images_dir)
    samples, skipped, duplicates = [], [], []
    by_pixels = {}
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        masks = sorted(p for p in masks_dir.glob(path.stem+'_inst*.png')
                       if re.fullmatch(re.escape(path.stem)+r'_inst\d+\.png', p.name))
        negative = (masks_dir/(path.stem+'_nomask.txt')).exists()
        if masks and negative:
            raise ValueError(f'{path.name}: both instance masks and a no-target marker exist. Resolve the conflicting labels.')
        if not masks and not (negative and allow_empty):
            skipped.append(path.name); continue
        rgb = _rgb(path); h, w = rgb.shape[:2]
        pixel_hash = _pixel_hash(rgb)
        labels, mask_hashes, topology = [], [], []
        for mask_path in masks:
            binary = _binary(mask_path, (h, w))
            mask_hash = hashlib.sha256(binary.tobytes()).hexdigest()
            if mask_hash in mask_hashes:
                raise ValueError(f'{path.name}: duplicate instance masks label the same pixels twice.')
            line, info = polygon_label(binary, mask_path.name, allow_approximation)
            labels.append(line); mask_hashes.append(mask_hash); topology.append(info)
        signature = tuple(sorted(mask_hashes))
        if pixel_hash in by_pixels:
            prior = by_pixels[pixel_hash]
            if signature != prior['annotation_signature']:
                raise ValueError(f'{path.name} and {Path(prior["source"]).name}: identical images have different '
                                 'annotation sets. Keep one fully corrected capture with ALL target instances.')
            if sources.get(path.name):
                prior['source_groups'].append(sources[path.name])
            duplicates.append(path.name); continue
        sample = dict(source=str(path), source_group=sources.get(path.name, ''),
                      source_groups=[sources[path.name]] if sources.get(path.name) else [], pixel_hash=pixel_hash,
                      width=w, height=h, labels=labels, topology=topology, annotation_signature=signature,
                      mask_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in masks})
        by_pixels[pixel_hash]=sample; samples.append(sample)
    if not samples:
        raise ValueError('No labeled images found. Add *_instNN.png masks or explicit *_nomask.txt markers.')
    return samples, dict(skipped_unlabeled=skipped, skipped_identical_duplicates=duplicates)


def split_samples(samples, val_fraction=.2, seed=0):
    if not 0 < val_fraction < 1:
        raise ValueError('Validation fraction must be between 0 and 1.')
    # Duplicate captures may link multiple source paths; keep their entire
    # connected source group together rather than leaking derivatives across splits.
    parents = {}
    def root(key):
        parents.setdefault(key,key)
        if parents[key]!=key:parents[key]=root(parents[key])
        return parents[key]
    keys = []
    for sample in samples:
        aliases = sample.get('source_groups') or [sample['source_group'] or sample['pixel_hash']]
        key = root(aliases[0])
        for alias in aliases[1:]:parents[root(alias)] = root(key)
        keys.append(aliases[0])
    groups = {}
    for index, sample in enumerate(samples):
        key = root(keys[index])
        groups.setdefault(key, []).append(index)
    positives = sorted(key for key, indices in groups.items() if any(samples[i]['labels'] for i in indices))
    if len(positives)<2:
        raise ValueError('YOLO needs at least two distinct positive source-image groups: one for training and one for validation.')
    randomizer = random.Random(seed); randomizer.shuffle(positives)
    count = max(1, min(len(groups)-1, round(len(groups)*val_fraction)))
    validation = {positives[0]}; training = {positives[1]}
    remaining = sorted(set(groups)-validation-training); randomizer.shuffle(remaining)
    validation.update(remaining[:count-1]); training.update(remaining[count-1:])
    return {index:('val' if key in validation else 'train') for key, indices in groups.items() for index in indices}


def export_dataset(images_dir, masks_dir, destination, *, class_name='target', val_fraction=.2, seed=0,
                   allow_empty=True, allow_approximation=False):
    class_name = str(class_name).strip()
    if not class_name or len(class_name)>100 or any(ord(char)<32 for char in class_name):
        raise ValueError('Enter a class name (1-100 printable characters), e.g. leaf or lesion.')
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('Use a new dataset export directory; existing exports are never overwritten.')
    for source in (Path(images_dir).resolve(), Path(masks_dir).resolve()):
        if destination==source or source in destination.parents or destination in source.parents:
            raise ValueError('Choose an export location outside the source image/mask directories.')
    samples, report = inspect_dataset(images_dir, masks_dir, allow_empty=allow_empty,
                                      allow_approximation=allow_approximation)
    split = split_samples(samples, val_fraction, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix='.yolo-dataset-'))
    try:
        records = []
        for index, sample in enumerate(samples):
            subset = split[index]; stem=f'image_{index+1:06d}'
            image_path=staging/'images'/subset/(stem+'.png'); image_path.parent.mkdir(parents=True,exist_ok=True)
            label_path=staging/'labels'/subset/(stem+'.txt'); label_path.parent.mkdir(parents=True,exist_ok=True)
            rgb = _rgb(sample['source'])
            if _pixel_hash(rgb)!=sample['pixel_hash']:
                raise ValueError('A source image changed during export. Retry after editing finishes.')
            for name, expected in sample['mask_files'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
                    raise ValueError('A source mask changed during export. Retry after editing finishes.')
            Image.fromarray(rgb).save(image_path)
            label_path.write_text('\n'.join(sample['labels'])+('\n' if sample['labels'] else ''),encoding='utf-8')
            records.append(dict(source_image=sample['source'], source_group=sample['source_group'] or sample['pixel_hash'],
                split=subset, image=image_path.relative_to(staging).as_posix(),
                label=label_path.relative_to(staging).as_posix(), instances=len(sample['labels']),topology=sample['topology']))
        config=dict(path=str(destination), train='images/train', val='images/val', names={0:class_name})
        (staging/'dataset.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        report.update(class_name=class_name, seed=seed, val_fraction=val_fraction, images=records,
                      train_images=sum(item['split']=='train' for item in records),
                      val_images=sum(item['split']=='val' for item in records),
                      approximated_instances=sum(info['approximate'] for item in records for info in item['topology']))
        (staging/'conversion_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        os.rename(staging,destination)
        return report
    finally:
        if staging.exists():shutil.rmtree(staging)
