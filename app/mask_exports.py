"""One lossless paired-mask/crop exporter for individual and folder results."""

import csv
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image

from export_names import image_name, segment_name, unused_directory, label_columns, csv_row
from phenotype_measurements import mask_2d

MODEL_COLUMNS = ['model_source', 'class_id', 'class_name', 'confidence', 'model_weights',
                 'geometry_source', 'predicted_mask_png', 'segment_label', 'text_label_json',
                 'unfolded_image_png', 'unfolded_image_bbox', 'unfolding_json']
MANIFEST_COLUMNS = ['file', 'segment_id', 'segment_idx', 'mask_idx', 'mask_png', 'mask_crop_png',
                    'crop_png', 'area_px2', 'bbox', 'crop_bbox', 'crop_padding_px'] + MODEL_COLUMNS


@dataclass(frozen=True)
class ExportOptions:
    padding: int = 8
    erode: int = 0
    feather: int = 0
    close: int = 0

    def validate(self):
        if any(type(v) is not int or v < 0 for v in (self.padding, self.erode, self.feather, self.close)):
            raise ValueError('Crop padding and visual cleanup must be non-negative integers.')
        if self.padding > 1024:
            raise ValueError('Crop padding must be between 0 and 1024 pixels.')
        return self


def identity(record):
    meta = record.get('meta') or {}
    estimated = bool(meta.get('predicted') or meta.get('extended_bool') is not None
                     or meta.get('unfolded_image') is not None
                     or meta.get('geometry_source') == 'estimated_or_completed')
    return dict(model_source=meta.get('source', ''), class_id=meta.get('class_id', ''),
                class_name=meta.get('class_name', ''), confidence=meta.get('confidence', ''),
                model_weights=meta.get('model', ''),
                geometry_source='estimated_or_completed' if estimated else 'segmented_observation')


def bounds(mask, padding):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('Cannot export an empty mask record. Zero-detection images may have an empty mask list.')
    x, y, right, bottom = int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1
    left_pad, top_pad = max(0, x-padding), max(0, y-padding)
    right_pad, bottom_pad = min(mask.shape[1], right+padding), min(mask.shape[0], bottom+padding)
    return [x, y, right-x, bottom-y], [left_pad, top_pad, right_pad-left_pad, bottom_pad-top_pad]


def _image(array, path):
    Image.fromarray(array).save(path, format='PNG')


def visual_rgb(rgb, record):
    """Composite stored unfolded texture for display/export, not measurements."""
    meta=record.get('meta') or {}; patch=meta.get('unfolded_image')
    if patch is None: return rgb
    bbox=meta.get('unfolded_bbox') or record['bbox']; x,y,w,h=map(int,bbox)
    patch=np.asarray(patch)
    if (patch.shape!=(h,w,3) or patch.dtype!=np.uint8 or x<0 or y<0 or
            x+w>rgb.shape[1] or y+h>rgb.shape[0]):
        raise ValueError('Unfolded texture must align to its stored original-canvas bbox; do not resize it.')
    result=rgb.copy(); mask=mask_2d(record['segmentation'])[y:y+h,x:x+w]
    result[y:y+h,x:x+w][mask]=patch[mask]
    return result


def write_records(sr, source, indices, directory, options=ExportOptions(), crop_dir=None):
    options.validate()
    directory = Path(directory).resolve()
    crop_dir = Path(crop_dir).resolve() if crop_dir else directory
    rgb = np.asarray(sr.img_color)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Mask export requires the original uint8 RGB analysis image.')
    indices = list(indices)
    if len(indices) != len(set(indices)) or any(type(i) is not int or not 0 <= i < len(sr.masks) for i in indices):
        raise ValueError('Invalid or duplicate mask indices.')
    prepared = []
    for index in indices:
        record = sr.masks[index]
        binary = mask_2d(record['segmentation'])
        if binary.shape != rgb.shape[:2]:
            raise ValueError(f'Region {index}: image/mask mismatch; refusing to resize or misalign masks.')
        bbox, crop_bbox = bounds(binary, options.padding)
        extension = (record.get('meta') or {}).get('extended_bool')
        if extension is not None:
            extension = mask_2d(extension)
            if extension.shape != binary.shape:
                raise ValueError(f'Region {index}: predicted-pixel mask is not aligned.')
        prepared.append((index, record, binary, bbox, crop_bbox, extension))
    directory.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)
    source = getattr(sr, 'source_name', None) or source
    rows = []
    for index, record, binary, bbox, crop_bbox, extension in prepared:
        name = segment_name(source, index, record)
        full_path = directory / f'{name}.mask.png'
        mask_crop_path = directory / f'{name}.mask.crop.png'
        crop_path = crop_dir / f'{name}.crop.png'
        x, y, w, h = crop_bbox
        _image(binary.astype(np.uint8)*255, full_path)
        _image(binary[y:y+h, x:x+w].astype(np.uint8)*255, mask_crop_path)
        visual = binary.astype(np.uint8)
        if options.close:
            visual = cv2.morphologyEx(visual, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=options.close)
        alpha = visual[y:y+h, x:x+w]
        if options.erode:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*options.erode+1,)*2)
            alpha = cv2.erode(alpha, kernel)
        if options.feather:
            distance = cv2.distanceTransform(alpha, cv2.DIST_L2, 3)
            alpha = (np.clip(distance/options.feather, 0, 1)*255).astype(np.uint8)
        else:
            alpha = alpha*255
        display=visual_rgb(rgb,record)
        _image(np.dstack((display[y:y+h, x:x+w], alpha)), crop_path)
        meta=record.get('meta') or {}; unfolded_path=''; unfolded_bbox=[]
        if meta.get('unfolded_image') is not None:
            unfolded_path=str(directory/f'{name}.unfolded.png')
            unfolded_bbox=list(meta.get('unfolded_bbox') or bbox)
            _image(meta['unfolded_image'],unfolded_path)
        predicted_path = ''
        if extension is not None:
            predicted_path = str(directory / f'{name}.predicted.png')
            _image(extension.astype(np.uint8)*255, predicted_path)
        rows.append(dict(file=image_name(source), segment_id=name, segment_idx=index, mask_idx=index+1,
                         mask_png=str(full_path), mask_crop_png=str(mask_crop_path), crop_png=str(crop_path),
                         area_px2=int(binary.sum()), bbox=bbox, crop_bbox=crop_bbox,
                         crop_padding_px=options.padding, predicted_mask_png=predicted_path,
                         unfolded_image_png=unfolded_path,unfolded_image_bbox=unfolded_bbox,
                         unfolding_json=json.dumps(meta['unfolding'],allow_nan=False) if meta.get('unfolding') else '',
                         **identity(record), **label_columns(record)))
    return rows


def _relative(path, directory):
    path = Path(path)
    if not path.is_absolute():
        path = path.resolve() if path.exists() else directory/path
    return Path(os.path.relpath(path, directory)).as_posix()


def write_bundle(directory, rows, name, sr, source=''):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / f'{name}.image.png'
    _image(sr.img_color, image_path)
    segmented = None
    if sr.img_seg is not None:
        if sr.img_seg.shape != sr.img_color.shape or sr.img_seg.dtype != np.uint8:
            raise ValueError('Segmented preview must use the same RGB canvas as the source image.')
        segmented = directory / f'{name}.segmented.png'
        _image(sr.img_seg, segmented)
    masks = []
    for row in rows:
        item = {key: row.get(key) for key in ('segment_id', 'segment_idx', 'mask_idx', 'area_px2', 'bbox',
                                              'crop_bbox', 'crop_padding_px', 'unfolded_image_bbox')}
        for key in ('mask_png', 'mask_crop_png', 'crop_png', 'predicted_mask_png', 'unfolded_image_png'):
            item[key] = _relative(row[key], directory) if row.get(key) else ''
        item['meta'] = {key: row.get(column) for key, column in (
            ('source', 'model_source'), ('class_id', 'class_id'), ('class_name', 'class_name'),
            ('confidence', 'confidence'), ('model', 'model_weights'), ('geometry_source', 'geometry_source'))
            if row.get(column) is not None and row.get(column) != ''}
        if row.get('text_label_json'):
            item['meta']['text_label'] = json.loads(row['text_label_json'])
        if row.get('unfolding_json'): item['meta']['unfolding']=json.loads(row['unfolding_json'])
        masks.append(item)
    path = directory / f'{name}.mask_bundle.json'
    logical_source = getattr(sr, 'source_name', None) or source
    data = dict(version=2, source_image=str(source or ''), source_name=Path(logical_source).name if logical_source else '',
                image_png=image_path.name, segmented_png=segmented.name if segmented else '',
                rotate_applied=bool(sr.rotate_applied), image_width=sr.img_color.shape[1],
                image_height=sr.img_color.shape[0], masks=masks)
    if getattr(sr, 'text_review', None) is not None:
        data['text_review'] = sr.text_review
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    return path


def write_manifest(path, rows, directory):
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            data = dict(row)
            for key in ('mask_png', 'mask_crop_png', 'crop_png', 'predicted_mask_png', 'unfolded_image_png'):
                data[key] = _relative(row[key], Path(directory).resolve()) if row.get(key) else ''
            writer.writerow(csv_row(data))


def write_package(root, source, sr, indices=None, options=ExportOptions(), folder_name=None, phenotype_rows=None,
                  annotation_labels=None, annotation_scale=None, resume_proof=None):
    """Publish a complete image folder only after every file has been written."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    logical_source = getattr(sr, 'source_name', None) or source
    destination = unused_directory(root, folder_name or image_name(logical_source))
    if destination.parent != root:
        raise ValueError('Image folder names cannot contain directory traversal.')
    staging = Path(tempfile.mkdtemp(dir=root, prefix='.mask-export-'))
    try:
        name = image_name(logical_source)
        rows = write_records(sr, source, list(range(len(sr.masks))) if indices is None else indices, staging, options)
        write_manifest(staging / 'mask_manifest.csv', rows, staging)
        bundle = write_bundle(staging, rows, name, sr, source)
        if phenotype_rows is not None:
            from batch_phenotypes import csv_name, write_image_csv
            errors = write_image_csv(staging/csv_name(logical_source), phenotype_rows, rows, destination.name)
            data = json.loads(bundle.read_text(encoding='utf-8'))
            data.update(phenotypes_csv=csv_name(logical_source), phenotype_rows=len(phenotype_rows), measurement_errors=errors)
            bundle.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
        if annotation_labels is not None:
            info = _write_annotation(staging, name, sr, [row['segment_idx'] for row in rows],
                                     bool(annotation_labels), annotation_scale, phenotype_rows)
            data = json.loads(bundle.read_text(encoding='utf-8'))
            data.update(info)
            bundle.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
        if resume_proof is not None:
            from batch_resume import seal
            seal(bundle, resume_proof)
        os.rename(staging, destination)
        for row in rows:
            for key in ('mask_png', 'mask_crop_png', 'crop_png', 'predicted_mask_png', 'unfolded_image_png'):
                if row.get(key):
                    row[key] = str(destination / Path(row[key]).relative_to(staging))
        return destination, destination/bundle.name, rows
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _write_annotation(directory, name, sr, indices, labels, scale, phenotype_rows):
    """A failed presentation image must not discard valid scientific exports."""
    path = directory/f'{name}_annotated.png'
    errors = [row['segment_idx'] for row in (phenotype_rows or []) if row.get('qc_flags') == 'measurement_error']
    info = dict(annotated_png='', annotation_error='', annotation_labels=labels,
                annotation_scale_px_per_mm=scale, annotation_scope='all_exported_regions',
                annotation_qc_error_regions=errors)
    try:
        from measurement_overlay import build_annotations, save_annotated
        annotations = build_annotations(sr.img_color.shape, sr.masks, scale, indices=indices)
        annotations = [replace(item, lines=(item.lines[0], 'CSV measurement error; review QC.'))
                       if item.index in errors else item for item in annotations]
        display=sr.img_color
        for index in indices: display=visual_rgb(display,sr.masks[index])
        width, height = save_annotated(path, display, annotations, labels, scale)
        info.update(annotated_png=path.name, annotation_width=width, annotation_height=height)
    except Exception as exc:
        if path.exists():
            path.unlink()
        info['annotation_error'] = f'{type(exc).__name__}: {exc}'
    return info


def parse_bbox(value):
    if isinstance(value, str):
        import re
        value = re.split(r'[,\s]+', value.strip(' []()'))
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        return [int(v) for v in value]
    except (ValueError, TypeError):
        return None


def read_mask(item, directory, shape=None):
    """Load full masks, or place cropped masks using explicit crop coordinates."""
    paths = [Path(item[key]) for key in ('mask_png', 'mask', 'mask_crop_png') if item.get(key)]
    candidates = []
    for path in paths:
        candidates += [path] if path.is_absolute() else [Path(directory)/path, Path(directory).parent/path]
    path = next((path for path in candidates if path.is_file()), None)
    if path is None:
        raise FileNotFoundError('No mask file found for ' + str(item.get('segment_id', 'region')))
    with Image.open(path) as file:
        mask = np.asarray(file.convert('L')) > 0
    if shape is None or mask.shape == tuple(shape[:2]):
        return mask, path
    bbox = parse_bbox(item.get('crop_bbox')) or parse_bbox(item.get('bbox'))
    if bbox is None:
        raise ValueError('Cropped mask needs crop_bbox coordinates to reconstruct the original canvas.')
    x, y, w, h = bbox
    if (mask.shape != (h, w) or x < 0 or y < 0 or w <= 0 or h <= 0
            or x+w > shape[1] or y+h > shape[0]):
        raise ValueError('Cropped mask dimensions/bounds do not match the reference image.')
    full = np.zeros(shape[:2], bool)
    full[y:y+h, x:x+w] = mask
    return full, path


def manifest_source_name(path):
    path = Path(path)
    if path.suffix.lower() == '.json':
        info = json.loads(path.read_text(encoding='utf-8'))
        return info.get('source_name') or Path(info.get('source_image') or '').name or None
    with path.open(newline='', encoding='utf-8') as stream:
        first = next(csv.DictReader(stream), {})
    name = first.get('file')
    companion = path.parent/f'{name}.mask_bundle.json' if name else None
    return manifest_source_name(companion) if companion and companion.exists() else (name+'.png' if name else None)
