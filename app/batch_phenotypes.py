"""Canonical per-region phenotype rows and atomic, streaming batch CSVs."""

import csv
import os
from pathlib import Path
import tempfile

import phenotype_measurements as pm
from export_names import image_name, segment_name, label_columns, csv_row

COMBINED_NAME = 'phenotypes_combined.csv'
BASE_COLUMNS = ['FileName', 'source_image', 'source_name', 'image_folder', 'segment_idx',
                'segment_id', 'Segment', 'mask_png', 'mask_crop_png', 'crop_png',
                'model_source', 'class_id', 'class_name', 'confidence', 'model_weights',
                'measurement_version', 'scale_px_per_mm', 'geometry_source', 'qc_flags', 'measurement_error']


def measure_image(sr, filename, flags, scale=None):
    """Match live traits; a measurement error keeps its row, not fake numbers."""
    scale = pm.validate_scale(scale)
    logical = getattr(sr, 'source_name', None) or filename
    rows = []
    for index, record in enumerate(sr.masks):
        try:
            row = pm.measure_record(sr.img_color, record, index, filename, flags, scale)
        except Exception as exc:
            meta = record.get('meta') or {}
            row = dict(source_image=str(filename), segment_idx=index, measurement_version=pm.VERSION,
                       scale_px_per_mm=scale, model_source=meta.get('source', ''),
                       class_id=meta.get('class_id', ''), class_name=meta.get('class_name', ''),
                       confidence=meta.get('confidence', ''), model_weights=meta.get('model', ''),
                       qc_flags='measurement_error', measurement_error=str(exc))
        row.update(FileName=image_name(logical), source_name=Path(logical).name if logical else '',
                   Segment=segment_name(logical, index, record), **label_columns(record))
        rows.append(row)
    return rows


def csv_name(source):
    return f'{image_name(source)}_phenotypes.csv'


def _write_atomic(path, columns, rows):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.phenotypes-', suffix='.tmp')
    count = 0
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow(csv_row(row))
                count += 1
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return count


def write_image_csv(path, phenotype_rows, mask_rows, image_folder):
    masks = {row['segment_idx']: row for row in mask_rows}
    if (len(masks) != len(mask_rows) or len(phenotype_rows) != len(mask_rows)
            or {row.get('segment_idx') for row in phenotype_rows} != set(masks)):
        raise ValueError('Phenotype rows must match exported masks exactly once.')
    linked = []
    for row in phenotype_rows:
        mask = masks[row['segment_idx']]
        data = dict(row, image_folder=str(image_folder), Segment=mask['segment_id'], segment_id=mask['segment_id'])
        for key in ('mask_png', 'mask_crop_png', 'crop_png'):
            data[key] = Path(mask[key]).name
        linked.append(data)
    columns = list(dict.fromkeys(BASE_COLUMNS + [key for row in linked for key in row]))
    _write_atomic(path, columns, linked)
    return sum(row.get('qc_flags') == 'measurement_error' for row in linked)


def combine_csvs(paths, destination):
    """Union headers first, then stream rows; do not hold a whole folder in RAM."""
    paths = [Path(path) for path in paths]
    columns = list(BASE_COLUMNS)
    for path in paths:
        with path.open(newline='', encoding='utf-8') as stream:
            header = next(csv.reader(stream), None)
        if not header or len(set(header)) != len(header):
            raise ValueError(f'Invalid phenotype CSV header: {path.name}')
        columns = list(dict.fromkeys(columns + header))
    def rows():
        for path in paths:
            with path.open(newline='', encoding='utf-8') as stream:
                for row in csv.DictReader(stream):
                    if None in row:
                        raise ValueError(f'Malformed phenotype CSV row: {path.name}')
                    yield row
    return _write_atomic(destination, columns, rows())
