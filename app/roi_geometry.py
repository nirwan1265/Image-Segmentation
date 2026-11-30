"""Native manual ROI geometry and portable, validated per-image JSON files."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

import cv2
import numpy as np

from phenotype_measurements import mask_2d, validate_scale

FORMAT = 'plant-segmenter-rois'
VERSION = 1
MAX_PIXELS = 100_000_000
MAX_POINTS = 20_000


def image_signature(rgb):
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('ROIs require a uint8 RGB working image.')
    h, w = image.shape[:2]
    if h < 1 or w < 1 or h*w > MAX_PIXELS:
        raise ValueError('Unsupported ROI image dimensions.')
    digest = hashlib.sha256(memoryview(np.ascontiguousarray(image))).hexdigest()
    return dict(width=w, height=h, sha256=digest)


def valid_name(name):
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
        raise ValueError('Enter an ROI name with 1-100 characters.')
    name = name.strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise ValueError('ROI names cannot contain control characters or line breaks.')
    return name


def validate_points(points, shape, maximum=MAX_POINTS):
    if not isinstance(points, (list, tuple)) or len(points) > maximum:
        raise ValueError(f'Expected at most {maximum} points.')
    h, w = shape[:2]
    result = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError('Each ROI point must contain x and y.')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point):
            raise ValueError('ROI coordinates must be finite numbers.')
        x, y = map(float, point)
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= w and 0 <= y <= h):
            raise ValueError('ROI point is outside the image canvas.')
        result.append([x, y])
    return result


def polyline_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def angle_degrees(points):
    if len(points) != 3:
        raise ValueError('An angle needs endpoint, vertex, endpoint (three points).')
    a, vertex, b = np.asarray(points, dtype=np.float64)
    u, v = a-vertex, b-vertex
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-6:
        raise ValueError('Both angle arms must have nonzero length.')
    return math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), float(u @ v)))


def _segments_intersect(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    def on(p, q, r):
        return (min(p[0], q[0])-1e-9 <= r[0] <= max(p[0], q[0])+1e-9
                and min(p[1], q[1])-1e-9 <= r[1] <= max(p[1], q[1])+1e-9)
    values = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
    if values[0]*values[1] < 0 and values[2]*values[3] < 0:
        return True
    return any(abs(value) < 1e-9 and on(p, q, r) for value, p, q, r in (
        (values[0], a, b, c), (values[1], a, b, d), (values[2], c, d, a), (values[3], c, d, b)))


def polygon_mask(points, shape):
    points = validate_points(points, shape, maximum=1000)
    if len(points) < 3:
        raise ValueError('A region needs at least three distinct border points.')
    for i, a in enumerate(points):
        b = points[(i+1) % len(points)]
        if math.dist(a, b) < 1e-6:
            raise ValueError('Remove repeated neighboring polygon points.')
        for j in range(i+1, len(points)):
            if j == i+1 or (i == 0 and j == len(points)-1):
                continue
            if _segments_intersect(a, b, points[j], points[(j+1) % len(points)]):
                raise ValueError('Polygon borders cannot cross or touch themselves.')
    array = np.asarray(points, np.float32)
    if abs(cv2.contourArea(array)) < .5:
        raise ValueError('The polygon has no usable area.')
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(array).astype(np.int32)], 1)
    return mask.astype(bool)


def encode_mask(mask):
    flat = mask_2d(mask).ravel().astype(np.int8)
    changes = np.flatnonzero(np.diff(np.pad(flat, (1, 1))))
    return [[int(start), int(end-start)] for start, end in zip(changes[::2], changes[1::2])]


def validate_runs(runs, shape):
    if not isinstance(runs, list) or len(runs) > 2_000_000:
        raise ValueError('Invalid mask run list.')
    limit = int(shape[0])*int(shape[1])
    last = 0
    for run in runs:
        if (not isinstance(run, list) or len(run) != 2
                or any(type(v) is not int for v in run)):
            raise ValueError('Mask runs must be integer [start, length] pairs.')
        start, length = run
        if start < last or length < 1 or start+length > limit:
            raise ValueError('Mask runs overlap or fall outside the image.')
        last = start+length
    if not runs:
        raise ValueError('Cannot store an empty mask ROI.')
    return runs


def decode_mask(runs, shape):
    runs = validate_runs(runs, shape)
    flat = np.zeros(int(shape[0])*int(shape[1]), bool)
    for start, length in runs:
        flat[start:start+length] = True
    return flat.reshape(shape[:2])


def validate_roi(record, shape):
    if not isinstance(record, dict):
        raise ValueError('Invalid ROI record.')
    kind = record.get('kind')
    if kind not in ('curve', 'angle', 'polygon', 'mask'):
        raise ValueError('Unsupported ROI type.')
    identifier = record.get('id')
    if not isinstance(identifier, str) or len(identifier) != 32:
        raise ValueError('Invalid ROI identifier.')
    try:
        identifier = uuid.UUID(hex=identifier).hex
    except ValueError:
        raise ValueError('Invalid ROI identifier.') from None
    result = dict(id=identifier, name=valid_name(record.get('name')), kind=kind)
    if kind == 'mask':
        result['runs'] = validate_runs(record.get('runs'), shape)
    else:
        points = validate_points(record.get('points'), shape)
        if kind == 'curve' and (len(points) < 2 or polyline_length(points) < 1):
            raise ValueError('A curve needs at least two points and one source pixel of length.')
        if kind == 'angle':
            angle_degrees(points)
        if kind == 'polygon':
            if len(points) > 3 and points[0] == points[-1]:
                points = points[:-1]
            polygon_mask(points, shape)
        result['points'] = points
    if type(record.get('estimated', False)) is not bool:
        raise ValueError('Invalid estimated-geometry flag.')
    result['estimated'] = record.get('estimated', False)
    return result


def new_roi(name, kind, shape, points=None, mask=None, estimated=False):
    record = dict(id=uuid.uuid4().hex, name=name, kind=kind, estimated=estimated)
    if kind == 'mask':
        binary = mask_2d(mask)
        if binary.shape != tuple(shape[:2]):
            raise ValueError('Image/mask mismatch. ROIs do not resize masks.')
        record['runs'] = encode_mask(binary)
    else:
        record['points'] = points
    return validate_roi(record, shape)


def measurements(record, shape, scale=None):
    scale = validate_scale(scale)
    row = dict(roi_id=record['id'], roi_name=record['name'], roi_type=record['kind'],
               estimated_geometry=record.get('estimated', False), scale_px_per_mm=scale)
    kind = record['kind']
    if kind == 'curve':
        row['path_length_px'] = polyline_length(record['points'])
        if scale:
            row['path_length_mm'] = row['path_length_px']/scale
    elif kind == 'angle':
        row['angle_deg'] = angle_degrees(record['points'])
    else:
        area = (sum(length for _, length in record['runs']) if kind == 'mask'
                else int(polygon_mask(record['points'], shape).sum()))
        row['area_px2'] = area
        if scale:
            row['area_mm2'] = area/scale**2
    return row


def atomic_text(path, text):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_rois(path, signature, records, source_path='', scale=None):
    _check_destination(path, '.json', source_path)
    if len(records) > 1000:
        raise ValueError('At most 1000 ROIs can be saved per image.')
    shape = (signature['height'], signature['width'])
    clean = [validate_roi(record, shape) for record in records]
    _unique(clean)
    payload = dict(format=FORMAT, version=VERSION, image=dict(signature, source_path=str(source_path)),
                   calibration_px_per_mm_at_save=validate_scale(scale), rois=clean)
    text = json.dumps(payload, indent=2, allow_nan=False)
    if len(text.encode('utf-8')) > 25_000_000:
        raise ValueError('ROI JSON exceeds the 25 MB safety limit. Save fewer ROIs.')
    atomic_text(path, text)


def _check_destination(path, suffix, source_path):
    path = Path(path)
    if source_path and (path.resolve() == Path(source_path).resolve()
                       or (path.exists() and Path(source_path).exists() and os.path.samefile(path, source_path))):
        raise ValueError('ROI export must not overwrite the source image.')
    if path.suffix.lower() != suffix:
        raise ValueError(f'Use a {suffix} filename for this export.')


def _unique(records):
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate ROI identifiers.')
    if len({r['name'].casefold() for r in records}) != len(records):
        raise ValueError('ROI names must be unique for this image.')


def load_rois(path, signature):
    if Path(path).stat().st_size > 25_000_000:
        raise ValueError('ROI JSON exceeds the 25 MB safety limit.')
    try:
        with open(path, encoding='utf-8') as stream:
            payload = json.load(stream)
    except RecursionError:
        raise ValueError('ROI JSON nesting is too deep.') from None
    if (not isinstance(payload, dict) or payload.get('format') != FORMAT
            or type(payload.get('version')) is not int or payload.get('version') != VERSION):
        raise ValueError('Not a supported Plant Segmenter ROI JSON file.')
    image = payload.get('image')
    if not isinstance(image, dict) or any(image.get(k) != signature[k] for k in ('width', 'height', 'sha256')):
        raise ValueError('ROIs belong to a different image or coordinate frame (crop/rotation/pixels changed).')
    records = payload.get('rois')
    if not isinstance(records, list) or len(records) > 1000:
        raise ValueError('Expected at most 1000 ROIs.')
    shape = (signature['height'], signature['width'])
    clean = [validate_roi(record, shape) for record in records]
    _unique(clean)
    return clean


def write_csv(path, signature, records, scale=None, source_path=''):
    import io
    _check_destination(path, '.csv', source_path)
    rows = [dict(source_image=str(source_path), image_sha256=signature['sha256'],
                 image_width_px=signature['width'], image_height_px=signature['height'],
                 **measurements(record, (signature['height'], signature['width']), scale)) for record in records]
    if not rows:
        raise ValueError('No ROIs to export.')
    stream = io.StringIO(newline='')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())
