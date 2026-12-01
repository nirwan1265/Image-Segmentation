"""Auditable 2D mask phenotypes. No GUI, learned models, or implicit resizing."""

import csv
import math
from pathlib import Path

import cv2
import numpy as np
from export_names import segment_name, label_columns, csv_row

VERSION = '2.0'
GROUPS = ('area', 'length', 'width', 'shape', 'comp', 'color', 'hsv', 'veg', 'hsvvar')
LINEAR = ('length_major_px', 'length_bbox_px', 'width_minor_px', 'width_row_max_px',
          'width_row_p95_px', 'axis_width_px', 'axis_height_px', 'bbox_width_px',
          'bbox_height_px', 'caliper_length_px', 'caliper_width_px', 'feret_max_px',
          'perimeter_px', 'hull_perimeter_px', 'equiv_diameter_px')
AREAL = ('area_px2', 'hull_area_px2', 'contour_area_px2', 'observed_area_px2',
         'predicted_area_px2', 'hole_area_px2')


def validate_scale(value):
    if value is None or value == '':
        return None
    if isinstance(value, bool):
        raise ValueError('Scale must be a positive number of pixels per millimeter.')
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Scale must be a positive, finite number of pixels per millimeter.')
    return scale


def mask_2d(mask):
    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError('Measure a 2D binary mask, not RGB, a polygon list, or an RLE object.')
    return array > 0


def _diameter(points):
    maximum = 0.
    for start in range(0, len(points), 128):
        delta = points[start:start + 128, None, :] - points[None, :, :]
        maximum = max(maximum, float(np.max(np.sum(delta * delta, axis=-1))))
    return math.sqrt(maximum)


def _project(points):
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / max(1, len(points))
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, -1]
    if major[0] < 0 or (abs(major[0]) < 1e-10 and major[1] < 0):
        major = -major
    minor = np.array([-major[1], major[0]])
    u, v = centered @ major, centered @ minor
    # A foreground pixel occupies a unit square, not a zero-area point.
    length = float(np.ptp(u) + np.abs(major).sum())
    breadth = float(np.ptp(v) + np.abs(minor).sum())
    bins = np.floor(u - u.min() + .5).astype(np.int64)
    count = int(bins.max()) + 1
    lo, hi = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(lo, bins, v)
    np.maximum.at(hi, bins, v)
    widths = (hi - lo)[np.isfinite(lo)] + np.abs(minor).sum()
    angle = math.degrees(math.atan2(major[1], major[0]))
    ratio = float(values[0] / values[-1]) if values[-1] > 1e-12 else 1.
    center = points.mean(axis=0)
    half_u, half_v = np.abs(major).sum() / 2, np.abs(minor).sum() / 2
    axes = (center + major * (u.min() - half_u), center + major * (u.max() + half_u),
            center + minor * (v.min() - half_v), center + minor * (v.max() + half_v))
    return dict(length=length, breadth=breadth, width_max=float(widths.max()),
                width_p95=float(np.percentile(widths, 95)), angle=angle,
                eccentricity=math.sqrt(max(0., 1 - ratio)), ambiguous=ratio > .99, axes=axes)


def geometry(mask, *, include_axes=False):
    """Keep all components/holes; project coordinates instead of rotating a crop."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {'area_px2': 0, 'components': 0, 'holes': 0}, ['empty_mask']
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.uint8)
    height, width = crop.shape
    area = int(crop.sum())
    points = np.column_stack((xs - x0, ys - y0)).astype(np.float64)
    projected = _project(points)
    components = cv2.connectedComponents(crop, connectivity=8)[0] - 1
    padded_background = 1 - np.pad(crop, 1)
    bg_count, labels = cv2.connectedComponents(padded_background, connectivity=4)
    outside = labels[0, 0]
    holes = max(0, bg_count - 2)
    hole_area = int(((labels != 0) & (labels != outside)).sum())
    contours, hierarchy = cv2.findContours(crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(float(cv2.arcLength(c, True)) for c in contours)
    contour_area = sum(float(cv2.contourArea(c)) * (1 if hierarchy[0, i, 3] < 0 else -1)
                       for i, c in enumerate(contours))
    all_points = np.concatenate(contours).reshape(-1, 2).astype(np.float32)
    center_hull = cv2.convexHull(all_points).reshape(-1, 2)
    # Convex envelope of the actual pixel squares keeps solidity <= 1 even
    # for small masks; point-center contour area would underestimate this hull.
    offsets = np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]], dtype=np.float32)
    footprint = cv2.convexHull((center_hull[:, None, :] + offsets).reshape(-1, 2)).reshape(-1, 2)
    hull_area = float(cv2.contourArea(footprint))
    hull_perimeter = float(cv2.arcLength(center_hull, True))
    _, sides, _ = cv2.minAreaRect(footprint)
    length, breadth = max(sides), min(sides)
    largest = max(contours, key=cv2.contourArea)
    diameter = _diameter(footprint.astype(np.float64))
    simplified = cv2.approxPolyDP(largest, max(.5, diameter * .005), True).reshape(-1, 2)
    segments = np.linalg.norm(np.roll(simplified, -1, axis=0) - simplified, axis=1)
    straight_fraction = float(segments.max() / max(1., cv2.arcLength(largest, True)))
    row = dict(area_px2=area, bbox_x_px=x0, bbox_y_px=y0,
               bbox_width_px=width, bbox_height_px=height,
               centroid_x_px=float(xs.mean()), centroid_y_px=float(ys.mean()),
               length_major_px=projected['length'], length_bbox_px=projected['length'],
               width_minor_px=projected['breadth'], width_row_max_px=projected['width_max'],
               width_row_p95_px=projected['width_p95'], axis_width_px=width, axis_height_px=height,
               orientation_deg=projected['angle'], deskew_angle_deg=projected['angle'],
               caliper_length_px=float(length), caliper_width_px=float(breadth),
               feret_max_px=diameter, aspect_ratio=float(length / breadth) if breadth else None,
               eccentricity=projected['eccentricity'], perimeter_px=perimeter,
               contour_area_px2=max(0., contour_area), hull_area_px2=hull_area,
               hull_perimeter_px=hull_perimeter, solidity=area / hull_area if hull_area else None,
               extent=area / (height * width),
               circularity=4 * math.pi * max(0., contour_area) / perimeter ** 2 if perimeter else None,
               equiv_diameter_px=math.sqrt(4 * area / math.pi),
               perimeter_hull_ratio=perimeter / hull_perimeter if hull_perimeter else None,
               components=int(components), holes=int(holes), hole_area_px2=hole_area,
               outline_vertices=int(len(simplified)), longest_straight_fraction=straight_fraction)
    if include_axes:
        row['_axes'] = tuple(tuple(point + (x0, y0)) for point in projected['axes'])
    qc = []
    if components > 1:
        qc.append('multiple_components')
    if holes:
        qc.append('holes_present')
    if x0 == 0 or y0 == 0 or x1 == mask.shape[1] or y1 == mask.shape[0]:
        qc.append('touches_image_border')
    if area >= .9 * mask.size:
        qc.append('near_full_image_mask')
    if area < 25 or min(height, width) < 3:
        qc.append('small_or_thin_mask')
    if len(simplified) < 8 or straight_fraction > .3:
        qc.append('angular_outline_review_perimeter')
    if projected['ambiguous']:
        qc.append('orientation_ambiguous')
    return row, qc


def _stats(values):
    if not len(values):
        return dict(mean=None, median=None, sum=None, std=None)
    return dict(mean=float(np.mean(values, dtype=np.float64)), median=float(np.median(values)),
                sum=float(np.sum(values, dtype=np.float64)), std=float(np.std(values, dtype=np.float64)))


def _colors(rgb, selection, flags):
    values = rgb[selection].astype(np.float32)
    row = {'color_pixel_count': int(len(values))}
    if flags.get('color'):
        for i, channel in enumerate('RGB'):
            row.update({f'{key}_{channel}': value for key, value in _stats(values[:, i]).items()})
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)[selection]
        for i, channel in enumerate(('L_star', 'a_star', 'b_star')):
            row[f'mean_{channel}'] = float(lab[:, i].mean()) if len(lab) else None
        row['lab_red_fraction'] = float((lab[:, 1] > 0).mean()) if len(lab) else None
    if flags.get('hsv') or flags.get('hsvvar'):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[selection].astype(np.float64)
        if flags.get('hsv'):
            for i, channel in enumerate('HSV'):
                row.update({f'{key}_{channel}': value for key, value in _stats(hsv[:, i]).items()})
            valid = hsv[hsv[:, 1] > 0, 0] * (2 * math.pi / 180.)
            resultant = np.exp(1j * valid).mean() if len(valid) else 0j
            row['hue_circular_mean_deg'] = float(np.angle(resultant) * 180 / math.pi % 360) if abs(resultant) > 1e-9 else None
        if flags.get('hsvvar'):
            row['var_H'] = float(np.var(hsv[:, 0])) if len(hsv) else None
            row['var_S'] = float(np.var(hsv[:, 1])) if len(hsv) else None
    if flags.get('veg'):
        if len(values):
            r, g, b = values.T / 255.
            exg, exr = 2 * g - r - b, 1.4 * r - g
            denominator = 2 * g + r + b
            gli = np.divide(exg, denominator, out=np.zeros_like(exg), where=denominator != 0)
            row.update(exg_mean=float(exg.mean()), exr_mean=float(exr.mean()),
                       exgr_mean=float((exg - exr).mean()), gli_mean=float(gli.mean()),
                       green_frac=float(((g > r) & (g > b)).mean()))
        else:
            row.update({key: None for key in ('exg_mean', 'exr_mean', 'exgr_mean', 'gli_mean', 'green_frac')})
    return row


def compute_traits(rgb, mask, flags=None, pixels_per_mm=None, color_mask=None, metadata=None):
    flags = {key: True for key in GROUPS} if flags is None else flags
    scale = validate_scale(pixels_per_mm)
    image = np.asarray(rgb)
    binary = mask_2d(mask)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.shape[0] or not image.shape[1]:
        raise ValueError('Measurements require an original uint8 RGB image.')
    if binary.shape != image.shape[:2]:
        raise ValueError(f'Image/mask mismatch: RGB {image.shape[:2]}, mask {binary.shape}. '
                         'Crop both with the same bounds; do not resize a mask to force a match.')
    meta = metadata or {}
    geom, qc = geometry(binary)
    selection = binary.copy() if color_mask is None else mask_2d(color_mask)
    if selection.shape != binary.shape:
        raise ValueError('Observed-color mask must use the same image canvas.')
    selection &= binary
    extension = meta.get('extended_bool')
    estimated = bool(meta.get('predicted') or extension is not None or meta.get('unfolded_image') is not None
                     or meta.get('geometry_source') == 'estimated_or_completed')
    known_predicted = 0
    if extension is not None:
        extension = mask_2d(extension)
        if extension.shape != binary.shape:
            raise ValueError('Predicted-area mask is not aligned with the measured image.')
        known_predicted = int((binary & extension).sum())
        selection &= ~extension
    elif estimated:
        selection[:] = False
        qc.append('observed_color_unavailable')
    if estimated:
        qc.append('estimated_geometry')
    if not selection.any():
        qc.append('no_observed_color_pixels')
    row = dict(measurement_version=VERSION, scale_px_per_mm=scale,
               geometry_source='estimated_or_completed' if estimated else 'segmented_observation',
               observed_area_px2=int(selection.sum()),
               predicted_area_px2=known_predicted if extension is not None else (None if estimated else 0))
    if flags.get('area'):
        row['area_px2'] = geom['area_px2']
    length_keys = ('length_major_px', 'length_bbox_px', 'axis_height_px', 'bbox_height_px')
    width_keys = ('width_minor_px', 'width_row_max_px', 'width_row_p95_px', 'axis_width_px', 'bbox_width_px')
    if flags.get('length'):
        row.update({key: geom.get(key) for key in length_keys})
    if flags.get('width'):
        row.update({key: geom.get(key) for key in width_keys})
    if flags.get('length') or flags.get('width'):
        row.update({key: geom.get(key) for key in ('orientation_deg', 'deskew_angle_deg', 'centroid_x_px', 'centroid_y_px')})
    if flags.get('shape'):
        excluded = set(length_keys + width_keys + ('area_px2', 'components'))
        row.update({key: value for key, value in geom.items() if key not in excluded})
    if flags.get('comp'):
        row['components'] = geom['components']
    # Crop only for speed; geometry/centroids above remain in original coordinates.
    ys, xs = np.nonzero(binary)
    if len(xs):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        row.update(_colors(np.ascontiguousarray(image[y0:y1, x0:x1]), selection[y0:y1, x0:x1], flags))
    else:
        row.update(_colors(image[:1, :1], np.zeros(image[:1, :1].shape[:2], bool), flags))
    if scale is not None:
        for key in LINEAR:
            if row.get(key) is not None:
                row[key[:-3] + '_mm'] = row[key] / scale
        for key in AREAL:
            if row.get(key) is not None:
                row[key[:-4] + '_mm2'] = row[key] / scale ** 2
    row['qc_flags'] = ';'.join(dict.fromkeys(qc)) if qc else 'ok'
    return row


def measure_record(rgb, record, index, filename='', flags=None, pixels_per_mm=None):
    meta = record.get('meta') or {}
    row = dict(FileName=Path(filename).stem if filename else 'Image',
               source_image=str(filename), segment_idx=int(index),
               Segment=segment_name(filename, index, record), **label_columns(record),
               model_source=meta.get('source', ''), class_id=meta.get('class_id', ''),
               class_name=meta.get('class_name', ''), confidence=meta.get('confidence', ''),
               model_weights=meta.get('model', ''))
    row.update(compute_traits(rgb, record['segmentation'], flags, pixels_per_mm, metadata=meta))
    return row


def write_rows(rows, path):
    if not rows:
        raise ValueError('No phenotype rows to export. Segment an image first.')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_row(row) for row in rows)


def summarize_rows(rows, masks=None):
    summary = {'n_segments': len(rows),
               'summary_method': 'Unweighted region means; axial/circular means for angles; areas may overlap.'}
    ignored = {'segment_idx', 'class_id', 'confidence', 'scale_px_per_mm'}
    keys = dict.fromkeys(key for row in rows for key in row)
    for key in keys:
        if key in ignored:
            continue
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float)) and math.isfinite(row[key])]
        if not values:
            continue
        if key in ('orientation_deg', 'deskew_angle_deg', 'hue_circular_mean_deg'):
            multiplier = 1 if key == 'hue_circular_mean_deg' else 2
            resultant = np.exp(1j * np.deg2rad(values) * multiplier).mean()
            mean = float(np.angle(resultant) * 180 / math.pi / multiplier) if abs(resultant) > 1e-9 else None
            summary[key + '_mean'] = mean % 360 if mean is not None and multiplier == 1 else mean
        else:
            summary[key + '_mean'] = float(np.mean(values))
        if key in AREAL or key in ('perimeter_px', 'perimeter_mm', 'components') or key.endswith('_mm2'):
            summary[key + '_total'] = float(np.sum(values))
    if masks:
        union = np.zeros(mask_2d(masks[0]).shape, dtype=bool)
        summed = 0
        for mask in masks:
            binary = mask_2d(mask)
            if binary.shape != union.shape:
                raise ValueError('Union area requires masks on the same image canvas.')
            union |= binary
            summed += int(binary.sum())
        summary['union_area_px2'] = int(union.sum())
        summary['overlap_counted_twice_px2'] = summed - int(union.sum())
    return summary
