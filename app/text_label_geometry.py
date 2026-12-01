"""Reviewed text geometry and conservative label-to-mask proposals. No OCR/Tk."""

import hashlib
import math
import unicodedata

import cv2
import numpy as np


def pixel_hash(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(str(value.shape).encode()+value.tobytes()).hexdigest()


def mask_hash(mask):
    return pixel_hash(np.asarray(mask, dtype=bool))


def clean_text(text):
    if not isinstance(text, str):
        raise ValueError('Enter a text label.')
    value = unicodedata.normalize('NFC', text).strip()
    if not value or len(value) > 100 or any(unicodedata.category(c).startswith('C') for c in value):
        raise ValueError('Use 1-100 visible characters for a name; no control characters.')
    return value


def validate_label(label, shape):
    h, w = shape[:2]
    points = np.asarray(label['polygon'], dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Text region needs four finite image-coordinate corners.')
    if (points[:, 0] < 0).any() or (points[:, 0] > w-1).any() or (points[:, 1] < 0).any() or (points[:, 1] > h-1).any():
        raise ValueError('Text region lies outside this image.')
    if not cv2.isContourConvex(points.astype(np.float32)) or cv2.contourArea(points.astype(np.float32)) < 4:
        raise ValueError('Draw a non-degenerate text box.')
    mode = label.get('mode', 'ignore')
    if mode not in ('name', 'exclude', 'ignore'):
        raise ValueError('Text action must be name, exclude, or ignore.')
    result = dict(label, polygon=points.tolist(), mode=mode)
    if mode == 'name':
        result['text'] = clean_text(label.get('text', ''))
    elif not isinstance(label.get('text', ''), str):
        raise ValueError('Invalid text value.')
    if not isinstance(result.get('id'), str) or not result['id'] or len(result['id']) > 100:
        raise ValueError('Invalid text-region ID.')
    return result


def label_pixels(label, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(label['polygon']).astype(np.int32), 1)
    return mask.astype(bool)


def label_window(label, shape):
    points = np.asarray(label['polygon'])
    left, top = np.floor(points.min(axis=0)).astype(int)
    right, bottom = np.ceil(points.max(axis=0)).astype(int)+1
    right, bottom = min(right, shape[1]), min(bottom, shape[0])
    local = np.zeros((bottom-top, right-left), np.uint8)
    cv2.fillConvexPoly(local, np.rint(points-[left, top]).astype(np.int32), 1)
    return (slice(top, bottom), slice(left, right)), local.astype(bool)


def text_only_indices(records, labels, shape):
    """Drop label-only proposals, not pixels/holes from real leaf masks."""
    trusted = [validate_label(label, shape) for label in labels if label.get('mode') != 'ignore']
    excluded = np.zeros(shape[:2], bool)
    for label in trusted:
        excluded |= label_pixels(label, shape)
    indices = []
    for index, record in enumerate(records):
        mask = np.asarray(record['segmentation'], bool)
        if mask.shape != tuple(shape[:2]):
            raise ValueError('Mask and text-review image dimensions differ.')
        area = int(mask.sum())
        if area and np.count_nonzero(mask & excluded)/area >= .6:
            indices.append(index)
    return indices


def propose_matches(records, labels, shape, max_gap_fraction=.1, ambiguity_fraction=.015):
    """Mutual nearest neighbors within a distance cap; never force a second choice."""
    if not 0 < max_gap_fraction <= 1 or not 0 <= ambiguity_fraction <= .5:
        raise ValueError('Check maximum gap and ambiguity margin.')
    reviewed = [validate_label(label, shape) for label in labels if label.get('mode') == 'name']
    if not reviewed:
        return []
    if len({label['id'] for label in reviewed}) != len(reviewed):
        raise ValueError('Duplicate text-region IDs.')
    diagon = math.hypot(*shape[:2]); margin = max(1., ambiguity_fraction*diagon)
    cap = max_gap_fraction*diagon
    masks = [np.asarray(record['segmentation'], bool) for record in records]
    if any(mask.shape != tuple(shape[:2]) for mask in masks):
        raise ValueError('Mask and text-review image dimensions differ.')
    regions = [label_window(label, shape) for label in reviewed]
    distances = np.full((len(reviewed), len(masks)), np.inf)
    for index, mask in enumerate(masks):
        if not mask.any():
            continue
        field = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        for j, (window, region) in enumerate(regions):
            # A paper/background mask containing the text is not a nearby leaf.
            if np.any(mask[window] & region):
                continue
            distances[j, index] = float(field[window][region].min())
    results = []
    for j, label in enumerate(reviewed):
        row = dict(label_id=label['id'], text=label['text'], mask_index=None,
                   distance_px=None, status='No nearby segment')
        order = np.argsort(distances[j])
        if not len(order) or not np.isfinite(distances[j, order[0]]) or distances[j, order[0]] > cap:
            results.append(row); continue
        best = int(order[0]); distance = distances[j, best]
        row['distance_px'] = float(distance)
        if len(order) > 1 and distances[j, order[1]]-distance < margin:
            row['status'] = 'Ambiguous: two nearby segments'; results.append(row); continue
        competitors = np.argsort(distances[:, best])
        if int(competitors[0]) != j:
            row['status'] = 'Conflict: another text is closer'; results.append(row); continue
        if len(competitors) > 1 and distances[competitors[1], best]-distance < margin:
            row['status'] = 'Ambiguous: two nearby labels'; results.append(row); continue
        row.update(mask_index=best, status='Matched')
        results.append(row)
    return results


def apply_matches(records, labels, matches, image_sha):
    """Only an explicit reviewed match can create a name; unmatched stays default."""
    by_id = {label['id']: label for label in labels}
    used = set(); used_labels = set(); pending = []
    for match in matches:
        index = match.get('mask_index')
        if match.get('status') != 'Matched' or type(index) is not int or not 0 <= index < len(records):
            continue
        if index in used:
            raise ValueError('Two text labels cannot name the same segment.')
        used.add(index)
        label = by_id[match['label_id']]
        if label.get('reviewed') is not True or label.get('mode') != 'name':
            raise ValueError('Only explicitly reviewed names can be assigned.')
        if label['id'] in used_labels:
            raise ValueError('One text label cannot name two segments.')
        used_labels.add(label['id'])
        payload = dict(
            text=clean_text(label['text']), confirmed=True, method='reviewed_ocr',
            label_id=label['id'], polygon=label['polygon'], model=label.get('model', 'manual'),
            raw_text=label.get('raw_text', ''), score=label.get('score'),
            distance_px=match['distance_px'], image_sha256=image_sha,
            association=match.get('association', 'mutual_nearest'),
            mask_sha256=mask_hash(records[index]['segmentation']))
        pending.append((index, payload))
    for record in records:
        meta = record.get('meta') or {}
        if isinstance(meta.get('text_label'), dict) and meta['text_label'].get('method') == 'reviewed_ocr':
            meta.pop('text_label', None)
    for index, payload in pending:
        records[index]['meta'] = dict(records[index].get('meta') or {})
        records[index]['meta']['text_label'] = payload
