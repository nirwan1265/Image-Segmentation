"""Deterministic paired augmentation for native-resolution binary training.

Only sampled training arrays change. Never alter annotations or measurements.
"""

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentationOptions:
    version: int = 1
    horizontal_flip: bool = True
    vertical_flip: bool = True
    quarter_turns: bool = False
    brightness_contrast: bool = True
    zoom: bool = False
    zoom_min: float = .9
    zoom_max: float = 1.1
    zoom_probability: float = .5
    width: bool = False
    width_pixels: int = 1
    width_probability: float = .25
    width_direction: str = 'both'


def options(value=None):
    """Missing options reproduce legacy flips/jitter, including RNG order."""
    if value is None:
        value = {}
    if isinstance(value, AugmentationOptions):
        value = asdict(value)
    if not isinstance(value, dict):
        raise ValueError('Augmentations must be a JSON object.')
    unknown = set(value) - set(AugmentationOptions.__dataclass_fields__)
    if unknown:
        raise ValueError('Unknown augmentation setting(s): ' + ', '.join(sorted(unknown)))
    result = AugmentationOptions(**value)
    if type(result.version) is not int or result.version != 1:
        raise ValueError('Unsupported augmentation version.')
    for key in ('horizontal_flip', 'vertical_flip', 'quarter_turns', 'brightness_contrast', 'zoom', 'width'):
        if type(getattr(result, key)) is not bool:
            raise ValueError(key + ' must be true or false.')
    for key in ('zoom_min', 'zoom_max', 'zoom_probability', 'width_probability'):
        v = getattr(result, key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(key + ' must be a finite number.')
    if not .5 <= result.zoom_min <= result.zoom_max <= 1.5:
        raise ValueError('Zoom range must be ordered and between 0.5 and 1.5.')
    if not 0 <= result.zoom_probability <= 1 or not 0 <= result.width_probability <= 1:
        raise ValueError('Augmentation probabilities must be between 0 and 1.')
    if type(result.width_pixels) is not int or not 1 <= result.width_pixels <= 2:
        raise ValueError('Experimental thickness displacement must be 1 or 2 pixels.')
    if result.width_direction not in ('both', 'thicker', 'thinner'):
        raise ValueError('Thickness direction must be both, thicker or thinner.')
    return result


def as_dict(value=None):
    return asdict(options(value))


def zoom_scale(rng, settings):
    if settings.zoom and rng.random() < settings.zoom_probability:
        return rng.uniform(settings.zoom_min, settings.zoom_max)
    return 1.


def resize_field(rgb, mask, size):
    """Resample a selected field of view, not the original complete image."""
    if rgb.shape[:2] != mask.shape:
        raise ValueError('Augmented image and mask must have matching dimensions.')
    if mask.shape == (size, size):
        return rgb, mask
    return (cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0)


def _hole_count(mask):
    _, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return int((hierarchy[0, :, 3] >= 0).sum()) if hierarchy is not None else 0


def _holes_by_label(mask, labels, count):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = np.zeros(count, np.int32)
    if hierarchy is not None:
        for parent in hierarchy[0, :, 3]:
            if parent >= 0:
                x, y = contours[parent][0, 0]
                holes[labels[y, x]] += 1
    return holes


def _unsafe_width_regions(mapped, original_areas, original_holes):
    count = len(original_areas)
    new_count, components = cv2.connectedComponents((mapped > 0).astype(np.uint8), connectivity=8)
    foreground = mapped > 0
    source_ids, output_ids = mapped[foreground], components[foreground]
    source_lo = np.full(count, new_count, np.int32); source_hi = np.zeros(count, np.int32)
    output_lo = np.full(new_count, count, np.int32); output_hi = np.zeros(new_count, np.int32)
    np.minimum.at(source_lo, source_ids, output_ids); np.maximum.at(source_hi, source_ids, output_ids)
    np.minimum.at(output_lo, output_ids, source_ids); np.maximum.at(output_hi, output_ids, source_ids)
    bad = (source_lo != source_hi) | (source_hi == 0)
    mixed = output_lo != output_hi
    bad[source_ids[mixed[output_ids]]] = True
    areas = np.bincount(source_ids, minlength=count)
    bad |= (areas < .5 * original_areas) | (areas > 3.5 * original_areas)
    bad |= _holes_by_label(foreground, mapped, count) != original_holes
    bad[0] = False
    return bad


def width_warp(rgb, mask, delta):
    """Experimental boundary-normal warp, shared by RGB and labels.

    Unlike mask-only dilation/erosion, this samples actual image texture using
    the same inverse coordinate map. Reject component merges/splits/losses and
    changes in hole count; this is not a guarantee of anatomical preservation.
    """
    mask = np.asarray(mask, dtype=bool)
    if rgb.shape[:2] != mask.shape or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Thickness augmentation requires aligned RGB and binary arrays.')
    if delta not in (-2, -1, 0, 1, 2):
        raise ValueError('Thickness displacement is restricted to -2..2 pixels.')
    if not delta or not mask.any() or mask.all() or min(mask.shape) < 5:
        return rgb, mask
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
    signed = gaussian_filter(signed, 1.)
    gy, gx = np.gradient(signed)
    length = np.hypot(gx, gy)
    nx = np.divide(gx, length, out=np.zeros_like(gx), where=length > .01)
    ny = np.divide(gy, length, out=np.zeros_like(gy), where=length > .01)
    weight = np.maximum(0, 1 - np.abs(signed) / max(4., 4 * abs(delta)))
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    # Fade to identity at the crop boundary, avoiding invented outside texture.
    edge = np.minimum.reduce((xx, yy, mask.shape[1]-1-xx, mask.shape[0]-1-yy))
    weight *= np.clip(edge / (abs(delta)+2), 0, 1)
    mx = (xx + delta * nx * weight).astype(np.float32)
    my = (yy + delta * ny * weight).astype(np.float32)
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    original_areas = np.bincount(labels.ravel(), minlength=count)
    original_holes = _holes_by_label(mask, labels, count)
    float_labels = labels.astype(np.float32)
    owner = None
    for attempt in range(4):
        mapped = cv2.remap(float_labels, mx, my, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.int32)
        bad = _unsafe_width_regions(mapped, original_areas, original_holes)
        if not bad.any():
            break
        if attempt == 3:
            return rgb, mask
        if owner is None:
            _, nearest = distance_transform_edt(~mask, return_indices=True)
            owner = labels[nearest[0], nearest[1]]
        # Restore unsafe components and their nearest-background neighborhoods.
        # A single delicate fragment need not cancel changes elsewhere in a tile.
        restore = bad[owner]
        mx[restore], my[restore] = xx[restore], yy[restore]
    changed = mapped > 0
    if np.array_equal(changed, mask):
        return rgb, mask
    image = cv2.remap(np.ascontiguousarray(rgb), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    return image, changed


def augment_pair(rgb, mask, rng, settings, report=None):
    """Apply paired geometry, then image-only appearance jitter."""
    horizontal = settings.horizontal_flip and rng.random() < .5
    if horizontal:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    vertical = settings.vertical_flip and rng.random() < .5
    if vertical:
        rgb, mask = rgb[::-1], mask[::-1]
    k = 0
    if settings.quarter_turns:
        k = rng.randrange(4)
        rgb, mask = np.rot90(rgb, k), np.rot90(mask, k)
    width_status = 'not sampled'
    if settings.width and rng.random() < settings.width_probability:
        sign = rng.choice((-1, 1)) if settings.width_direction == 'both' else (1 if settings.width_direction == 'thicker' else -1)
        delta = sign * rng.randint(1, settings.width_pixels)
        before = mask
        rgb, mask = width_warp(rgb, mask, delta)
        if report is not None:
            width_status = f'{delta:+d}px displacement' if not np.array_equal(before, mask) else 'skipped (safety/unchanged)'
    if settings.brightness_contrast:
        rgb = np.clip(rgb.astype(np.float32)*rng.uniform(.9, 1.1)+rng.uniform(-8, 8), 0, 255)
    if report is not None:
        report.update(horizontal_flip=horizontal, vertical_flip=vertical, rotation_degrees=k*90,
                      thickness=width_status if settings.width else 'off')
    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask)
