#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phenotyping.py
==============
All plant phenotype measurement functions and CSV export logic.
No tkinter, no GUI state — pure numpy/cv2/math.

Includes:
  - Color statistics  : _color_stats (RGB), _color_stats_hsv
  - Shape geometry    : _pca_angle_deg, _rotate_mask, _pca_major_minor,
                        _pca_orientation_full, _length_width_after_deskew
  - Vegetation indices: _vegetation_indices_stats
  - Full phenotype    : compute_phenotypes  ← main public entry point
  - CSV helpers       : build_individual_row, build_joint_row
"""

import math
import csv
import numpy as np
import cv2
import phenotype_measurements as measurements

from mask_utils import _ensure_mask_2d, _resize_mask_to_image


# =============================================================================
# Color statistics
# =============================================================================

def _color_stats(rgb: np.ndarray, mask_bool: np.ndarray) -> tuple:
    """
    Compute per-channel (R, G, B) stats within the mask.
    Returns three dicts, each with keys: mean, median, sum, std.
    """
    mask_bool = _ensure_mask_2d(mask_bool)
    if mask_bool is None:
        def _empty(): return dict(mean=0.0, median=0.0, sum=0.0, std=0.0)
        return _empty(), _empty(), _empty()
    mask_bool = _resize_mask_to_image(mask_bool, rgb)
    R = rgb[..., 0][mask_bool].astype(np.float32)
    G = rgb[..., 1][mask_bool].astype(np.float32)
    B = rgb[..., 2][mask_bool].astype(np.float32)

    def _stats(ch):
        if ch.size == 0:
            return dict(mean=0.0, median=0.0, sum=0.0, std=0.0)
        return dict(
            mean=float(ch.mean()),
            median=float(np.median(ch)),
            sum=float(ch.sum()),
            std=float(ch.std()),
        )
    return _stats(R), _stats(G), _stats(B)


def _color_stats_hsv(rgb: np.ndarray, mask_bool: np.ndarray) -> tuple:
    """
    Compute per-channel (H, S, V) stats within the mask.
    OpenCV HSV: H∈[0,179], S,V∈[0,255] for uint8.
    Returns three dicts with keys: mean, median, sum, std.
    """
    rgb8 = np.clip(rgb, 0, 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    mask_bool = _ensure_mask_2d(mask_bool)
    if mask_bool is None:
        def _empty(): return dict(mean=0.0, median=0.0, sum=0.0, std=0.0)
        return _empty(), _empty(), _empty()
    mask_bool = _resize_mask_to_image(mask_bool, hsv)
    H = hsv[..., 0][mask_bool].astype(np.float32)
    S = hsv[..., 1][mask_bool].astype(np.float32)
    V = hsv[..., 2][mask_bool].astype(np.float32)

    def _stats(ch):
        if ch.size == 0:
            return dict(mean=0.0, median=0.0, sum=0.0, std=0.0)
        return dict(
            mean=float(ch.mean()),
            median=float(np.median(ch)),
            sum=float(ch.sum()),
            std=float(ch.std()),
        )
    return _stats(H), _stats(S), _stats(V)


# =============================================================================
# Shape / geometry measurements
# =============================================================================

def _pca_angle_deg(mask_bool: np.ndarray) -> float:
    """Angle (degrees) of the major PCA axis of the mask pixel coordinates."""
    ys, xs = np.nonzero(mask_bool)
    if xs.size < 2:
        return 0.0
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    pts -= pts.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(pts, full_matrices=False)
    vx, vy = Vt[0, 0], Vt[0, 1]
    return math.degrees(math.atan2(vy, vx))


def _rotate_mask(mask_bool: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a boolean mask around its centre by angle_deg degrees."""
    h, w = mask_bool.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    m_u8 = mask_bool.astype(np.uint8) * 255
    m_rot = cv2.warpAffine(
        m_u8, M, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return m_rot > 0


def _length_width_after_deskew(mask_bool: np.ndarray) -> dict:
    """Compatibility helper: PCA projections, without a clipped raster rotation."""
    row, _ = measurements.geometry(measurements.mask_2d(mask_bool))
    return dict(angle_deg=row.get("orientation_deg", 0.),
                length_px=row.get("length_major_px", 0.),
                width_px_max=row.get("width_row_max_px", 0.),
                width_px_p95=row.get("width_row_p95_px", 0.))

def _pca_major_minor(mask_bool: np.ndarray) -> tuple:
    """Pixel-footprint PCA spans and image-axis bounds (compatibility API)."""
    row, _ = measurements.geometry(measurements.mask_2d(mask_bool))
    return (row.get("length_major_px", 0.), row.get("width_minor_px", 0.),
            row.get("axis_width_px", 0), row.get("axis_height_px", 0))

# =============================================================================
# Vegetation-index stats (scalar summaries over masked region)
# =============================================================================

def _vegetation_indices_stats(rgb: np.ndarray, mask_bool: np.ndarray) -> dict:
    """
    Compute scalar vegetation index statistics within the mask.
    Returns dict with keys: exg_mean, exr_mean, exgr_mean, gli_mean, green_frac.
    """
    mask_bool = _ensure_mask_2d(mask_bool)
    if mask_bool is None or not mask_bool.any():
        return dict(exg_mean=0.0, exr_mean=0.0, exgr_mean=0.0,
                    gli_mean=0.0, green_frac=0.0)
    mask_bool = _resize_mask_to_image(mask_bool, rgb)
    R = rgb[..., 0][mask_bool].astype(np.float32) / 255.0
    G = rgb[..., 1][mask_bool].astype(np.float32) / 255.0
    B = rgb[..., 2][mask_bool].astype(np.float32) / 255.0

    ExG  = 2 * G - R - B
    ExR  = 1.4 * R - G
    ExGR = ExG - ExR
    GLI  = (2 * G - R - B) / (2 * G + R + B + 1e-6)

    hsv_mask = rgb[..., 1][mask_bool].astype(np.float32)  # green channel proxy
    green_frac = float((G > 0.3).sum()) / max(1, G.size)

    return dict(
        exg_mean=float(ExG.mean()),
        exr_mean=float(ExR.mean()),
        exgr_mean=float(ExGR.mean()),
        gli_mean=float(GLI.mean()),
        green_frac=round(green_frac, 4),
    )


# =============================================================================
# Full per-mask phenotype computation
# =============================================================================

def compute_phenotypes(rgb: np.ndarray, mask_bool: np.ndarray, flags: dict = None,
                       pixels_per_mm=None, color_mask=None, metadata=None) -> dict:
    """Canonical 2D traits; mismatched canvases are rejected, never resized."""
    return measurements.compute_traits(rgb, mask_bool, flags, pixels_per_mm,
                                        color_mask=color_mask, metadata=metadata)


# =============================================================================
# CSV export helpers
# =============================================================================

def build_individual_rows(
    masks: list,
    rgb: np.ndarray,
    idxs: list,
    flags: dict,
    filename: str = "",
) -> list[dict]:
    """
    Build one CSV row per selected mask (individual phenotypes).
    Returns a list of dicts ready for csv.DictWriter.
    """
    rows = []
    for i in idxs:
        m = masks[i]
        seg = m.get("segmentation")
        if seg is None:
            continue
        phen = measurements.measure_record(rgb, m, i, filename, flags)
        phen["FileName"] = filename
        phen["segment_idx"] = i
        rows.append(phen)
    return rows


def build_joint_row(masks: list, rgb: np.ndarray, idxs: list,
                    flags: dict, filename: str = "") -> dict:
    """Summed areas are explicit; dimensionless ratios are averaged, not summed."""
    rows = [measurements.measure_record(rgb, masks[i], i, filename, flags) for i in idxs]
    summary = measurements.summarize_rows(rows, [masks[i]["segmentation"] for i in idxs])
    summary["FileName"] = filename
    return summary


def write_individual_csv(rows: list[dict], out_path: str) -> None:
    """Write a list of per-mask phenotype rows to a CSV file."""
    if not rows:
        return
    measurements.write_rows(rows, out_path)


def write_joint_csv(row: dict, out_path: str) -> None:
    """Write a single joint-phenotype row to a CSV file."""
    if not row:
        return
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
