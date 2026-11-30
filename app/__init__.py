# app/__init__.py
# Makes `app` importable as a package.
# Core public API re-exported for convenience.

# The modules inside app/ import each other by plain name (e.g. `from
# app_visuals import ...`) so the GUI runs as a script.  Putting this folder
# on sys.path lets `import app` / `import app.gui_app` work from the project
# root as well.
import os as _os
import sys as _sys
_APP_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _APP_DIR not in _sys.path:
    _sys.path.insert(0, _APP_DIR)

from .app_visuals      import COLORS, ICONS, apply_theme, ToolTip, AnimatedSpinner
from .image_processing import ensure_uint8_rgb, enhance_leaf_edges_rgb
from .mask_utils       import predict_extend_mask, dedupe_by_mask_iou, split_masks_by_cc
from .phenotyping      import compute_phenotypes, write_individual_csv, write_joint_csv
from .sam2_utils       import load_sam2_model, load_sam2_bundle, make_mask_generator

__all__ = [
    "COLORS", "ICONS", "apply_theme", "ToolTip", "AnimatedSpinner",
    "ensure_uint8_rgb", "enhance_leaf_edges_rgb",
    "predict_extend_mask", "dedupe_by_mask_iou", "split_masks_by_cc",
    "compute_phenotypes", "write_individual_csv", "write_joint_csv",
    "load_sam2_model", "load_sam2_bundle", "make_mask_generator",
]
