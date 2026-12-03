"""Frozen GUI-free inference context for one-at-a-time folder workers."""

import copy
import hashlib
from pathlib import Path
import tkinter as tk
import types
import uuid
import weakref

import numpy as np
import torch
from compute_devices import resolve_device


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class ModelIdentities:
    def __init__(self):
        self.cache = []

    def fingerprint(self, model):
        if model is None:
            return None
        checkpoint = getattr(model, '__dict__', {}).get('_plant_segmenter_checkpoint_sha256')
        if isinstance(checkpoint, str):
            # YOLO can fuse/replace layers during its first prediction. Identify
            # the trusted checkpoint captured at load, not that mutable runtime.
            return dict(kind='yolo_checkpoint', weights_sha256=checkpoint)
        module = model if isinstance(model, torch.nn.Module) else getattr(model, 'model', None)
        state = module.state_dict() if isinstance(module, torch.nn.Module) else None
        versions = tuple((name, str(t.dtype), tuple(t.shape), t._version)
                         for name, t in state.items()) if state is not None else None
        for ref, previous, result in self.cache:
            if ref() is model and previous == versions:
                return result
        if state is not None:
            digest = hashlib.sha256()
            for name, tensor in sorted(state.items()):
                digest.update((name+str(tensor.dtype)+str(tuple(tensor.shape))).encode())
                array = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                digest.update(memoryview(array))
            result = dict(kind=type(module).__module__+'.'+type(module).__name__, weights_sha256=digest.hexdigest())
        else:
            # Unknown third-party/test models can only be verified in this session.
            result = dict(kind=type(model).__name__, session_token=uuid.uuid4().hex)
        try:
            ref = weakref.ref(model)
        except TypeError:
            ref = lambda: model
        self.cache = [(ref, versions, result)] + [entry for entry in self.cache if entry[0]() is not None][:3]
        return result


def capture(app):
    """Snapshot values on Tk's thread; worker methods cannot reach Tk widgets."""
    frozen = object.__new__(type(app))
    values = {}
    for name, value in vars(app).items():
        if isinstance(value, tk.Variable):
            try:
                values[name] = value.get()
                setattr(frozen, name, Value(copy.deepcopy(values[name])))
            except (ValueError, tk.TclError):
                pass
    for name in ('sam2_model', 'tipseg_model', 'target_clf'):
        setattr(frozen, name, getattr(app, name, None))
    for name in ('tipseg_meta', 'target_clf_meta', 'target_filter_stats'):
        setattr(frozen, name, copy.deepcopy(getattr(app, name, None)))
    # Preserve explicit method overrides (e.g. integration tests), never GUI state.
    for name in ('_segment_sync_for_array', '_apply_enhance_pipeline', 'build_mask_generator',
                 '_tipseg_sliding_window', '_rotate_any'):
        if name in vars(app):
            method = vars(app)[name]
            setattr(frozen, name, types.MethodType(method.__func__, frozen)
                    if isinstance(method, types.MethodType) else method)
    mode = app.model_type_var.get()
    options = app.yolo.options() if mode == 'yolo' else app.contrast.options() if mode == 'contrast' else None
    return Inference(frozen, mode, app.yolo.model if mode == 'yolo' else None,
                     options, Path(app.yolo.loaded_path).name if mode == 'yolo' else '', values)


class Inference:
    def __init__(self, frozen, mode, yolo, options, yolo_name, values):
        self.frozen, self.mode, self.yolo, self.options = frozen, mode, yolo, options
        self.yolo_name, self.values = yolo_name, values
        self.angle = float(frozen.rot_angle.get()) if frozen.chk_rotate.get() else 0.

    def model_fingerprint(self, identities):
        if self.mode == 'contrast':
            from contrast_segmentation import ALGORITHM_VERSION
            return dict(primary=dict(kind='grayscale_threshold',algorithm_version=ALGORITHM_VERSION),
                        classifier=None,classes=None)
        model = self.yolo if self.mode == 'yolo' else (self.frozen.tipseg_model if self.mode == 'tip' else self.frozen.sam2_model)
        return dict(primary=identities.fingerprint(model),
                    classifier=identities.fingerprint(self.frozen.target_clf) if self.mode == 'sam2' else None,
                    classes=getattr(self.yolo, 'names', None) if self.mode == 'yolo' else None)

    def preview(self, rgb):
        if self.mode in ('tip','contrast') or (self.mode == 'yolo' and not self.options.enhance):
            return rgb.copy()
        return self.frozen._apply_enhance_pipeline(rgb)

    def predict(self, rgb):
        if self.mode == 'contrast':
            from contrast_segmentation import predict_masks
            return predict_masks(rgb,self.options),rgb.copy(),rgb
        if self.mode == 'sam2':
            return self.frozen._segment_sync_for_array(rgb, apply_filter=True)
        if self.mode == 'yolo':
            import yolo_segmentation
            source = self.preview(rgb)
            return yolo_segmentation.predict_instances(self.yolo, source, self.options, self.yolo_name), source, rgb
        from tip_segmenter_model import predict_tip_mask
        from mask_utils import split_masks_by_cc
        f, v = self.frozen, self.values
        meta = f.tipseg_meta or {}
        options = dict(input_size=int(meta.get('input_size', v['target_size_var'] or 512)),
                       device=resolve_device(meta.get('device', v['target_device_var'] or 'cpu')),
                       threshold=float(v['target_tipseg_thresh']), min_area=int(v['target_tipseg_min_area']),
                       keep_largest=bool(v['target_tipseg_keep_largest']))
        if v['tipseg_use_tiles']:
            names = ('tile_size', 'stride', 'color_guided', 'color_min_area', 'hue_low', 'hue_high',
                     'sat_min', 'val_min', 'val_brown_max', 'min_leaf_pct', 'min_stress_pct',
                     'stop_after_first', 'remove_white', 'white_sat_max', 'white_val_min',
                     'remove_green', 'green_hue_low', 'green_hue_high', 'green_sat_min', 'green_val_min')
            extra = {name: v['tipseg_'+name] for name in names}
            mask = f._tipseg_sliding_window(rgb, **options, **extra)
        else:
            mask = predict_tip_mask(f.tipseg_model, rgb, **options)
            if mask is not None and mask.any() and v['tipseg_remove_white']:
                mask &= ~f._tipseg_white_mask(rgb, sat_max=v['tipseg_white_sat_max'], val_min=v['tipseg_white_val_min'])
            if mask is not None and mask.any() and v['tipseg_remove_green']:
                mask &= ~f._tipseg_green_mask(rgb, hue_low=v['tipseg_green_hue_low'], hue_high=v['tipseg_green_hue_high'],
                    sat_min=v['tipseg_green_sat_min'], val_min=v['tipseg_green_val_min'])
        masks = split_masks_by_cc([dict(segmentation=np.asarray(mask, np.uint8))],
                                  min_area=max(1, options['min_area'])) if mask is not None and mask.any() else []
        for item in masks:
            item['bbox'], item['area'] = f._bbox_area_from_mask(item['segmentation'])
        if options['keep_largest'] and masks:
            masks = [max(masks, key=lambda item: item['area'])]
        for item in masks:
            item['meta'] = dict(source='tipseg')
        return masks, rgb.copy(), rgb
