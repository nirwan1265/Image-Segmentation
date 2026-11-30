"""Optional YOLO instance-segmentation adapter, independent of SAM2/Tkinter.

Ultralytics is imported only when a local YOLO checkpoint is explicitly loaded.
All public images are RGB; output masks/bounds use the original image canvas.
"""

from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import os
import re
import tempfile
from urllib.request import Request, urlopen
import zipfile

import cv2
import numpy as np


MODEL_CATALOG = {
    f'YOLO11 {label}': f'yolo11{size}-seg.pt'
    for size, label in (('n', 'Nano'), ('s', 'Small'), ('m', 'Medium'),
                        ('l', 'Large'), ('x', 'Extra large'))
}
ASSET_BASE = 'https://github.com/ultralytics/assets/releases/download/v8.3.0'
DEFAULT_CACHE = Path.home() / '.cache' / 'plant-segmenter' / 'yolo'
INSTALL_HINT = 'python -m pip install -r requirements-yolo.txt'


class DownloadCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class YoloOptions:
    confidence: float = .25
    iou: float = .7
    image_size: int = 640
    max_detections: int = 100
    min_area: int = 20
    device: str = 'cpu'
    classes: tuple[int, ...] | None = None
    retina_masks: bool = True
    enhance: bool = False

    def validate(self):
        if not 0 < self.confidence <= 1:
            raise ValueError('YOLO confidence must be greater than 0 and at most 1.')
        if not 0 < self.iou <= 1:
            raise ValueError('YOLO NMS IoU must be greater than 0 and at most 1.')
        if not 32 <= self.image_size <= 4096 or self.image_size % 32:
            raise ValueError('YOLO image size must be a multiple of 32, from 32 to 4096.')
        if not 1 <= self.max_detections <= 1000 or self.min_area < 0:
            raise ValueError('Use 1-1000 maximum objects and a non-negative minimum area.')
        if not re.fullmatch(r'(cpu|mps|cuda(?::\d+)?|\d+)', self.device):
            raise ValueError('YOLO device must be cpu, mps, cuda, cuda:0, or a GPU index.')
        if self.classes is not None and (not self.classes or any(c < 0 for c in self.classes)):
            raise ValueError('Class IDs must be non-negative integers, or leave the field empty.')
        return self


def parse_classes(text):
    if not str(text).strip():
        return None
    parts = str(text).split(',')
    if any(not re.fullmatch(r'\s*\d+\s*', part) for part in parts):
        raise ValueError('Enter comma-separated class IDs, for example 0,2,5; or leave blank for all.')
    return tuple(dict.fromkeys(int(part) for part in parts))


def require_ultralytics():
    try:
        version = metadata.version('ultralytics')
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f'YOLO is optional and is not installed.\n{INSTALL_HINT}\n'
                           'Use the same Python environment that launches this app.') from exc
    match = re.match(r'(\d+)\.(\d+)\.(\d+)', version)
    if not match or not (8, 3, 0) <= tuple(map(int, match.groups())) < (9, 0, 0):
        raise RuntimeError(f'Ultralytics {version} is installed; this adapter needs 8.3+ (8.x).\n'
                           f'{INSTALL_HINT}\nSAM2 does not require this upgrade.')
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f'Could not import the optional YOLO runtime: {exc}\n{INSTALL_HINT}') from exc
    return YOLO


def load_local_model(path):
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise FileNotFoundError(f'YOLO checkpoint not found: {file}\n'
                                'Browse for a local file, or use Download first.')
    if file.suffix.lower() != '.pt':
        raise ValueError('Select a trusted Ultralytics segmentation checkpoint (.pt).')
    factory = require_ultralytics()
    from batch_resume import digest_file
    checkpoint_hash = digest_file(file)
    model = factory(str(file))
    if getattr(model, 'task', None) != 'segment':
        raise ValueError('This is not a YOLO instance-segmentation model. '
                         'Use a -seg.pt checkpoint or your trained segmentation best.pt, not a detector.')
    if digest_file(file) != checkpoint_hash:
        raise ValueError('YOLO checkpoint changed while loading. Load it again before predicting.')
    model._plant_segmenter_checkpoint_sha256 = checkpoint_hash
    return model


def download_model(preset, directory, progress=None, cancelled=None):
    """Explicit, bounded HTTPS download; never leaves a partial final checkpoint."""
    if preset not in MODEL_CATALOG:
        raise ValueError('Choose a model from the official segmentation download list.')
    folder = Path(directory).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / MODEL_CATALOG[preset]
    if target.exists():
        if target.is_file() and zipfile.is_zipfile(target):
            return target
        raise ValueError(f'An invalid/incomplete file already exists at {target}. '
                         'Choose another folder or remove that file before downloading again.')
    temporary = None
    try:
        request = Request(f'{ASSET_BASE}/{target.name}', headers={'User-Agent': 'PlantSegmenter/1.0'})
        with urlopen(request, timeout=30) as response, \
                tempfile.NamedTemporaryFile(dir=folder, prefix=target.name + '.', suffix='.part', delete=False) as out:
            temporary = Path(out.name)
            total = int(response.headers.get('Content-Length') or 0)
            limit = 512 * 1024 * 1024
            if total > limit:
                raise ValueError('Download exceeds the 512 MiB model-size safety limit.')
            count = 0
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise DownloadCancelled('YOLO download cancelled.')
                block = response.read(256 * 1024)
                if not block:
                    break
                count += len(block)
                if count > limit:
                    raise ValueError('Download exceeds the 512 MiB model-size safety limit.')
                out.write(block)
                if progress:
                    progress(count, total)
        if not count or (total and count != total):
            raise IOError('Model download was incomplete; please retry.')
        if not zipfile.is_zipfile(temporary):
            raise ValueError('The download is not a valid PyTorch checkpoint archive.')
        if cancelled is not None and cancelled.is_set():
            raise DownloadCancelled('YOLO download cancelled.')
        os.replace(temporary, target)
        return target
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'numpy'):
        value = value.numpy()
    return np.asarray(value)


def _restore_mask(mask, height, width):
    if mask.shape != (height, width):
        # Non-retina masks include letterbox padding: remove it before resizing.
        mh, mw = mask.shape
        gain = min(mh / height, mw / width)
        pad_x = (mw - width * gain) / 2
        pad_y = (mh - height * gain) / 2
        left, right = round(pad_x - .1), mw - round(pad_x + .1)
        top, bottom = round(pad_y - .1), mh - round(pad_y + .1)
        mask = mask[top:bottom, left:right]
        if not mask.size:
            raise ValueError('YOLO returned an invalid empty mask canvas.')
        mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    return mask > .5


def result_to_masks(result, original_shape, min_area=0, model_name=''):
    height, width = original_shape[:2]
    if tuple(result.orig_shape) != (height, width):
        raise ValueError('YOLO returned results for a different image size.')
    if result.masks is None:
        return []
    data = _numpy(result.masks.data)
    scores = _numpy(result.boxes.conf).reshape(-1)
    classes = _numpy(result.boxes.cls).reshape(-1)
    if data.ndim != 3 or len(data) != len(scores) or len(data) != len(classes):
        raise ValueError('YOLO mask, confidence, and class counts do not match.')
    names = result.names
    output = []
    for raw, score, cls in zip(data, scores, classes):
        binary = _restore_mask(raw, height, width)
        area = int(binary.sum())
        if not area or area < min_area:
            continue
        class_id = int(cls)
        name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        output.append({
            'segmentation': binary,
            'area': area,
            'bbox': list(cv2.boundingRect(binary.astype(np.uint8))),
            'meta': {'source': 'yolo', 'class_id': class_id, 'class_name': str(name),
                     'confidence': float(score), 'model': str(model_name)},
        })
    return output


def predict_instances(model, rgb, options, model_name=''):
    options.validate()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('YOLO input must be an H x W x 3 uint8 RGB image.')
    if options.classes is not None:
        names = model.names
        valid = set(names) if isinstance(names, dict) else set(range(len(names)))
        if not set(options.classes).issubset(valid):
            raise ValueError('One or more class IDs are not present in this loaded model. Check Classes.')
    device = options.device
    if device == 'cuda':
        device = '0'
    elif device.startswith('cuda:'):
        device = device.split(':')[1]
    # Ultralytics treats numpy inputs as BGR. Do not change the source RGB array.
    try:
        results = model.predict(source=np.ascontiguousarray(rgb[..., ::-1]),
                                conf=options.confidence, iou=options.iou,
                                imgsz=options.image_size, device=device,
                                max_det=options.max_detections,
                                classes=list(options.classes) if options.classes else None,
                                retina_masks=options.retina_masks, save=False,
                                save_txt=False, verbose=False)
    except (RuntimeError, ImportError) as exc:
        if 'torchvision::nms' in str(exc) or 'custom C++ ops' in str(exc):
            raise RuntimeError('YOLO needs compatible PyTorch and Torchvision packages in the same environment. '
                               'This environment has missing/incompatible Torchvision operators. '
                               'See the README YOLO troubleshooting section; do not replace your working SAM2 '
                               'environment blindly.\n' + str(exc)) from exc
        raise
    if len(results) != 1:
        raise ValueError('Expected one YOLO result for one image.')
    return result_to_masks(results[0], rgb.shape, options.min_area, model_name)
