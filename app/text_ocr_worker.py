"""Standalone PP-OCRv6 subprocess. Never imports the app's PyTorch/SAM2/YOLO."""

import argparse
import json
import os
from pathlib import Path
import uuid

import numpy as np
from PIL import Image

MODELS = dict(text_detection='PP-OCRv6_medium_det', text_recognition='PP-OCRv6_medium_rec',
              textline_orientation='PP-LCNet_x1_0_textline_ori')


def pipeline(cache, download=False):
    cache = Path(cache).expanduser().resolve()
    os.environ['PADDLE_PDX_CACHE_HOME'] = str(cache/'paddlex')
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
    os.environ['PADDLE_PDX_MODEL_SOURCE'] = 'BOS'
    options = dict(device='cpu', enable_mkldnn=False, cpu_threads=4,
        use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True,
        text_rec_score_thresh=0., text_det_limit_side_len=2048, text_det_limit_type='max')
    for key, name in MODELS.items():
        directory = cache/'paddlex/official_models'/name
        ready = all((directory/file).is_file() for file in ('inference.json', 'inference.pdiparams', 'inference.yml'))
        if not ready and not download:
            raise FileNotFoundError(f'{name} is not cached. Use Download OCR models in the app first.')
        options[key+'_model_name'] = name
        if ready:
            options[key+'_model_dir'] = str(directory)
    from paddleocr import PaddleOCR
    return PaddleOCR(**options)


def detect(image, model):
    with Image.open(image) as source:
        rgb = source.convert('RGB')
        if rgb.width*rgb.height > 100_000_000:
            raise ValueError('OCR image exceeds 100 million pixels.')
        width, height = rgb.size
    predictions = list(model.predict(input=str(image)))
    if len(predictions) != 1:
        raise RuntimeError('OCR did not return exactly one image result.')
    result = predictions[0]
    texts, scores, polygons = result['rec_texts'], result['rec_scores'], result['rec_polys']
    if not len(texts) == len(scores) == len(polygons) or len(texts) > 2000:
        raise RuntimeError('Invalid or excessive OCR detections.')
    labels = []
    for text, score, polygon in zip(texts, scores, polygons):
        points = np.asarray(polygon, np.float64)
        if points.shape != (4, 2) or not np.isfinite(points).all() or not np.isfinite(score):
            raise RuntimeError('OCR returned invalid text geometry or score.')
        points[:, 0] = np.clip(points[:, 0], 0, width-1)
        points[:, 1] = np.clip(points[:, 1], 0, height-1)
        labels.append(dict(id=uuid.uuid4().hex, text=str(text), raw_text=str(text),
            score=float(score), polygon=points.tolist(), mode='ignore', model=MODELS['text_recognition']))
    return dict(width=width, height=height, labels=labels, model=MODELS['text_recognition'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--download-models', action='store_true')
    args = parser.parse_args()
    try:
        model = pipeline(args.cache, args.download_models)
        result = detect(args.image, model) if args.image else dict(models_ready=True, models=MODELS)
    except Exception as exc:
        result = dict(error=f'{type(exc).__name__}: {exc}')
        args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        raise SystemExit(1)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
