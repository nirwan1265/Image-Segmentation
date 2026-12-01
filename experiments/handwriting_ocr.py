"""Recognition-only OCR benchmark. Does not detect text or rename any masks.

Inputs are explicitly selected full-resolution text rectangles with optional
human transcripts. Transcripts are used for scoring only, never as model hints.
"""

import argparse
import csv
from datetime import datetime, timezone
import html
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_ID = 'microsoft/trocr-base-handwritten'
DEFAULT_CACHE = Path.home()/'.cache/plant-segmenter/ocr'
PADDLE_MODELS = {
    'paddle-v5': 'PP-OCRv5_server_rec',
    'paddle-en': 'en_PP-OCRv5_mobile_rec',
    'paddle-v6': 'PP-OCRv6_medium_rec',
}
LIGHTON_MODEL_ID = 'lightonai/LightOnOCR-2-1B'
ENGINES = ['trocr', 'easyocr', 'apple', *PADDLE_MODELS, 'lighton']


def normalize(text):
    """Ignore case/whitespace only: never substitute I/1, O/0 or punctuation."""
    return ''.join(text.split()).casefold()


def edit_distance(first, second):
    row = list(range(len(second)+1))
    for i, char in enumerate(first, 1):
        next_row = [i]
        for j, other in enumerate(second, 1):
            next_row.append(min(next_row[-1]+1, row[j]+1, row[j-1]+(char != other)))
        row = next_row
    return row[-1]


def load_regions(manifest):
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text(encoding='utf-8'))['regions']
    if not isinstance(records, list) or not 1 <= len(records) <= 1000:
        raise ValueError('Provide 1-1000 text regions.')
    regions, identifiers = [], set()
    for index, record in enumerate(records, 1):
        identifier = str(record.get('id', index))
        if identifier in identifiers:
            raise ValueError('Duplicate region ID: '+identifier)
        identifiers.add(identifier)
        path = (manifest.parent/record['image']).resolve()
        with Image.open(path) as image:
            width, height = image.size
        if width*height > 100_000_000:
            raise ValueError(f'{path.name}: image exceeds 100 million pixels.')
        box = record['box_xyxy']
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError(identifier+': box_xyxy needs four integer pixel coordinates.')
        left, top, right, bottom = box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(identifier+': crop lies outside the original image.')
        rotation = record.get('rotate_ccw', 0)
        if type(rotation) is not int or rotation not in (0, 90, 180, 270):
            raise ValueError(identifier+': use 0/90/180/270 degrees counterclockwise.')
        expected = record.get('expected')
        if expected is not None and not isinstance(expected, str):
            raise ValueError(identifier+': expected must be a string or null.')
        regions.append(dict(id=identifier, image=str(path), box_xyxy=box,
                            rotate_ccw=rotation, expected=expected))
    return regions


def crop_region(region):
    # Coordinates refer to pixels as stored, with no implicit EXIF rotation.
    with Image.open(region['image']) as image:
        return image.convert('RGB').crop(region['box_xyxy']).rotate(region['rotate_ccw'], expand=True)


def tight_ink_crop(image):
    """Experimental dark-ink trimming for already isolated labels, not detection."""
    gray = np.asarray(image.convert('L'))
    ink = (gray < 110).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    kept = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 12]
    if not kept:
        return image.copy()
    ys, xs = np.where(np.isin(labels, kept))
    box = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
    return ImageOps.expand(image.crop(box), border=20, fill='white')


def make_reader(engine, cache, download, allowlist=None):
    """Return a local recognizer plus provenance, without importing optional engines at startup."""
    if engine in PADDLE_MODELS:
        model_name = PADDLE_MODELS[engine]
        directory = cache/'paddlex/official_models'/model_name
        complete = all((directory/name).is_file() for name in
                       ('inference.json', 'inference.pdiparams', 'inference.yml'))
        if not complete and not download:
            raise FileNotFoundError(f'{model_name} is not cached. Use --download-models once in the Paddle test environment.')
        # These variables affect only this standalone experiment process.
        # Disable host probing even when the caller requires cache-only loading.
        os.environ['PADDLE_PDX_CACHE_HOME'] = str(cache/'paddlex')
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        os.environ['PADDLE_PDX_MODEL_SOURCE'] = 'BOS'
        from paddleocr import TextRecognition
        options = dict(model_name=model_name, device='cpu', enable_mkldnn=False, cpu_threads=4)
        if complete:
            options['model_dir'] = str(directory)
        model = TextRecognition(**options)
        def recognize(image):
            # Paddle's ndarray input follows OpenCV's BGR convention.
            pixels = np.asarray(image.convert('RGB'))[:, :, ::-1].copy()
            predictions = list(model.predict(input=pixels, batch_size=1))
            if len(predictions) != 1:
                raise RuntimeError('Paddle recognition did not return exactly one crop result.')
            return str(predictions[0]['rec_text']), [float(predictions[0]['rec_score'])]
        return recognize, dict(model=model_name, paddlepaddle=metadata.version('paddlepaddle'),
                               paddleocr=metadata.version('paddleocr'), device='cpu', model_directory=str(directory))
    if engine == 'lighton':
        import torch
        try:
            from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
        except ImportError as exc:
            raise RuntimeError('LightOnOCR needs Transformers 5 in a separate environment; '
                               'use requirements-ocr-lighton-test.txt, not the original TrOCR environment.') from exc
        # CPU avoids the native MPS crash observed on this macOS 14.3 system.
        model = LightOnOcrForConditionalGeneration.from_pretrained(LIGHTON_MODEL_ID,
            cache_dir=cache/'lighton', local_files_only=not download, use_safetensors=True,
            dtype=torch.float32, attn_implementation='eager').to('cpu').eval()
        processor = LightOnOcrProcessor.from_pretrained(LIGHTON_MODEL_ID,
            cache_dir=cache/'lighton', local_files_only=not download)
        def recognize(image):
            conversation = [{'role': 'user', 'content': [{'type': 'image', 'image': image}]}]
            inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors='pt')
            inputs = {name: value.to(device='cpu', dtype=torch.float32) if value.is_floating_point()
                      else value.to('cpu') for name, value in inputs.items()}
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            text = processor.decode(tokens[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            return text, []
        return recognize, dict(model=LIGHTON_MODEL_ID, revision=getattr(model.config, '_commit_hash', None),
            transformers=metadata.version('transformers'), device='cpu', dtype='float32',
            prompt='image-only transcription; no names or vocabulary supplied', max_new_tokens=32)
    if engine == 'trocr':
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        processor = TrOCRProcessor.from_pretrained(MODEL_ID, cache_dir=cache/'huggingface/hub',
            local_files_only=not download, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID, cache_dir=cache/'huggingface/hub',
            local_files_only=not download, use_safetensors=True).eval().to('cpu')
        def recognize(image):
            values = processor(images=image, return_tensors='pt').pixel_values
            with torch.inference_mode():
                tokens = model.generate(values, max_new_tokens=32, num_beams=1, do_sample=False)
            return processor.batch_decode(tokens, skip_special_tokens=True)[0], []
        return recognize, dict(model=MODEL_ID, revision=getattr(model.config, '_commit_hash', None),
                               transformers=metadata.version('transformers'), device='cpu')
    if engine == 'easyocr':
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False, detector=False, recognizer=True,
            download_enabled=download, model_storage_directory=str(cache/'easyocr'),
            user_network_directory=str(cache/'easyocr/user_network'), verbose=False)
        def recognize(image):
            items = reader.recognize(np.asarray(image.convert('RGB')), detail=1,
                                     paragraph=False, allowlist=allowlist)
            return ' '.join(item[1] for item in items), [float(item[2]) for item in items]
        return recognize, dict(model='EasyOCR English recognizer', easyocr=metadata.version('easyocr'),
                               detector=False, allowlist=allowlist, device='cpu')
    if engine == 'apple':
        if sys.platform != 'darwin':
            raise RuntimeError('Apple Vision is available only on macOS.')
        import Vision
        from Foundation import NSData
        def recognize(image):
            stream = io.BytesIO(); image.convert('RGB').save(stream, format='PNG')
            payload = stream.getvalue()
            data = NSData.dataWithBytes_length_(payload, len(payload))
            request = Vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            request.setRecognitionLanguages_(['en-US'])
            request.setUsesLanguageCorrection_(False)
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, {})
            success, error = handler.performRequests_error_([request], None)
            if not success:
                raise RuntimeError(str(error))
            items = []
            for observation in request.results() or []:
                top = observation.topCandidates_(1)
                if top:
                    items.append((str(top[0].string()), float(top[0].confidence())))
            return ' '.join(item[0] for item in items), [item[1] for item in items]
        return recognize, dict(model='Apple Vision accurate text recognition', macOS=platform.mac_ver()[0],
                               pyobjc=metadata.version('pyobjc-framework-Vision'), language_correction=False)
    raise ValueError('Unknown OCR engine: '+engine)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['engine']+'/'+row['variant'], []).append(row)
    summary = {}
    for key, samples in groups.items():
        labeled = [row for row in samples if row['expected']]
        controls = [row for row in samples if row['expected'] == '']
        valid = [row for row in labeled if row['error'] is None]
        chars = sum(len(row['expected']) for row in labeled)
        summary[key] = dict(labeled_samples=len(labeled), successful_reads=len(valid),
            exact_matches=sum(row['text'] == row['expected'] for row in valid),
            case_space_matches=sum(normalize(row['text']) == normalize(row['expected']) for row in valid),
            raw_character_error_rate=(sum(edit_distance(row['expected'], row['text']) for row in valid)/chars)
                if chars and len(valid) == len(labeled) else None,
            blank_controls=len(controls), blank_false_reads=sum(bool(row['text']) for row in controls if row['error'] is None),
            errors=sum(row['error'] is not None for row in samples))
    return summary


def spreadsheet_cell(value):
    # JSON/HTML keep raw predictions; CSV quotes formula-like text for safe review.
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'"+value
    return value


def write_report(output, report):
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    columns = ['id', 'engine', 'variant', 'expected', 'text', 'scores', 'error']
    with (output/'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(columns)
        for row in report['rows']:
            writer.writerow([spreadsheet_cell(row.get(name)) for name in columns])
    escape = lambda value: html.escape(str(value))
    summaries = ''.join(f'<li><b>{escape(key)}</b>: {item["exact_matches"]}/{item["labeled_samples"]} exact; '
        f'{item["case_space_matches"]}/{item["labeled_samples"]} ignoring case/spaces; {item["errors"]} errors.</li>'
        for key, item in report['summary'].items())
    rows = []
    for row in report['rows']:
        known = row['expected'] is not None
        match = known and row['text'] == row['expected'] and row['error'] is None
        status = 'error' if row['error'] else ('match' if match else ('mismatch' if known else 'unknown'))
        rows.append(f'<tr class="{status}"><td><img src="{escape(row["crop"])}" alt="Text crop">'
            f'<small>{escape(row["id"])}</small></td><td><code>{escape(row["expected"] if known else "not provided")}</code></td>'
            f'<td>{escape(row["engine"])}<small>{escape(row["variant"])}</small></td>'
            f'<td><code>{escape(row["text"])}</code><small>{escape(row["error"] or "")}</small></td>'
            f'<td>{escape(status)}</td><td>{escape(row["scores"])}</td></tr>')
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    page += '<title>Handwriting OCR pilot</title><style>body{background:#f7f4ed;color:#182b33;font:16px Georgia,serif;margin:40px auto;max-width:1180px;padding:0 18px}h1{font-size:40px}p{line-height:1.6}table{width:100%;border-collapse:collapse;background:white}th,td{padding:14px;text-align:left;border-bottom:1px solid #dedbd3}th{background:#183e43;color:white}img{max-width:200px;max-height:92px;object-fit:contain}small{display:block;font:12px monospace;margin-top:7px;max-width:300px;overflow-wrap:anywhere}code{font-size:18px}.mismatch td:nth-child(4){background:#fff0de}.match td:nth-child(4){background:#dfefe7}.error{background:#ffdddd}.scroll{overflow-x:auto}</style>'
    page += '<h1>Read the labels.</h1><p><b>Recognition-only pilot.</b> Crops and orientations were selected manually. '
    page += 'No text detector, nearest-leaf matching or mask renaming is implemented. English/alphanumeric examples only. '
    page += 'Expected labels are for scoring only; they are never passed to the recognizers.</p>'
    page += '<ul>'+summaries+'</ul><p>Raw predictions are shown unchanged. Case/space scoring does not fix I/1, O/0 or punctuation. '
    page += 'Engine scores are not comparable across models and are not probabilities of a correct label. '
    page += 'The tight-ink variant is experimental and can make recognition worse. Blank controls are scored separately.</p>'
    page += '<div class="scroll"><table><thead><tr><th>Crop</th><th>Expected</th><th>Engine / input</th><th>Raw prediction</th><th>Exact match</th><th>Engine scores</th></tr></thead><tbody>'
    page += ''.join(rows)+'</tbody></table></div></html>'
    (output/'review.html').write_text(page, encoding='utf-8')


def run(manifest, output, engines, variants, cache=DEFAULT_CACHE, download=False, allowlist=None):
    regions = load_regions(manifest)
    output, cache = Path(output).resolve(), Path(cache).expanduser().resolve()
    if output.exists():
        raise ValueError('Use a new output directory; existing reports are never overwritten.')
    if output == cache or output in cache.parents or cache in output.parents:
        raise ValueError('Keep model cache and report output separate.')
    output.mkdir(parents=True); (output/'crops').mkdir(); cache.mkdir(parents=True, exist_ok=True)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), manifest=str(Path(manifest).resolve()),
        mode='manual text crops only; no text detection or segment naming', python=sys.version,
        engines={}, rows=[], summary={})
    for engine in engines:
        reader, load_error = None, None
        try:
            reader, provenance = make_reader(engine, cache, download, allowlist)
            report['engines'][engine] = provenance
        except Exception as exc:
            load_error = f'{type(exc).__name__}: {exc}'
            report['engines'][engine] = dict(error=load_error)
        for index, region in enumerate(regions, 1):
            for variant in variants:
                image = crop_region(region)
                if variant == 'tight': image = tight_ink_crop(image)
                name = f'crops/{index:04d}-{variant}.png'; image.save(output/name)
                text, scores, error = '', [], load_error
                start = time.monotonic()
                if reader:
                    try: text, scores = reader(image)
                    except Exception as exc: error = f'{type(exc).__name__}: {exc}'
                report['rows'].append(dict(**region, engine=engine, variant=variant, text=text,
                    scores=scores, error=error, crop=name, seconds=round(time.monotonic()-start, 4)))
                report['summary'] = summarize(report['rows']); write_report(output, report)
                print(f'{engine}/{variant} {region["id"]}: {text!r}'+(' ERROR: '+error if error else ''), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('handwriting_samples.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=ENGINES, default=['easyocr'])
    parser.add_argument('--variants', nargs='+', choices=['raw', 'tight'], default=['raw'])
    parser.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--download-models', action='store_true', help='Allow explicit first-time model downloads; images stay local.')
    parser.add_argument('--easyocr-allowlist', help='Optional character restriction for EasyOCR only; not autocorrection.')
    args = parser.parse_args()
    if any(engine in ('trocr', 'easyocr', 'lighton') for engine in args.models):
        import torch
        torch.set_num_threads(4)
    try:
        report = run(args.manifest, args.output, list(dict.fromkeys(args.models)), list(dict.fromkeys(args.variants)),
                     args.cache_dir, args.download_models, args.easyocr_allowlist)
    except Exception as exc:
        parser.exit(1, f'OCR pilot failed: {exc}\n')
    print('Review:', args.output.resolve()/'review.html')
    raise SystemExit(1 if any(row['error'] for row in report['rows']) else 0)


if __name__ == '__main__':
    main()
