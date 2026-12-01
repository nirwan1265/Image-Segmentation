"""Merge OCR experiment reports only after verifying identical inputs/references."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

from handwriting_ocr import summarize, write_report


def crop_fingerprint(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def merge_reports(inputs, output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory; comparison reports are never overwritten.')
    references, fingerprints, crops, rows, engines, sources, predictions = {}, {}, {}, [], {}, [], set()
    engine_cases = {}
    for name in inputs:
        source = Path(name).resolve()
        report = json.loads(source.read_text(encoding='utf-8'))
        sources.append(str(source))
        cases = set()
        for row in report['rows']:
            key = (row['id'], row['variant'])
            cases.add(key)
            reference = (tuple(row['box_xyxy']), row['rotate_ccw'], row['expected'])
            crop = (source.parent/row['crop']).resolve()
            if not crop.is_relative_to(source.parent):
                raise ValueError('A crop path escapes its source report directory.')
            fingerprint = crop_fingerprint(crop)
            if key in references:
                if references[key] != reference or fingerprints[key] != fingerprint:
                    raise ValueError(f'{key}: crop pixels or scoring references differ between reports.')
            else:
                references[key], fingerprints[key], crops[key] = reference, fingerprint, crop
            prediction = (row['engine'], *key)
            if prediction in predictions:
                raise ValueError(f'Duplicate prediction: {prediction}')
            predictions.add(prediction)
            engine_cases.setdefault(row['engine'], set()).add(key)
            rows.append(dict(row))
        if len(sources) == 1:
            expected_cases = cases
        elif cases != expected_cases:
            raise ValueError('Reports must cover the same crop IDs and preprocessing variants.')
        for engine, provenance in report['engines'].items():
            if engine in engines and engines[engine] != provenance:
                raise ValueError(f'{engine}: inconsistent model provenance.')
            engines[engine] = provenance
    if not rows:
        raise ValueError('No predictions to compare.')
    if any(cases != expected_cases for cases in engine_cases.values()):
        raise ValueError('Every engine must cover every crop ID and preprocessing variant.')
    output.mkdir(parents=True); (output/'crops').mkdir()
    names = {}
    for index, (key, crop) in enumerate(crops.items(), 1):
        target = f'crops/{index:04d}.png'
        shutil.copyfile(crop, output/target)
        names[key] = target
    for row in rows:
        row['crop'] = names[(row['id'], row['variant'])]
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_reports=sources,
        mode='Same-crop recognition comparison only; no label matching or mask renaming',
        input_pixels_and_references_verified=True, engines=engines, rows=rows, summary=summarize(rows))
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path, help='Paths to report.json from separate environments.')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        report = merge_reports(args.reports, args.output)
    except Exception as exc:
        parser.exit(1, f'Comparison failed: {exc}\n')
    print(json.dumps(report['summary'], indent=2))
    print('Review:', args.output.resolve()/'review.html')


if __name__ == '__main__':
    main()
