# Handwriting Recognition Pilot

**Follow-up:** newer models have now been tested on these identical inputs.
PP-OCRv6 medium reached 9/12 exact IDs on the original crops, without a false
blank-paper reading. See [the newer-model report](HANDWRITING_OCR_FOLLOWUP.md).
The first-round results below are preserved as the historical baseline.

## Scope - 2026-11-30

Test whether pretrained models can read the handwritten specimen names in the
existing leaf photographs **before** linking those names to nearby masks.
This is deliberately outside the production app. No segment names, masks,
model settings or working SAM2/YOLO dependencies were changed.

The eventual workflow has three separate problems: locate text, recognize its
characters, and associate each reviewed label with the correct segment.
TrOCR recognizes a supplied text line; it is not a whole-image text detector.
Reading a selected rectangle successfully would not validate automatic text
detection or nearest-leaf assignment.

## Implemented

- `experiments/handwriting_ocr.py`: standalone CPU recognition comparison.
  Optional engines are imported only when requested. No optional OCR runtime
  is imported by the main app. Model downloads require an explicit CLI flag;
  default loading is cache-only.
- `experiments/handwriting_samples.json`: full-resolution pixel boxes and
  counterclockwise rotations for 12 manually inspected labels, plus a blank
  paper control. The photos are `image_examples/example_image/A1_D1.png`, `A6_D6.png` and
  `E14_H14.png`. All selected labels are rotated 90 degrees upright before
  recognition. The user-written labels are beside the leaves in these photos.
- `requirements-ocr-test.txt`: optional dependencies for a separate experiment
  environment, not additions to the app's core or full Conda requirements.
- `review.html`, `report.json`, `predictions.csv` and the actual crop images
  are generated under a new output directory. Existing reports are never
  overwritten; partial reports persist after each recognition attempt. Engine
  load/inference errors are recorded separately from valid blank predictions.

The optional `tight` variant finds dark ink **inside an already isolated
label crop**, trims empty margins and adds a white border. It is not a text
detector for whole leaf images and is not assumed to improve recognition.

## Actual Test Results

Twelve reference IDs: A1, B1, C1, D1, A6, B6, C6, D6, E14, F14, G14, H14.
Expected labels were manually specified for scoring only. No filenames,
expected transcripts, custom word vocabulary or candidate-name list were
supplied to the recognizers. No post-hoc I/1, O/0 or punctuation repairs were
applied. Case/whitespace normalization is reported separately from exact match.

| Engine / input | Exact IDs | Ignoring case/spaces | Blank-paper output |
| --- | --- | --- | --- |
| TrOCR / original crop | 1/12 | 1/12 | `The New York Times` |
| TrOCR / tighter ink crop | 0/12 | 2/12 | `The New York Times` |
| EasyOCR / original crop | 1/12 | 1/12 | `'` |
| EasyOCR / tighter ink crop | 1/12 | 1/12 | `'` |
| Apple Vision / original crop | 4/12 | 4/12 | empty |
| Apple Vision / tighter ink crop | 4/12 | 4/12 | empty |

Examples of raw mistakes include EasyOCR reading A1 as `41 ,`, TrOCR reading
D1 as `D.1`, and Apple Vision reading A6 as `Ale`. EasyOCR assigned a score
around 0.917 to its incorrect `cb` reading of C6. Scores are **not** calibrated
probabilities of a correct ID, and are not comparable between engines.

This result does not say that OCR cannot recognize handwriting generally.
These short mixed letter/digit IDs and handwriting styles are a narrow,
challenging pilot, not a representative held-out benchmark. Sentence-trained
recognition models can insert plausible words/punctuation, especially without
a real text-detection stage. The blank control makes that risk visible.
Do not select the best crop/engine result using the expected answer and call
it an automatic result. No automatic renaming is enabled.

Next: evaluate additional label-focused recognizers or collect reviewed ID
crops for domain fine-tuning; retain a held-out set of new images/writers.
A correction-first review interface would be useful even with a better model.
Then test full-image localization and one-to-one, ambiguity-aware matching
using distance from text boxes to mask boundaries rather than assuming the
nearest image center always corresponds to the right leaf.

## Run Again

See the root README's OCR pilot section for the isolated venv commands.

```bash
python experiments/handwriting_ocr.py \
  --output ocr_test_results/new-pilot \
  --models trocr easyocr apple --variants raw tight --download-models
```

Omit Apple Vision outside macOS. Omit the download flag after weights are
cached. TrOCR uses the official `microsoft/trocr-base-handwritten` safetensors
checkpoint; no untrusted custom model code is executed. Model cache defaults
to `~/.cache/plant-segmenter/ocr`, outside Git. An optional
`--easyocr-allowlist ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789` restricts only
EasyOCR's character set; it cannot resolve every ambiguous letter/digit and
is not used in the results table above.

For another photograph, copy the JSON manifest and provide its own regions:

```json
{
  "regions": [
    {
      "id": "my-label-1",
      "image": "my-photo.png",
      "box_xyxy": [100, 200, 400, 320],
      "rotate_ccw": 0,
      "expected": "A1"
    }
  ]
}
```

Image paths are relative to the manifest, not the shell's working directory.
Coordinates refer to the original stored pixel array: `[left, top, right,
bottom]`, with right/bottom exclusive. Images are not implicitly EXIF-rotated.
Use `expected: null` when the reference is unknown; an empty string is an
explicit blank control. Pass this file with `--manifest path/to/regions.json`.
Malformed/out-of-bounds/duplicate regions are rejected. Raw JSON/HTML retain
predictions unchanged; CSV guards formula-like text for spreadsheet review.

## Verification And Isolation

Real CPU inference ran in a new temporary venv with read-only access to the
permanent app environment's scientific packages. New OCR dependencies were
installed only into the test venv. The app's Torch 2.15.0, Torchvision 0.29.2,
SAM-2 1.0, Ultralytics 8.4.223 and Hugging Face Hub 2.5.0 remained installed;
the older Hub needed by Transformers was isolated to the child venv. No
Transformers, EasyOCR or PyObjC Vision package was added to the app environment.
The app's `pip check`, SAM2/YOLO imports and real Torchvision NMS check still
passed afterward. No packages were installed into `base`.

Actual OCR versions: Transformers 4.57.6; TrOCR revision
`eaacaf452b06415df8f10bb6fad3a4c11e609406`; EasyOCR 1.7.2 English recognizer
with detector disabled and no allowlist; Apple Vision accurate English text
recognition on macOS 14.3 via PyObjC 13.1, language correction disabled.
Images were processed locally. First-time weights were downloaded from their
official model hosts; no image was sent to a hosted inference API.

Twelve focused unit tests passed, with mocked readers (no downloads), covering
coordinate/rotation validation, duplicate regions, blank controls vs missing
references, non-mutating ink trimming, honest normalization/edit distance,
scoring, raw prediction retention, HTML escaping/CSV formula safety, error
reporting and output/cache collision protection. The real 78 recognition
attempts (13 crops x 3 engines x 2 variants) are separate from those tests.

The full **301-test regression suite passed on repeat**. The first full run
hit an intermittent existing folder-resume UI window-mapping assertion; the
focused 15-test module rerun and then the complete rerun both passed without
changing production app code or weakening assertions. That UI timing issue
is not claimed to have been fixed by this OCR experiment.

The local pilot artifacts are under `ocr_test_results/handwriting-pilot/`,
including the HTML review and a compact `comparison.png` / preview figure
rendered directly from the raw results. Generated artifacts and all model
weights remain out of Git. No commit/push was requested for this experiment.

## Primary References

- [Microsoft TrOCR handwritten model](https://huggingface.co/microsoft/trocr-base-handwritten)
- [TrOCR documentation](https://huggingface.co/docs/transformers/model_doc/trocr)
- [EasyOCR Reader and recognize API](https://www.jaided.ai/easyocr/documentation/)
- [Apple Vision text recognition](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)
