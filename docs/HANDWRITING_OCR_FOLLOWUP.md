# Newer Handwriting OCR Comparison

**App follow-up:** a review-first PP-OCRv6 workflow is now implemented.
See [reviewed text naming](TEXT_LABEL_WORKFLOW.md). The crop-only benchmark
below remains historical evidence, not an end-to-end naming accuracy claim.

## Decision

Do **not** drop OCR based on the original TrOCR/EasyOCR results. PP-OCRv6
medium is substantially more useful on these specimen IDs: **9/12 exact
matches**, versus Apple Vision's 4/12, using the same original text crops.
However, do **not** add unattended automatic naming yet. Its three remaining
errors would attach incorrect specimen identities to measurements.

A reasonable next feature would suggest names, require confirmation/editing,
and leave missing/ambiguous labels unassigned. Evaluate new held-out images
and handwriting styles before considering automatic acceptance. This small
model-selection pilot is not an independent generalization benchmark.

## Fixed Inputs And Scoring

The original `experiments/handwriting_samples.json` was retained unchanged:
12 handwritten labels from the same three repository photos, the same
full-resolution boxes, the same 90-degree rotations, and one blank-paper
control. Both the original `raw` crop and the previously defined `tight` ink
crop were tested uniformly. No crop-by-crop selection of whichever result
happens to match the expected answer is reported as an automatic pipeline.

`experiments/compare_handwriting_ocr.py` verifies the actual crop pixel hashes,
crop/rotation parameters, scoring references, variants and coverage before
combining results. It rejects duplicate predictions, mismatched references,
changed pixels, incomplete coverage and paths outside source reports.

No expected IDs, filenames, candidate word lists or character allowlists were
passed to any of the new recognizers. LightOnOCR received an image-only
transcription request, following its model card, with greedy generation and
32 new tokens maximum. Reference labels were used only for scoring.

## Real Results - 2026-11-30

These are **exact plain-string matches** to the reference label, not a
publisher's benchmark or a calibrated probability of future success.

| Recognizer | Original crop | Tighter ink crop | Blank-paper output |
| --- | --- | --- | --- |
| TrOCR base handwritten (baseline) | 1/12 | 0/12 | `The New York Times` |
| EasyOCR English (baseline) | 1/12 | 1/12 | `'` |
| Apple Vision (baseline) | 4/12 | 4/12 | empty |
| PP-OCRv5 server | 6/12 | 8/12 | `-` |
| PP-OCRv5 English mobile | 5/12 | 5/12 | empty |
| **PP-OCRv6 medium** | **9/12** | 8/12 | empty |
| LightOnOCR-2-1B | 2/12 | 5/12 | empty |

All new runs completed 26 recognition attempts: 13 crops x two variants.
Four new recognizers therefore contributed 104 actual inference results.
Case/whitespace-normalized scores and raw character error rates are also
recorded in JSON, separately from the exact results above.

PP-OCRv6 medium's original-crop errors were:

| Reference | Actual prediction | Engine score |
| --- | --- | --- |
| A6 | `Alo` | approximately 0.656 |
| B6 | `Ble` | approximately 0.964 |
| C6 | `Cle` | approximately 0.913 |

The looping handwritten six remains ambiguous. Importantly, a high engine
score does **not** guarantee a correct ID; simply setting a high threshold
would not reliably eliminate these errors. Tighter cropping also changed a
correct A1 to `AI`. The original crop is the better fixed PP-OCRv6 pipeline
in this pilot, rather than always trimming more aggressively.

LightOnOCR often generated document-style math markup, such as `$A1$`,
`$C_1$` and Greek-letter interpretations, instead of plain label strings.
Some letter/digit content was therefore more useful than its strict
plain-string score suggests. We did not strip arbitrary markup, reinterpret
Greek letters or repair IDs to improve the reported numbers. It is not the
best drop-in plain-label recognizer in this experiment.

## Standalone Test Tools

The existing recognition-only CLI now accepts `paddle-v5`, `paddle-en`,
`paddle-v6` and `lighton`, in addition to the original engines. The new engines
are lazy imports used only by this experiment, not the main app. Default
loading is cache-only; use `--download-models` to permit first-time model
downloads. Paddle's model-host connectivity probe is disabled and cached
models are loaded with an explicit model directory.

Paddle and LightOnOCR require **different isolated test environments**; do
not install their dependencies into `base`, the app environment, or the old
TrOCR test environment. The code and requirements are not added to either
production app requirements file or the app's complete Conda environment.

From the repository root on this Mac, create a standalone Paddle test venv:

```bash
conda activate plant-segmenter
python -m venv .venv-ocr-paddle
source .venv-ocr-paddle/bin/activate
python -m pip install -r requirements-ocr-paddle-test.txt
python experiments/handwriting_ocr.py \
  --models paddle-v5 paddle-en paddle-v6 --variants raw tight \
  --output ocr_test_results/my-modern-paddle --download-models
deactivate
```

This venv does not inherit app packages and does not require PyTorch. Its
PaddlePaddle CPU runtime is separate from the app's Torch stack.

For optional LightOnOCR comparison, use a separate venv that reads the app's
already matched Torch/Torchvision packages but installs Transformers 5 locally:

```bash
conda activate plant-segmenter
python -m venv --system-site-packages .venv-ocr-lighton
source .venv-ocr-lighton/bin/activate
python -m pip install -r requirements-ocr-lighton-test.txt
python experiments/handwriting_ocr.py \
  --models lighton --variants raw tight \
  --output ocr_test_results/my-modern-lighton --download-models
deactivate
```

Use new output directories for repeats. Omit the download flag once cached.
The cache is `~/.cache/plant-segmenter/ocr`, outside the repository. Images
are processed locally, not uploaded to a hosted inference API. Model weights
and generated test reports remain out of Git.

Merge existing results without any OCR inference/dependencies in the app:

```bash
python experiments/compare_handwriting_ocr.py \
  ocr_test_results/handwriting-pilot/report.json \
  ocr_test_results/modern-paddle/report.json \
  ocr_test_results/modern-lighton/report.json \
  --output ocr_test_results/my-comparison
```

The local verified combined report is under
`ocr_test_results/handwriting-comparison-v2/`, with `review.html`,
`report.json`, `predictions.csv` and identical crop copies. The original
pilot report was preserved. The comparison covers 182 saved predictions:
78 baseline plus 104 new results. These are recognition-only tests, not
full-image detection, orientation estimation or nearest-mask assignment.

## Runtime And Isolation

Tested versions: PaddlePaddle 3.3.1, PaddleOCR 3.7.0, PaddleX 3.7.2;
LightOnOCR-2-1B through Transformers 5.24.1, using the official safetensors
checkpoint. Model and package provenance are saved in the result JSON.

All reported new results were generated on CPU. An initial LightOnOCR MPS
attempt hit a native macOS 14.3 API compatibility error and its isolated test
process aborted. The test was rerun successfully on CPU; the reusable
LightOn reader deliberately uses CPU. No production device defaults or
settings were changed, and this is not a claimed MPS fix.

The app's package metadata/records were fingerprinted before installation.
The new dependencies were installed in separate test venvs, never in the
working app or `base`. Afterward, the original SAM2 bundle was loaded through
the real GUI and its Segment action returned six masks. Real YOLO CPU
inference on its bundled bus sample also returned six masks. Model loading
and inference were not mocked; only test dialogs were supplied/captured.
The existing app's dependency check remained successful.

The before/after comparison found **zero changes among 242 app package
metadata/record files**; no Paddle or Transformers package was installed in
that environment. All **311 regression tests passed**, including 22 focused
OCR adapter/comparison tests. The focused tests use fake readers to verify
cache-only guards, named CPU model selection, BGR conversion, result counts,
separate-environment errors and fair-report merging; these are distinct
from the real model runs above.

The generated combined folder also includes `comparison.png` and
`comparison-preview.jpg`, rendered from the raw original-crop results for
Apple Vision, PP-OCRv5 and PP-OCRv6. No automatic naming was enabled and no
production app source/settings were changed. Nothing was staged, committed
or pushed for this experiment.

## Primary References

- [PP-OCRv6 introduction](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html)
- [PaddleOCR text-recognition API and model list](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html)
- [Official LightOnOCR-2-1B model card and usage](https://huggingface.co/lightonai/LightOnOCR-2-1B)
