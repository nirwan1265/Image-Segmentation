# Reviewed Text Labels - Implementation Log

Date: 2026-11-30. OCR and folder-review implementation/verification log.
Publication was requested separately after validation; model weights and
runtime environments remain local and ignored.

## Scope

Optional full-image PP-OCRv6 detection/recognition, human correction, and
conservative naming of nearby individual masks. The writing does not need a
SAM2/YOLO segmentation. The feature does not train a new handwriting model,
approve text based on confidence, or rename every region in an image.

## Workflow

1. Open an image; enable Setup > Text labels > Image has text labels.
2. Open Review text. Download the optional OCR models explicitly once, then Detect + read text.
3. Review every candidate: Use corrected name, Exclude text only, or Ignore false detection. Merge split pieces or draw missed boxes when necessary. Unreviewed candidates can be explicitly ignored together.
4. Confirm the list; Segment with reviewed labels. Review actions are mandatory even for a score of 1.0.
5. Inspect the nearest-segment column and Regions names. If necessary, select one text row and a nearby mask and confirm that specific pair. Or correct masks, then Reapply nearest names.
6. Save masks/outputs normally. Named files, phenotype CSVs, annotation cards, bundle metadata and standalone review JSON preserve the result.

The checkbox starts off, is maintained per image, and is not enabled by
restoring global settings. With it off, no OCR interpreter is required and
no OCR process is started. Cancel only stops the feature's own subprocess;
stale results from a previous image or a cancelled job do not replace review.

## Architecture And Isolation

| File | Responsibility |
| --- | --- |
| `app/text_labels.py` | Native review window, per-image state, canvas boxes, explicit review gates, subprocess lifecycle, save/load, manual nearby pairing |
| `app/text_ocr_worker.py` | Independent CPU PaddleOCR process, explicit cached models, original-image-coordinate JSON protocol |
| `app/text_label_geometry.py` | Polygon validation, text-only proposal filtering, distance-limited mutual-nearest matching, transactional assignments |
| `environment-ocr.yml` / `requirements-ocr-worker.txt` | Independent optional Python 3.11 OCR runtime, not an app/PyTorch dependency |
| `app/gui_app.py` / `app/yolo_panel.py` | Review before single-image segmentation; naming after successful SAM2, U-Net or YOLO publication |
| `app/export_names.py` / `app/mask_exports.py` | Safe unique filenames, name provenance, bundle/CSV restoration |
| `app/phenotype_measurements.py` / `app/batch_phenotypes.py` | Corrected labels alongside numeric phenotype rows; spreadsheet-safe text |
| `app/measurement_overlay.py` / `app/workspace_ui.py` | Names in measurement cards and region inspector |
| `app/folder_exports.py` | Per-image folder review gate, approved export, safe stop/resume, name/review fingerprint verification |

Create the optional environment from the repository root:

```bash
conda env create -f environment-ocr.yml
conda activate plant-segmenter
python app/plant_segmenter.py
```

The main app locates the sibling `plant-segmenter-ocr` Python; the reviewer
also has an explicit interpreter browser. It refuses the main app interpreter.
There is no automatic installation, model execution on settings restore, or
Paddle import in the main GUI process. App/base requirements were not changed
to accommodate Paddle. The worker uses CPU intentionally; its initial macOS
validation is not a GPU/MPS compatibility claim.

Official model names: `PP-OCRv6_medium_det`, `PP-OCRv6_medium_rec`, and
`PP-LCNet_x1_0_textline_ori`. Default cache:
`~/.cache/plant-segmenter/ocr/paddlex/official_models/`.
Document orientation correction and document unwarping are disabled to keep
returned polygons in the source image canvas. Text-line orientation is on.
All recognition results, including low scores, are suggestions only. Downloads
use Paddle's official model hosting; images are processed locally.

## Association And Safety Rules

- Distances use text quadrilaterals and actual mask pixels. A paper/background mask containing the writing is not considered a nearby leaf.
- Each label and mask can have at most one assignment. Both must be each other's nearest eligible candidate; a losing label is not forced onto another mask.
- Maximum gap defaults to 10% of image diagonal; ambiguity margin defaults to 1.5%, with a one-pixel minimum to reject exact ties. Both can be adjusted in the review window.
- Out-of-range candidates, near ties, duplicate/nested proposals and competing labels remain default-named. Manual pairing explicitly resolves a nearby ambiguity, but cannot exceed the gap cap or pair to a mask overlapping the writing.
- Before automatic naming of a newly segmented image, a mask proposal is removed if at least 60% of its area falls inside reviewed name/exclusion text regions. Ignore-mode detections have no filtering effect. This removes text-only proposals, not pixels from a genuine leaf mask.
- Image pixel hashes bind reviews to coordinates; changed image/crop/rotation needs its own review. Mask pixel hashes bind names to geometry. Edited geometry falls back to default naming until reapplied.
- Manual pairing does not revive stale index-based matches after masks have been deleted, reordered, edited or cleared. Clear assigned names also clears the review's match map.
- No name overwrites a checkpoint, source image or mask geometry. Review Save requires a separate JSON file. Duplicate/sanitized filenames are disambiguated by original mask index.
- Formula-like CSV strings are escaped for spreadsheet safety. Numeric trait strings such as `-12.5` remain numeric; raw label text remains losslessly available in JSON metadata.

## Export Contract

Unmatched filename: `<source>_0001.mask.png` (unchanged).
Named filename: `<safe-corrected-text>__0001.mask.png`.
The same prefix applies to full-canvas masks, padded masks and image crops.
Indices refer to the original region list, not the selected-export ordinal.

CSV additions: `segment_label`, `text_label_json`. JSON provenance includes
the original reading, corrected text, model, score, source-coordinate polygon,
label ID, association method, distance, and image/mask hashes. `text_review`
is also stored at bundle level. The visible small numeric region IDs remain
useful cross-references; full names appear in measurement cards. A standalone
review can be saved/loaded without any masks. Loaded reviews need confirmation.

Folder segmentation now has an optional review gate for every pending image;
see the folder follow-up below. Switching both text options off retains the
automatic backend/progress/resume/preview workflow. No unattended acceptance
of OCR suggestions or text-to-mask guesswork is added.

## Verification

Automated coverage includes text/mask distance, ambiguity/conflicts, text-only
filtering without leaf pixel changes, explicit approval, stale/cancelled
workers, dimensions, changed image/mask invalidation, merging/manual pairing,
filename safety, numeric CSV preservation, bundle/CSV round trips, settings
restore without execution, and the optional-mode folder review gate. The broader
suite also covers the existing UI, measurements, batch/resume, SAM2 and YOLO
routing/training helpers. Final run: **352 tests passed** in 98.1 seconds.
That count records the initial per-image implementation; the folder follow-up
adds the verification described below.
Reproduce with the normal app environment:

```bash
PYTHONNOUSERSITE=1 python -m unittest discover -s tests
```

Actual CPU GUI/inference smoke check (not mocked):

- Opened the repository's full-resolution `image_examples/example_image/A1_D1.png` (2550 x 3510). PP-OCRv6 ran in the independent permanent Conda environment.
- Detected five pieces for four handwritten names: `A41`, `I9`, `31`, `D`, `1`. Exercised review corrections to A1/B1/C1 and merging D + 1. No result was accepted by score.
- Loaded the actual local `SAM_bundle/sam2_bundle.pt` through the GUI and used Segment (16 points/side, CPU). Removed five text-only proposals; 79 proposals remained. The deliberately broad SAM run produced overlapping/fragment candidates, so automatic matching correctly left all four names unresolved rather than guessing. Explicitly selected a nearby B1 pair; the other 78 masks kept default names.
- Saved a complete package with masks, both crop representations, phenotype CSV, annotated image and reviewed-name provenance. Name/bundle reload behavior is additionally covered by automated tests.
- Opened the actual Ultralytics bus sample with text mode off and ran the cached YOLO11n segmentation model: six masks. The already loaded SAM2 model reference was retained, and Paddle was not imported into the app process.
- Both environments passed `python -m pip check`. Compared all 242 previously recorded app distribution metadata/record files: none changed.
- Visually inspected the native reviewer; bounded table height and horizontal/vertical table scrollbars keep editing and confirmation controls accessible. The whole reviewer scrolls on smaller windows.

Local evidence (not committed):
`/private/tmp/plant-segmenter-ocr-ui-yI0GTP/real-app-smoke.json`, exported example
package, native review screenshots, regression logs and app-package check.

The earlier 9/12 exact PP-OCRv6 score was on manually cropped/rotated text,
not full-image naming. See [the historical comparison](HANDWRITING_OCR_FOLLOWUP.md).
Full-image localization and handwriting remain imperfect; false positives,
split/missed labels, nested leaf masks and writing touching leaves require
human review. This feature intentionally favors leaving a default name over
attaching an uncertain specimen identity to measurements.

## Folder Review Follow-up - 2026-11-30

Implemented **Review text during Segment folder** (off by default), with
per-run activation also when Image has text labels is already checked.
Inference/settings remain frozen in the existing GUI-free folder worker.
Every new/unapproved image returns a pending result instead of exporting it.
Tk displays its source-aligned masks and opens the existing independent OCR
reviewer. Cached suggestions can be reused, but saving always needs explicit
approval for that pending image. OCR errors, an empty result, hiding the
reviewer and navigating elsewhere never advance the run.

The reviewer has pinned **Save reviewed image & next**, **Use default names &
next**, and **Stop folder; leave this pending** actions. It supports the same
correction, merge, drawn boxes, text exclusion and manual nearby pairing as
single-image review. The folder version of the Segment button applies names
instead of starting competing inference. The progress window releases its
modal grab while reviewing, allowing canvas drawing/mask selection, and
offers **Resume text review**. Saving checks that the reviewed image/result
are still the pending ones. The single-image Segment action is blocked while
a folder run is active.

Each approved result is exported off the Tk thread with both masks, RGBA
crops, phenotype table, annotated report and name provenance, then indexed
before moving on. The combined CSV includes corrected names. Manual pairs
survive Save unless the labels, masks, assignments or distance settings have
changed and require rematching. Unmatched/ambiguous segments stay default.
The explicit defaults action ignores all suggestions, removes prior OCR
assignments and records `folder_approval: defaults_confirmed`.

Stopping before approval leaves the current image pending, even if inference
has finished. Stopping during an approved save finishes that atomic export.
Earlier exports are untouched. Resume skips verified approved results without
inference/OCR; derived-artifact repairs preserve reviewed names. Existing
compatible plain masks require review but not new inference. An unsaved
pending image can be inferred again after restart. The source-file hash is
rechecked after review and before export to reject changed inputs.

Folder approval is stored in bundle `text_review`; the completion proof adds
`text_review_hash`, covering the review and exported label payloads. Changed
name/review metadata enters review again. Review runtime paths are excluded
from the segmentation fingerprint: changing an OCR interpreter/cache does
not itself require re-segmentation. This is interactive reviewed processing,
not autonomous OCR. Compatible completed results intentionally skip review;
load/review/re-export their bundle to revise approved labels.

New tests in `tests/test_folder_text_review_ui.py` exercise three sequential
corrections, save-before-next durability, defaults and cancelled defaults,
unreviewed/empty OCR gates, ambiguous names, text-only proposal removal,
manual-pair preservation, switching/returning images, source changes,
stop during inference/review/OCR, unchanged completed-result resume, report
repair with names, plain-mask adoption, metadata changes, sticky buttons at
720 x 560, and SAM2/YOLO/U-Net routing without cross-backend requirements.
Final regression run: **371 tests passed** in 117.5 seconds, including all
19 new folder text-review checks and the existing single-image/batch suite.

Real CPU GUI/inference check (not mocked): two full-resolution repository
images (`A1_D1.png`, `A6_D6.png`) through SAM2 + the independent PP-OCRv6
worker. Corrected four names, merged D + 1, explicitly confirmed a nearby A1
pair, saved the first image, stopped at the second's review, and resumed.
The first bundle stayed byte-for-byte unchanged; the second was explicitly
saved with defaults. A subsequent complete resume reused both without
another inference call. Then reviewed/exported the actual Ultralytics bus
sample with YOLO: six masks, default names, with the SAM2 model still loaded.
No Paddle module was imported in the app process. Runtime was 89.9 seconds.

Visually inspected the native reviewer with corrected rows and a text crop;
the pinned footer remains visible while the content scrolls. Evidence remains
local at `/private/tmp/plant-folder-text-review/`: `real-smoke.json`, saved
SAM2/YOLO packages, screenshot and automated logs. No model weights,
environment packages or source datasets were changed during implementation.
Git publication is a separate, explicitly requested step.

Publication verification also exposed an intermittent native Tk mapping race
in the existing safe-stop test. The folder progress window now completes its
initial idle layout before starting work, so Stop is mapped before a worker
can report inference has begun. The visibility assertion is unchanged.
After that layout fix, the focused visibility test passed three consecutive
runs and the complete pre-push suite passed all **371 tests** in 120.6 seconds.

## Sources

[PaddleOCR OCR pipeline](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)
and [text detection module](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_detection.html).
