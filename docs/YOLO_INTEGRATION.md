# YOLO Segmentation Integration

**Follow-up (2026-11-30):** corrected-mask YOLO training and shared device
dropdowns are now implemented. See [the training implementation log](YOLO_TRAINING.md).
The inference-only scope statements below describe the original integration stage.

## Request and Boundaries

Add an optional YOLO segmentation backend, its own settings and explicit
model download controls. Keep SAM2 and custom segmentation independent.
Save work in parts, update the README, and do not stage, commit, or push.

The current application is `app/plant_segmenter.py`, not the root-level
legacy GUI. Preserve the existing UI redesign and unrelated user changes.

## Saved Stages

1. **Backend (saved):** lazy optional Ultralytics import, local model
   validation, explicit official YOLO11-seg downloads, inference options,
   original-coordinate mask conversion, and backend unit tests.
2. **Interface (saved):** model selector, downloadable presets, local checkpoints,
   independent parameters, progress/error reporting, settings persistence.
3. **Workflow (saved):** single-image and folder segmentation, shared editing and
   export, instance-zero handling, class/confidence metadata.
4. **Verification and docs (saved):** regression checks for SAM2 independence and
   YOLO workflows; document dependencies, limitations, and actual live tests.

## Decisions

- Initial download catalog: YOLO11 nano/small/medium/large/extra-large
  segmentation checkpoints from Ultralytics' official assets release.
- Optional runtime: Ultralytics 8.3 or newer in the 8.x series. The local
  base Conda environment has 8.0.122; do not upgrade that environment silently.
- No Ultralytics import, network download, or YOLO model allocation at app
  startup or when using SAM2/custom mode.
- Explicit downloads use a user-selected cache folder, with partial-file
  cleanup and atomic installation. Loading a local path must not trigger an
  implicit model download.
- YOLO mask/class/confidence results are converted to the app's mask records.
  Do not split one instance into unrelated connected-component entries or
  reuse SAM2 confidence/quality thresholds for YOLO.
- Stock COCO checkpoints do not know individual leaf/kernel/lesion classes.
  They are a starting point, not a plant-specific accuracy promise.
- This stage adds inference, not a new YOLO annotation/training pipeline or
  hidden-shape completion algorithm.
- Review Ultralytics AGPL/Enterprise terms for distribution. Do not change
  the repository's license as part of this implementation.

## References

- https://docs.ultralytics.com/models/yolo11/
- https://docs.ultralytics.com/tasks/segment/
- https://docs.ultralytics.com/modes/predict/
- https://github.com/ultralytics/assets/releases/tag/v8.3.0
- https://www.ultralytics.com/license

## Resume

### Stage 1 Checkpoint

- Added `app/yolo_segmentation.py` and `requirements-yolo.txt`.
- Fourteen synthetic backend tests passed: options/classes, missing/old
  runtime, wrong model task, RGB/BGR handling, original-coordinate masks,
  preservation of holes/disconnected instance parts, metadata, empty/tiny
  detections, atomic downloads/cache reuse, and partial/cancelled cleanup.
- No SAM2 or Ultralytics import is needed to import the adapter itself.
- A separate temporary test environment is being prepared for a real
  checkpoint smoke test. The base Conda environment is not being upgraded.

### Stage 2 Checkpoint

- Added `app/yolo_panel.py`: separate local weights, official preset download,
  user-selected download folder, progress/cancel, classes viewer, independent
  inference options, and queued background work. Worker threads never read Tk
  variables or directly mutate UI widgets.
- Model selection shows only the chosen backend's controls and parameters.
- YOLO options/mode are saved in settings; restoring settings never loads a
  checkpoint or downloads weights.
- Original 15 workspace regression checks still pass after adding the panel.
- Loaded Ultralytics 8.4.222 in a temporary environment (base unchanged), and
  downloaded the official YOLO11 nano segmentation archive (6,182,636 bytes).
- The base environment's Torch/Torchvision pair is incompatible (missing
  `torchvision::nms`). A compatible pair is being checked only in the temporary
  test environment. Do not claim a real inference result until it succeeds.

### Stage 3 Checkpoint

- Single-image YOLO and queued per-image folder inference are wired into the
  existing Segment/Segment folder controls. GUI-owned enhancement variables
  are read on the main thread; model inference runs in background threads.
- Explicit backend selection takes precedence over old custom-model flags.
  Loading/selecting YOLO does not load, replace, or require SAM2.
- YOLO instance zero is visible in overlays, selectable with Pick, and treated
  as an individual object rather than the legacy overview row. This is based
  on each mask's provenance, so it also works after reloading saved results.
- Class/score metadata appears in the inspector and persists through mask
  manifest CSV, portable JSON bundles, and batch exports/reloads.
- Existing mask edits, crop/full exports, and phenotype measurements are
  reused. Refine remains explicitly SAM2-only and does not silently run it
  while YOLO is selected.
- Twelve mocked GUI/integration tests pass, including positive/failed jobs,
  download-only behavior, mode/settings isolation, both export round trips,
  folder inference, and small-window control wrapping.
- The temporary smoke-test environment now imports a matching Torch 2.15.0 /
  Torchvision 0.29.0 pair. A real YOLO11 nano checkpoint loaded as segmentation
  with 80 classes and predicted zero objects on a blank test image, as expected.

### Stage 4 Checkpoint: Final Verification

- **42 automated checks passed**: 15 existing workspace checks, 15 YOLO
  adapter checks, and 12 YOLO GUI/integration checks. Command:

  ```bash
  PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -v
  ```

- Fresh app startup in the original environment was checked separately:
  selected backend was `sam2`, and `ultralytics` was absent from `sys.modules`.
- A real Ultralytics 8.4.222 / Torch 2.15.0 / Torchvision 0.29.0 CPU test
  loaded the official YOLO11 Nano segmentation checkpoint in a temporary
  environment. It detected six instances on Ultralytics' official `bus.jpg`
  example with high-resolution masks both enabled and disabled. Every mask
  was restored to the original 1080 x 810 canvas.
- A real queued GUI load/inference run on that same example produced six
  instances. Instance zero was selected and inspected; SAM2 remained unloaded;
  no Tk callback errors occurred. No user image was uploaded.
- Test environment: `/tmp/plant-yolo-check.pPULUF`; model and sample files:
  `/tmp/plant-yolo-smoke-models`. These are temporary local test artifacts,
  not dependencies on those absolute paths and not files bundled in Git.
- Original Conda package versions were not changed. Its old Ultralytics and
  incompatible Torchvision are explicitly handled/documented; use the new
  optional requirements in a suitable environment to enable YOLO there.
- Root and app README now include download/use steps, every setting,
  optional/separate-environment setup, metadata/export behavior, task/model
  limitations, dependency troubleshooting, licensing links, and this log.
- `.gitignore` now excludes local `.venv`/`.venv-yolo` directories and newly
  generated bytecode. Existing tracked files were not untracked or reverted.

### Limits and Future Work

- No plant-specific YOLO model was trained or evaluated here. Stock COCO
  models are not leaf/kernel/lesion detectors. Custom masks must be used in a
  separate training/annotation workflow before making accuracy claims.
- The Model training workspace still trains the existing custom U-Net; its
  labels now make that distinction explicit. YOLO training is not wired in.
- Real inference was checked on CPU/macOS, not MPS, CUDA, Windows, or Linux.
- SAM2 routing/state independence was regression-tested; a full SAM2
  checkpoint inference run was not repeated for this integration.
- No native screenshot-based visual review was performed. Small-window
  geometry, real Tk callbacks, and real YOLO inference were checked.
- Original integration checkpoint: folder results were cached until explicitly exported. Failed images are
  reported in the completion summary; previous cache entries are retained.
- Refine is explicitly SAM2-only. Manually modified/completed masks retain
  model provenance; the original score is not an accuracy score for edits.
- No staging, commits, pushes, dataset moves, or checkpoint deletion.

Read this file and the working-tree diff first. Completed stages are saved
directly to disk, not as commits. Do not overwrite datasets, weights, or
pre-existing modifications to the modular app.

### Folder Export Follow-Up

Segment folder now asks for an output root and automatically saves each
successful image through the shared mask exporter. Failed paths are reported
and do not fall back to stale cached masks. Each image includes both full
and padded cropped binary masks plus aligned RGBA crops, with the same names
as single-image exports. Batch results remains an explicit cached re-export.
See `docs/FOLDER_EXPORTS.md` for current layout, tests and limitations.
