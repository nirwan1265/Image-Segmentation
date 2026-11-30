# Corrected-Mask YOLO Training And Device Selection

## Scope - 2026-11-30

Add YOLO instance-segmentation training alongside the maintained app's
existing custom U-Net trainer. Reuse corrected SAM2 annotations; keep SAM2,
custom U-Net and YOLO inference independent. Replace free-text compute-device
controls with friendly readonly dropdowns. No commit or push was requested
for this stage; unrelated working-tree changes remain untouched.

## Saved Parts

1. **Compute devices:** `app/compute_devices.py` resolves canonical devices
   without importing Tkinter. `app/device_widgets.py` supplies the shared GUI
   chooser. Auto chooses one visible CUDA GPU (index zero), then Apple MPS,
   then CPU. Explicit unavailable devices report errors. Each visible NVIDIA
   GPU has an entry. Existing settings/Entry callers still receive canonical
   values. SAM2/custom models need reloading when changing their device.
2. **Checked dataset export:** `app/yolo_training_data.py` converts the app's
   `images/` + full-canvas `masks/*_instNN.png` annotations into a fresh YOLO
   dataset. Each instance gets one polygon row; explicit negative markers
   get empty label files. Sources are never resized or overwritten. The
   conversion report records source mappings, split, topology, approximation
   IoUs, skipped unlabeled images and identical duplicates. Conflicting
   annotations, misalignment, colored/nonbinary/empty masks and degenerate
   polygons are rejected before training.
3. **Training controls/backend:** `app/yolo_training_panel.py` adds one-class
   YOLO settings, explicit base-weight download/selection, independent output
   runs, progress logs, cooperative epoch stop and trained-checkpoint loading.
   `app/yolo_trainer.py` is the GUI/headless shared backend. It validates a
   local segmentation checkpoint, exports a held-out split, invokes the real
   Ultralytics segmentation trainer, saves best/last weights and writes an
   atomic success/stop/failure summary. AdamW honors the supplied base LR;
   conservative defaults are `workers=0`, `amp=False`. No multi-GPU or YOLO
   optimizer-state resume UI is claimed.
4. **Existing workflow integration:** `app/tab_train.py` switches U-Net/YOLO
   controls without replacing the existing U-Net trainer or inference models.
   `app/gui_app.py` preserves earlier manifest entries across sessions and
   records original source groups; genuine negative images no longer require
   a segmentation result. U-Net retains foreground-union training and weights
   resume; incomplete final mini-batches are no longer dropped (including
   datasets smaller than the requested batch). Shared device resolution is
   applied at model-load/training/inference boundaries. Closing during YOLO
   training offers a checkpoint-saving stop after the active epoch.

## Important Limits

- One target class per dataset in this first version. Include **all** instances
  of that class in each labeled image, not successive partial captures. A
  class name does not teach the model unannotated concepts automatically.
- YOLO labels are polygons, not arbitrary binary masks. Default export rejects
  holes/disconnected components. The explicit approximation option fills
  holes and bridges fragments while keeping one object label. This loses
  topology; review the report. The original corrected masks are unchanged.
- At least two distinct positive source groups are required. Known original
  source groups stay together; exact pixel duplicates are deduplicated and
  their source-group links are merged. Different photos/crops of the same
  plant are **not** automatically recognized: provide shared source-group IDs
  and retain an independent test set for scientific evaluation.
- YOLO produces visible-instance segmentation, not hidden-boundary recovery.
  This does not change the leaf completion algorithm.
- Auto checks accelerator availability, not available memory or every kernel's
  support. No accelerator speed/accuracy guarantee is made. A scheduler must
  allocate an HPC GPU before use. Only one visible GPU is selected.
- Optional dependency/license handling is unchanged: install
  `requirements-yolo.txt` in the environment launching the app; review
  Ultralytics AGPL/Enterprise terms. Only load trusted `.pt` checkpoints.

## Verification

Final regression result: **289 tests passed**. Module syntax, whitespace and
the under-25-MB source-file size checks also passed. Model `.pt`/`.pth` files
remain ignored. No files were staged, committed or pushed.

Synthetic unit/native-GUI tests cover device priority and failure behavior,
canonical readonly dropdowns, separate instance export, topology policy,
negatives, alignment, source-group splitting, duplicates/conflicts, atomic
cleanup, CLI invocation, checkpoint summaries, cooperative stopping, worker
completion races and backend-independent load/train routing. Existing tests
continue to exercise folder segmentation, resume, live previews/search,
phenotyping, overlays, ROI tools, exports and SAM2 independence.

Run all tests from the repository root with a GUI-capable Python:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests
```

Real CPU smoke tests used a **new temporary venv**, with read-only access to
the prior isolated setup-test environment's packages. No packages were
installed into the user's existing Conda environments. Runtime versions:
Python 3.11.18, Torch 2.15.0, Ultralytics 8.4.223 on macOS (Apple M3 Max).
Test annotations were six synthetic RGB images, two ellipse instances each;
they are plumbing checks, not a plant dataset or accuracy benchmark.

- Explicitly downloaded the official YOLO11 Nano segmentation base into a
  temporary test cache. Converted masks into five train/one validation images,
  ran one real CPU epoch at size 128/batch 2, saved best/last checkpoints,
  reloaded best.pt and executed actual mask inference. No model mocking.
- Exercised the native app's **Train YOLO** button with an actual subprocess,
  clicked its stop button after the first epoch began completing, verified it
  stopped after one of eight requested epochs with best/last weights intact,
  then used **Load trained YOLO** to load that actual checkpoint. Only the
  confirmation/information dialogs were auto-answered; no training/model
  logic was mocked. No Tk callback errors were observed.
- Ran the existing `unet_small` trainer for two real CPU steps at size 64,
  pretrained off, and saved its checkpoint.
- Ran `unet_resnet18` for one real CPU step, pretrained off, reloaded its
  checkpoint and confirmed inference returns a mask aligned to the original
  image canvas.

Accelerator availability/priority is covered with hardware-independent mocks;
CUDA/MPS model training has **not** been validated in this stage. Tiny synthetic
runs and their IoU/mAP values are not evidence of biological generalization.

## Primary References

- [Ultralytics segmentation label format](https://docs.ultralytics.com/datasets/segment/)
- [Ultralytics training mode](https://docs.ultralytics.com/modes/train/)
- [Ultralytics configuration](https://docs.ultralytics.com/usage/cfg/)
- [Ultralytics licensing](https://www.ultralytics.com/license)
