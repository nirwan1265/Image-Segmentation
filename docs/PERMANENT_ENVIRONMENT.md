# Permanent App Environment

## Installed - 2026-11-30

The app now has a dedicated permanent Conda environment on this Mac:

- Name: `plant-segmenter`
- Prefix: `/opt/anaconda3/envs/plant-segmenter`
- Interpreter: `/opt/anaconda3/envs/plant-segmenter/bin/python`
- Project: `/Users/nirwantandukar/Documents/Github/Image-Segmentation`
- Entry point: `app/plant_segmenter.py`
- Official YOLO11 Nano segmentation base:
  `/Users/nirwantandukar/.cache/plant-segmenter/yolo/yolo11n-seg.pt`
- Existing SAM2 bundle remains at the project root; it was read, not changed.

This environment is not inside `/tmp`, not a venv inheriting another
environment's site packages, and not a rename/copy of the test environment.
Python/Tk/Git were installed into the new prefix through Conda, then pip
resolved core app packages, YOLO and pinned official SAM2 together inside it.
All checked scientific/backend modules import from the new prefix.

## Daily Use

Close any old app window launched from `base`, then run:

```bash
conda activate plant-segmenter
cd /Users/nirwantandukar/Documents/Github/Image-Segmentation
python app/plant_segmenter.py
```

Create/install once; activate in each new terminal. No need to reinstall
packages or make a `.venv` each time. `conda deactivate` leaves the app
environment when finished. Already-open app processes do not switch Python
when another terminal activates an environment: restart them.

An alternative from the project root, without changing terminal activation:

```bash
conda run --no-capture-output -n plant-segmenter python app/plant_segmenter.py
```

Both the short-name activation and `conda run` were checked. Each selects the
permanent interpreter. The environment-local setting `PYTHONNOUSERSITE=1`
prevents external `pip --user` packages from shadowing installed dependencies.
It does not change `base` or global shell configuration.

Use **Load bundle** for `SAM_bundle/sam2_bundle.pt`. The YOLO runtime and Nano base are
installed, but stock COCO weights are not a plant-specific trained model.
Use the app's YOLO Download control (which reuses this cached base) / Load
model, or load your own trusted trained segmentation checkpoint. The training
panel's default Nano path also matches this cache location.

## Recreate Elsewhere

Use the repository's **alternative complete** environment file on macOS or
CPU-only Linux, from the project root:

```bash
SAM2_BUILD_CUDA=0 conda env create -f environment-full.yml
conda activate plant-segmenter
python -m pip check
python app/plant_segmenter.py
```

Do not run creation over an existing environment of that name. Use another
name with `-n plant-segmenter-new` if needed. The older `environment.yml`
remains the smaller optional-backend setup; choose one, not both.

The full file pins SAM2 to official Meta commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4`, while the remaining requirements
use compatibility ranges. This is not a frozen cross-platform lockfile.
Windows/WSL and NVIDIA CUDA users should follow the platform-specific manual
instructions in the root README. Model weights are separate from the package
installation; do not upload or copy an entire Conda environment through Git.

## Verified Versions

| Component | Version |
| --- | --- |
| Python | 3.11.18 |
| Torch | 2.15.0 |
| Torchvision | 0.29.2 |
| Official SAM-2 package | 1.0, pinned source commit above |
| Ultralytics | 8.4.223 |
| NumPy | 2.4.6 |
| OpenCV | 4.14.0.94 |
| Pillow | 13.0.0 |
| segmentation-models-pytorch | 0.6.0 |
| timm | 1.0.31 |

The earlier base-environment failure involved Torch 2.15.0 with Torchvision
0.19.1. That incompatible installation has **not** been repaired in place;
the new environment avoids it. `torchvision.ops.nms` actually executes
successfully in the permanent environment, not merely its package import.

## Real App Checks

- All **289 regression tests passed** inside the permanent environment.
- `pip check` reported no broken requirements.
- Core image/scientific/encoder libraries, Tk, SAM2 and Ultralytics imported
  from the permanent prefix. No temporary test-environment package paths were
  needed.
- The actual launcher opened a mapped native window with all four workspaces
  and no Tk callback errors.
- The real SAM2 Load Bundle and Segment actions loaded the existing 1.3-GB
  bundle and produced six proposals on a downsampled repository plant image.
  Each proposal matched the image canvas and appeared in the Masks panel.
  Settings were deliberately lightweight for a smoke test, not an accuracy
  assessment of plant masks/background selection.
- The actual YOLO Load Model and Segment actions used the permanent cached
  official Nano weights on Ultralytics' bundled bus image. Six instance masks
  appeared, aligned to the original image and selectable in the Masks panel.
- The native YOLO training button launched a real subprocess on six synthetic
  leaf images. Stop was requested after its first epoch, best/last checkpoints
  were saved, training stopped after one of eight requested epochs, and the
  Load trained YOLO button loaded the saved checkpoint successfully. No model
  or training logic was mocked; file/confirmation/information dialogs were
  supplied inputs/captured so the smoke tests could run unattended.
- Annotated SAM2 and YOLO output images were rendered and visually inspected.

These were **CPU** tests. Apple MPS is detected as available on this Mac, but
this setup stage does not claim MPS/CUDA training validation or comparative
performance. Synthetic training is an integration check, not evidence of
plant-phenotype accuracy or generalization.

SAM2 was installed with its optional CUDA extension disabled, as appropriate
for this Mac. Its `_C`-unavailable / skipped-postprocessing warning is expected;
core segmentation completed. Some extension-related post-processing is
unavailable. This is distinct from the fatal Torchvision NMS import error.

## Isolation

Installation used private download/build caches and an explicit new prefix.
No install/uninstall/upgrade command targeted `base` or the other existing
environments. No global Conda channel or shell settings were changed.
Package-record comparisons (Conda metadata/history and pip metadata/records)
were captured before installation and after verification: **zero changed,
added or removed records among 9,168 pre-existing package-record files**.
This is a package-state comparison, not a
byte-for-byte claim about every file or runtime cache on the computer.

## Primary References

- [Conda environment management](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)
- [Official SAM2 installation](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)
- [Ultralytics installation](https://docs.ultralytics.com/quickstart/)
