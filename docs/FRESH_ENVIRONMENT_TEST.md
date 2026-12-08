# Fresh Conda Environment Test

Date: 2026-11-30. Platform: macOS 14.3, Apple Silicon (ARM64).

## Outcome

The maintained desktop app opened and its real SAM2 bundle-loading and
segmentation workflow completed in a newly created Conda environment.
Inference was **not mocked**. The user's existing environments were not used
to satisfy application imports or modified by package installation.

## Installation Issue Found

The first complete installation attempt selected OpenCV 5.1.0.95, which began
compiling from source on this machine. That isolated build was stopped, and
`requirements.txt` was constrained to `opencv-python>=4.7.0,<5`. The full
`environment.yml` installation was then repeated in another empty prefix.
It selected the compatible OpenCV 4.14.0.94 macOS ARM64 wheel and succeeded.
The partially created first prefix was not reused for the successful test.

This constraint is a compatibility range, not an exact cross-platform lock.
No other existing environment was upgraded/downgraded to make the test pass.

## Isolation

- A unique temporary test root held the environment prefixes, installation
  logs, build directories, Conda/pip caches, HOME and application caches.
- Conda was invoked with an explicit new prefix; application and pip commands
  used that prefix's Python executable, never a bare system/base Python.
- User site packages and inherited PYTHONPATH/PYTHONHOME/SAM2_CONFIG_DIR were
  excluded. SAM2's imported module path was confirmed inside the new prefix.
- Private Conda/pip/cache directories prevented test downloads from modifying
  the existing environments' package caches. Model/sample files were read-only
  inputs; downsampled images and outputs were written under the test root.
- Before/after snapshots compare package metadata, file inventories and
  metadata hashes for all 18 pre-existing Conda environments. No added,
  removed or changed metadata entries were found among 11,469 recorded files.

Metadata checks are an environment/package-state comparison, not a byte-level
hash of every file on the computer. No global Conda settings, current shell
activation, or existing environment packages were changed.

After verification, the failed first prefix and private installer/build caches
were removed. The working fresh environment and small evidence artifacts were
retained separately at `/private/tmp/plant-segmenter-fresh-8kh75zlm/clean-env`
and its sibling `artifacts` directory. Imports and `pip check` passed again
after cache cleanup. This is a temporary local test location, not a portable
path required by the app or a replacement for any existing environment.

## Checks Performed

1. Full `conda env create -f environment.yml --prefix <new-prefix>` succeeded
   after the OpenCV constraint, including the pip requirements installation.
2. `python -m pip check` passed before and after installing SAM2.
3. Core imports passed, including NumPy, OpenCV, Pillow, Torch, Torchvision,
   Hydra/OmegaConf, segmentation-models-pytorch and timm. A real CPU
   `torchvision.ops.nms` call returned the expected suppression result.
4. SAM2 installed with the README's command:
   `SAM2_BUILD_CUDA=0 python -m pip install "git+https://github.com/facebookresearch/sam2.git"`.
   The resolved upstream commit was
   `2b90b9f5ceec907a1c18123530e92e794ad901a4`.
5. The actual `app/plant_segmenter.py` entry point ran through a native Tk event
   loop. Its 1448 x 875 window was mapped, all four workspaces existed, SAM2
   imports were available, and no callback errors were recorded. Observational
   startup instrumentation scheduled inspection and closure; it did not mock
   the GUI construction or replace the scientific code.
6. A second native GUI session used the app's real Load Bundle, Open Image,
   and Segment actions. File dialogs were supplied known test paths and
   information/error dialogs were captured to prevent modal blocking. The
   model, weights, preprocessing, mask generator and inference were real.
7. The Masks panel received all six generated proposals. Every mask matched
   the sample's working dimensions; annotated PNG and binary mask artifacts
   were saved. The annotated report was visually inspected as a test artifact,
   not claimed to be a screenshot of the app window.

## Versions Observed

| Package | Fresh environment version |
| --- | --- |
| Python | 3.11.18 |
| NumPy | 2.4.6 |
| opencv-python | 4.14.0.94 |
| Pillow | 13.0.0 |
| PyTorch | 2.15.0 |
| Torchvision | 0.29.2 |
| hydra-core | 1.3.8 |
| SAM-2 | 1.0, upstream commit above |

The complete pip freeze and Conda package inventory are retained with the
local test artifacts. These observed versions are not claimed to be the only
supported combination or an automatically maintained lockfile.

## SAM2 Smoke Parameters

Checkpoint: the user's existing `SAM_bundle/sam2_bundle.pt`, including embedded config
and checkpoint bytes. Model class: SAM2Base. Device: CPU with four Torch CPU
threads. Source: `image_examples/example_image/A1_D1.png` (2550 x 3510), downsampled without
aspect-ratio distortion to 372 x 512 for a bounded smoke test.

The test explicitly selected 8 points per side, 8 points per batch, zero crop
layers, minimum area 20, predicted-IoU threshold 0.5, stability threshold 0.6,
and M2M disabled. The app's production defaults and saved user settings were
not changed. Six proposals reached the mask panel; the timed GUI model-load/
segmentation sequence took about 15.3 seconds on this machine.

The proposals include background/text as well as leaf regions. Their presence
demonstrates that the installed SAM2 model and app integration execute; it does
not establish leaf-specific accuracy, calibrated confidence, or valid
phenotypes without region selection/QC.

## Warnings and Limits

- With `SAM2_BUILD_CUDA=0`, SAM2 warned that its optional compiled `_C`
  post-processing extension was unavailable and skipped that step. Real CPU
  inference still completed. CUDA-extension builds were not tested.
- Hydra emitted a future-version migration warning for an unspecified
  `version_base`; Torch emitted a JIT deprecation warning. Neither caused a
  failure with the versions above; future releases may need code updates.
- This does not validate MPS, CUDA/NVIDIA, Linux/Windows, optional YOLO,
  training, full-resolution throughput, every GUI tool, or the complete
  regression suite. It is an actual fresh-install/runtime smoke test.
- Setup changes and this report are local until explicitly committed/pushed.
  Large model files remain ignored; no checkpoint was added to Git.
