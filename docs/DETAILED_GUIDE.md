# Plant Segmenter: Detailed Guide

[Back to the project overview](../README.md)

This guide preserves the full technical documentation and development notes
from the previous front-page README. Installation recipes, training workflows,
HPC setup, troubleshooting and historical implementation details remain below.

Interactive plant image segmentation and phenotype-focused model training.

## Segment

Segment an image, review the detected regions, and inspect an individual kernel.
The guide below shows the SAM2 parameters used and the isolated kernel boundary.
In **2 — Inspect an individual kernel**, callout **4 — Get the phenotypes**
points to the **Traits** tab for the selected kernel’s measurements.
Click the image to view it at full size.

[![Segment: SAM2 parameters, segmented maize kernels and an individual kernel](../docs/images/segment-guide.png)](../docs/images/segment-guide.png)

This project provides a desktop GUI app for:

- Loading SAM2 checkpoints/bundles and segmenting plant images
- Optional YOLO instance segmentation and training from corrected SAM2 masks, with explicit downloads and independent settings
- Contrast segmentation for dark-on-light or light-on-dark images, with no trained model or weights
- Training custom segmentation models (no SAM needed at inference)
- Browsing image folders and running `Segment` / `Segment ALL`
- Saving selected masks, batch outputs, and converted formats
- Interactive leaf shape completion and mask-only completion model training
- Automatic mask-based phenotype tables, color/shape traits, scale calibration, and CSV export
- Optional PP-OCRv6 text review and distance-limited naming of nearby segments
- Reviewed root-mask training with native-resolution tiles, validation previews, and exportable Slurm GPU jobs

## Main App

- Current entry point: `app/plant_segmenter.py`
- Run from the project root, with your Python environment activated:

```bash
python app/plant_segmenter.py
```

The archived `old_files/plant_segmenter.py` is the older single-file implementation.
Use the modular app in `app/` for current development. See
[the app guide](../app/README.md) for the module map and portable batch-results workflow.

**New installation?** Use the [complete Conda setup](#complete-conda-setup-sam2-and-yolo)
for Python 3.11, Tk, SAM2 and YOLO together, or the
[basic Conda quick start](#conda-quick-start-recommended) to install only the
app and choose backends later. Model checkpoints are obtained separately.

## Phenotyping Workspace

### Know Your Workspace

[![Plant Segmenter workspace guide: seven numbered panel callouts](../docs/images/workspace-guide.png)](../docs/images/workspace-guide.png)

Click the guide for a larger view of the main panels and controls.
It shows the empty workspace, not a loaded model or segmentation result.

See the [tutorial guide](../docs/TUTORIALS.md) for workflow notes and planned walkthroughs.

### Selectable Training Augmentation - 2026-12-03

In **Model training > One foreground mask per image > Train**, the native
tiled-U-Net now has training-only checkboxes for **left/right flips**, **up/down
flips**, **quarter-turn rotations**, **brightness/contrast**, **gentle zoom**
and **experimental local thickness variation**. This panel does not change
classic U-Net, YOLO or SAM2 settings.

Flips and mild appearance jitter retain their existing defaults. Rotation,
zoom and thickness are opt-in. Zoom starts at **0.9-1.1x**, with a configurable
chance; thickness starts at **1px displacement**, a **25%** chance and both
thicker/thinner directions. Parameters are disabled until their option is checked.

**Preview training variations (selected image)** shows reference/augmented
images and label overlays, plus sampled scale, rotation, flips and whether the
thickness attempt was applied, skipped or not sampled. Select an image in
Dataset & Label Review first. This is not a learned prediction or approval.

Image and mask geometry stay paired. Zoom changes the sampled field of view,
then resamples that crop to the tile size; it does not resize saved originals.
Thickness uses a shared local boundary-normal warp of RGB and labels, not
mask-only erosion/dilation. It is restricted to 1-2px displacement and rejects
component merges/splits/losses, changed hole counts and extreme area changes.
It can still distort fine structures or tips: inspect previews, leave it off
when unrealistic, and compare against unchanged independent validation images.
It is not a source of validated biological diameter measurements.

Selections travel into local/Slurm JSON, saved run config and checkpoint resume
checks. Existing jobs without the new options retain the previous flips/jitter;
old checkpoints resume with those defaults. Changing augmentation settings
requires a new experiment rather than silently changing a resumed run. Source
images, approved masks, calibration, validation and test data are not modified.
See [augmentation options and HPC JSON](../docs/TRAINING_WORKFLOW.md#training-augmentation).

**Ready to train on the HPC?** Follow the [all-augmentation GPU pilot recipe](../docs/HPC_ALL_AUGMENTATIONS.md)
for transferring approved labels, creating/reusing
`/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu`, and submitting the plain
`hpc/train_roots_all_aug.slurm` script with all augmentation types enabled.
Each job uses `root_runs/all_aug_JOBID`; earlier pilots are preserved.

For a **new Linux NVIDIA training environment**, run from the server project root:

```bash
conda env create -p /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu \
  -f environment-root-hpc.yml
conda activate /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu
```

`-p` specifies the exact directory; `-f` installs the YAML's packages. The file
pins the CUDA 12.8 torch/torchvision builds and includes headless training
requirements. It is separate from the Mac/full-app YAML. If this prefix already
exists, **skip creation and activate it**; base and other environments stay unchanged.

### Unified Training Workflow - 2026-12-03

**Model training** now uses three steps for any foreground shape, not a
biological category such as "Roots & networks":

1. **Dataset & Label Review:** choose the label format, inspect and correct
   masks, and explicitly approve examples before training.
2. **Train:** choose the compatible model, starting weights/device and run
   settings. Native tiled-U-Net training retains local and Slurm/HPC options.
3. **Evaluate & Use:** inspect available validation previews or load matching
   weights and test independent images in Segmentation.

The **Label format** selector preserves two existing dataset/checkpoint paths;
switching it does not convert data, unload models or start training:

| Label format | Models | Important distinction |
| --- | --- | --- |
| One foreground mask per image | Native tiled U-Net/ResNet34 or small U-Net | Native-resolution crops, optional connectivity loss, reviewed split manifest, validation previews, optimizer resume and HPC. Existing `root_dataset` and `root-segmentation-v1` weights remain compatible. |
| Separate masks per object | Classic U-Net/ResNet18 or small U-Net; YOLO segmentation | U-Net learns the union of target pixels; YOLO preserves individual objects. The saved instance masks remain separate. |

The object-label workflow now has the same native correction tools: **Erase
rectangle**, round/square brushes, source-pixel radius, Undo and preview/apply
size filtering. Pink is the active object; cyan shows other saved objects.
**NO target** means the chosen phenotype is absent, not that the current mask
is wrong. Images and masks must be the same size; missing labels are not
silently treated as negatives. Changed pixels invalidate approval. Removing
the final instance creates an unreviewed negative, with the old mask backed up.

Classic U-Net offers an explicit **Starting model (.pth)** path. This loads
matching model weights only, with a fresh optimizer; it is not native tiled
U-Net resume or ImageNet encoder initialization. Incompatible weights fail
rather than silently starting over. YOLO keeps its own `.pt` download/selection.
New GUI tiled-U-Net runs default connectivity loss to **0 (off)**; enable it
deliberately for thin structures. Existing exported job settings are unchanged.

These are segmentation trainers, not hidden-shape completion models. SAM2,
YOLO, Custom, Contrast, leaf completion and unfolding remain independent.
Classic U-Net's logged IoU is from training batches, not held-out validation.
Native validation crops and YOLO validation also need independent biological
measurement validation before scientific claims.

See [the general training guide](../docs/TRAINING_WORKFLOW.md) for dataset layout,
review, checkpoint compatibility and the focused verification record. This
publication also includes the preceding Contrast and mask-review improvements;
model weights, environments and local datasets remain ignored.

### Contrast Segmentation - 2026-12-03

Choose **Contrast** alongside SAM2, YOLO and Custom in **Segmentation > Setup**,
then click the regular **Segment** or **Segment folder** button. This is a
deterministic CPU grayscale-threshold method, not a trained AI model. No SAM2,
YOLO, U-Net weights, download or GPU is required for this backend.

- **White background preset:** dark foreground, grayscale < 205. This matches
  the method used to generate the root pilot's draft masks.
- **Black background preset:** light foreground, grayscale > 50.
- Adjust **Gray threshold** between 0 and 255. Increasing it selects more in
  dark-object mode; decreasing it selects more in light-object mode. Pixels
  exactly at the threshold are excluded.
- **Min region area** defaults to 0 (no removal). An explicit positive value
  removes 8-connected regions below that area, not merely thin parts of roots.
  Detached fine roots can be lost; multiple larger regions are all retained.
- Default output is one mask containing all foreground. Enable **Separate
  connected regions** for separate masks; crossings do not establish biological
  identity. Extremely numerous/large split outputs fail with an explicit memory
  warning rather than silently dropping masks.

Contrast uses the current rotated working image without the Adjust pipeline,
leaf color filters or automatic largest-component cleanup. Regions can be
selected, measured and exported through existing tools, with `model_source`
recorded as `contrast` and no invented confidence or model-weight fields.
Folder runs retain normal progress/stop/resume, reviewed text naming, CSV and
annotated-image exports. Contrast options are snapshotted for a run and included
in resume signatures. They are saved separately from the image-adjustment
`contrast` setting; choosing Contrast never unloads another backend.

Best suited to a clear brightness difference against a fairly uniform light
or dark background. Shadows, debris, text and similarly bright objects can
also be selected; this method does not recognize root anatomy or recover hidden
structure. Models trained on corrected masks remain useful for harder images.

### Root Training and HPC - 2026-12-01

**Model training**, with **One foreground mask per image**, provides the
native-resolution training workflow (previously **Roots / HPC**):
prepare a balanced pilot from root scans/crowns, correct threshold proposals
with zoom/pan and add/erase brushes, explicitly approve labels, then export a
Slurm job for `/share/maize/ntanduk/plantsegmenter`. Related filename groups
stay together across train/validation/test, and reviewed image/mask hashes are
verified before training. Verify the guessed biological group IDs yourself.

The independent root U-Net/ResNet34 uses native-resolution crops and
BCE + Dice + approximate connectivity loss, with fixed validation previews,
atomic best/latest checkpoints, stop and resume. It does not require SAM2,
YOLO or pretrained downloads. Returned root models predict through overlapping
tiles inside the app without leaf-specific cleanup filters. This is visible
root segmentation, not hidden topology recovery or validated root tracing.

The new `hpc/setup_root_env.sh` creates a separate Conda prefix and matched
CUDA PyTorch/torchvision pair, without touching base or `biodes-gpu`.
The default environment is `/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu`;
the code, datasets and results remain under `/share/maize/ntanduk/plantsegmenter`.
`hpc/check_root_gpu.slurm` tests actual GPU kernels before a training job.
The GUI can stay on your Mac; the server trainer is headless. Exporting a kit
does not submit a job. Server installation/GPU execution still require your
authenticated HPC session and verification of site resources.

**Start here:** [Root label review, server installation, transfer, Slurm,
previews and resume guide](../docs/ROOT_TRAINING_HPC.md). The root/HPC source is
published in Git; datasets, reviewed labels, job kits, environments and weights
remain local assets and must be transferred separately. One explicit exception
is the attributed [48-mask unreviewed starter](../examples/root_pilot/README.md).
With original images already on the server, `python hpc/install_root_pilot.py`
creates `root_dataset/manifest.json` and the `hpc_job/` configuration/script
without overwriting existing work. It does not approve labels or submit jobs.
Root training does
**not** require SAM2 or `SAM_bundle/sam2_bundle.pt`.

**Root label-review cleanup (2026-12-02):** drag **Erase rectangle** over noisy
background, or choose a **Round/Square** add/erase brush with a visible cursor
and source-pixel radius (1-1000). **Preview size filter** highlights in amber
the disconnected regions below a chosen pixel area; **Apply filter** explicitly
removes them. All larger regions are retained, not just the largest. **Undo
edit** restores a stroke, rectangle, import or filter. Small detached roots can
also be removed by size filtering, so inspect before approval. Verification
uses only standalone label-editor tests, not segmentation or training jobs.

The desktop interface is organized like an image editor, with the scientific
image at the center rather than underneath a long list of training controls.

- **Segmentation:** settings on the left, image canvas in the center, region inspector on the right. Drag the dividers to adjust panel widths.
- **Model training:** label examples, configure custom segmentation training, and inspect the run log without shrinking the segmentation canvas.
- **Leaf completion:** fit and refine a shape for a selected mask. Select the mask in Segmentation before switching here.
- **Leaf unfolding:** select leaf-part masks in Segmentation, then preview and adjust a mirrored folded part.

Within Segmentation, **Setup** contains model loading, image input, and the
selected backend's parameters; **Adjust** contains image enhancements; **Export** contains
measurement choices, saving, batch tools, and settings files. The right-hand
inspector has separate **Regions**, **Color filter**, **Traits**, and **ROIs** tabs.

The header keeps **Open image**, **Open folder**, **Segment**, and **Export**
within reach. The canvas includes zoom/crop/pick controls, original/overlay
views, document dimensions, and a zoom readout. **Focus canvas** temporarily
hides both side panels; **Show panels** restores them. Select a region to see
its pixel area and bounding box in the inspector. Multi-selection reports a
summed area, which can double-count overlapping pixels.

Open **Quick guide** in the footer (or press **F1**) for a workflow map and
shortcuts. **Ctrl+1/2/3/4** switches workspaces. Advanced adjustments and
inference/cleanup settings can be expanded when needed; collapsing them does
not reset or disable their settings.

### UI Change Log - 2026-11-29

Saved locally in stages; **no commit or push was made** for this redesign.

1. **Visual foundation:** neutral graphite surfaces, botanical accent, consistent fields/buttons/selection states, and readable locally available fonts. No new runtime dependencies.
2. **Workspace layout:** four full-height workspaces, a larger dedicated canvas, tabbed settings, a separate region inspector, and persistent header actions.
3. **Interaction polish:** labelled mask editing tools, wrapping control rows for narrow panels, focus mode, empty-state guidance, region statistics, document/zoom information, and a quick guide. Transparency now uses a quiet square checkerboard instead of diagonal bands. Shape previews center and scale with their actual panels. Fixed overlapping training controls and let the threshold widget reach the existing 0.99 default.
4. **Verification:** added 15 Tk regression checks for navigation, small-window layout, selection, preview, delete/undo, matching mask/crop export dimensions, and training-launch wiring. Tests use synthetic images/masks and do not train models. Fixed a missing `subprocess` import and made the custom trainer path relative to the app source, not the launch directory.

The segmentation algorithms, model architectures, checkpoint formats, and
measurement/export algorithms were not redesigned. This UI pass does not
establish model accuracy. Automated UI checks passed in the existing macOS
Conda environment; fresh-install testing, screenshot-based visual review, and
Windows/Linux verification were not performed.

See [the checkpoint and handoff log](../docs/UI_REDESIGN.md) to resume work in a
new session. Run the focused UI checks from the project root with:

```bash
python -m unittest discover -s tests -p 'test_workspace_ui.py' -v
```

These tests need the app dependencies and a graphical Tk session; they skip
when those are unavailable.

## Folder Segmentation and Paired Mask Export

1. **Open folder**, choose/load **SAM2**, **Custom**, or **YOLO**, and check its settings.
2. Under the left **Export** tab, click **Segment folder** and choose an output root.
3. Confirm the run. Each successful image is saved automatically as it finishes; a separate **Batch results** save is no longer required.
4. Watch the progress window for image counts and a **live preview of each completed image** with mask outlines and measurement overlays. **Stop after current image** finishes and saves that image, then stops safely.
5. To continue later, open the original input folder, load the same model/settings, click **Segment folder**, and choose the **same output root**. Verified finished images are skipped automatically, including images with zero detected regions.

**Images with writing:** enable **Setup > Text labels > Review text during
Segment folder** before starting. The run pauses on each pending image so you
can correct its text and approve nearby names before that image is saved.
Use **Save reviewed image & next**, or explicitly **Use default names & next**
for images without usable labels. Unmatched/ambiguous masks keep their default
names. In this mode, stopping before approval leaves that image pending, not
silently saved with unreviewed names. [Full folder text-review workflow](#text-review-during-segment-folder).

Folder inference runs in a background worker for SAM2, Custom, and YOLO, so the
progress window remains responsive. Stop is cooperative: it does not kill an
active inference call or leave its export half-written. Per-image masks, CSVs,
annotated PNGs, and the batch checkpoint save after each completed image. The
combined CSV is rebuilt at normal completion or a safe stop; during a run,
the index marks it pending (an existing combined CSV can still describe the
previous run).

**Live folder preview:** the progress window displays the latest saved
`<image>_annotated.png`, including gold mask boundaries, green PCA length axes,
blue width axes, and the measurement legend (length, width, area, orientation).
Labels follow the **Labels** setting captured at run start; physical units
follow that image's applied calibration. It previews all exported regions,
independent of the main canvas's selection/overlay switches. Use **+ / -**
to enlarge/shrink, the scrollbars to pan, and **Fit** to see the whole report.
The preview updates for new, reused, and repaired images, and remains visible
when stopped or finished. **Previous / Next** or the **Completed images**
dropdown lets you review any earlier result while segmentation keeps running.
The dropdown fills as results finish, with numbered filenames, status, and
region counts; numbered entries distinguish identical filenames from different
sources. It includes saved, reused, repaired, and explicitly marked failed
attempts. It is disabled until the first result is available.
Use **Search** next to the dropdown to filter filenames by case-insensitive
substring (for example, `maize` matches `maize_A.png` and `maize_B.png`).
**Clear** restores the full list. Searching does not change the displayed image,
zoom, or Live/Reviewing mode. New results are checked against the active filter.
No matches disables the dropdown with an explicit message; if your displayed
image is outside the filter, the preview stays visible and the dropdown says
so. Previous/Next and Live still navigate the complete history, not just matches.
Manual navigation pins the selected
image (including its zoom/pan); new results do not interrupt your review. The
position indicator shows **Reviewing** and updates as more results finish.
Click **Live / Latest** to jump to the newest result and follow future results
automatically again. Even Next at the newest image stays in Reviewing mode
until you choose Live. Choosing the newest dropdown entry also stays in
Reviewing mode until you click Live. Dropdown selection stays synchronized
with Previous/Next and Live; new results do not change a pinned selection.
Navigation also works after stopping or finishing.

This is a read-only, downsampled display of the saved report, not another
segmentation pass. It does not move your editing canvas to a different image,
change masks/measurements, or reduce saved report resolution. Failed source
images have their own explicit error card, avoiding stale results; failures do
not interrupt a pinned review. History contains completed results/error cards
from this run in completion order, including reused and repaired images. Only
lightweight report paths/metadata are kept for older entries, with thumbnails
loaded asynchronously on demand. Closing/restarting the progress window resets
its in-memory history; the per-image reports remain on disk.
Missing/unreadable previews are explicitly reported without failing otherwise
saved masks/CSVs or breaking stop/resume.

Resume checks source bytes, loaded model identity, inference settings, and
saved-file checksums rather than just filenames. Changed images/model settings
are processed into new image folders; earlier outputs remain untouched. Changes
only to calibration, measurement flags, report labels, or crop/export settings
rebuild exports from valid saved masks **without rerunning segmentation**.
Missing/corrupt derived reports are repaired the same way. Older outputs without
resume metadata require explicit confirmation before their masks can be reused.
See [safe stop/resume details](../docs/FOLDER_EXPORTS.md#progress-safe-stop-and-resume).

```text
chosen_output/
  batch_results.json
  phenotypes_combined.csv         all saved regions, one row per mask
  leaf_01/
    leaf_01.image.png             original RGB analysis canvas
    leaf_01.segmented.png         model-input/processing preview
    leaf_01_annotated.png         automatic measurement overlay report
    leaf_01_0001.mask.png         full-image white-on-black binary mask
    leaf_01_0001.mask.crop.png    padded cropped binary mask
    leaf_01_0001.crop.png         matching transparent RGBA segment
    leaf_01_0002.mask.png
    leaf_01_0002.mask.crop.png
    leaf_01_0002.crop.png
    mask_manifest.csv
    leaf_01.mask_bundle.json
    leaf_01_phenotypes.csv        this image's region measurements
  leaf_02/
    ...
```

**Both binary masks are always saved**, including individual/selected exports.
The full mask has exactly the saved `image.png` canvas dimensions. The cropped
mask and RGBA segment use identical crop coordinates/dimensions, with **8 px
padding** by default, clipped at image edges. Change **Padding (px)** under
Export (0 gives a tight crop). Binary masks preserve holes, fragments and all
foreground pixels; halo erosion/feathering/closing affects the visual RGBA
segment only. Use binary masks, not softened alpha, for quantitative analysis.
If rotation was applied, the reference is the rotated analysis canvas, not
unrotated input-file coordinates; no inverse mapping is guessed.

**Naming is shared across individual, selected, folder, and phenotype-table
exports:** `<image>_<region number padded to 4 digits>`. Mask-list row 0 maps
to `_0001`; selecting row 5 alone still exports `_0006`, not `_0001`. CSVs
include both zero-based `segment_idx` and the filename `segment_id`. This is
a mask-row identifier, not biological tracking; deleting/reordering masks or
loading only a subset can change row-based numbers. Original source names
are retained when loading portable bundles, avoiding `leaf.image.image` names.

Individual **Selected masks / All masks / Phenotype tables** also create an
image-named folder inside the chosen root. Phenotype tables, when requested,
are stored there alongside the masks. Same-stem inputs such as `leaf.png`
and `leaf.jpg` get separate `leaf__png` / `leaf__jpg` directories; remaining
collisions get a source-path suffix. Existing folders are never silently
replaced: newly generated image folders get `__002` etc. **Segment folder**
resumes in the chosen root; previous index/combined-table snapshots are kept as
`*.previous_001.*`, etc. Explicit cached **Batch results** re-export still
creates a fresh `batch_export` subfolder when that root already has a batch
index/table. The completion dialog reports the exact output directory.

Images with zero detections still get an image/bundle folder with an empty
mask list. Failed images are listed in the index/dialog, not exported using
old cached predictions. Complete per-image folders are published only after
all their files save successfully. **Load batch results** opens the output
root; portable JSON/CSV store relative file paths. Legacy tight-crop bundles
remain readable, and new padded crops can be reconstructed using `crop_bbox`.
The **Batch results** button remains available to export valid cached results
again. No model accuracy is implied by successful export.

### Automatic Folder Phenotype CSVs

**Segment folder** automatically writes `<image>_phenotypes.csv` in each
image folder and **`phenotypes_combined.csv`** at the run's output root. The
same tables are included when re-exporting **Batch results**; no extra button
or checkbox is required. Each row is one **segmentation mask region**, not
an image-level average or a guaranteed biological leaf.

The tables use the canonical phenotype engine and the measurement groups
selected under **Export > Measurements**. Groups and **applied** per-image
or explicitly shared folder calibration are captured when the run starts.
Calibrated images get mm/mm^2 fields; uncalibrated images keep pixel values
and blank unavailable physical fields in the combined CSV. Typing a scale
without applying it does not calibrate the export.

Rows include source image/name, `image_folder`, `segment_idx`, `segment_id`,
matching `Segment`, mask/crop filenames, model provenance, method version,
applied scale and QC flags. Resolve a file from the combined table as
`output_root / image_folder / mask_png` (or `mask_crop_png` / `crop_png`).
Use **`image_folder` + `segment_id`** as the within-run join key: different
input extensions can legitimately share a source stem/segment prefix.

An image with zero detections gets a **header-only** phenotype CSV, with no
fake zero-valued organ row. Failed image exports are excluded from the
combined table and listed in `batch_results.json`. Measurement failures keep
an identifiable `qc_flags=measurement_error` row with an explanation and
blank unavailable traits; review QC before downstream analysis. If writing
the combined file fails, per-image tables remain intact and the index/dialog
report the failure explicitly. The combined CSV is assembled with a streaming
header-union merge, not by retaining all image rows in memory.

These tables measure segmentation regions. Native manually drawn curves,
angles and named ROIs remain in their separate **Export ROI CSV** workflow.

### Automatic Annotated Folder Images

**Segment folder** also saves **`<image>_annotated.png`** inside every
successful image folder; cached **Batch results** re-exports include it too.
The report shows the mask outlines, PCA length/width axes, area and
orientation, using the same geometry definitions and per-image calibration
as the phenotype table. Estimated shapes and ambiguous orientations remain
explicitly marked. These four geometry annotations are drawn even if those
CSV measurement groups were not selected.

No canvas overlay toggle needs to be on. Batch reports show **all exported
regions**, ignoring the current image's Selected regions scope. **Show labels**
(under Export > Measurements > Measurement overlays, or Labels in Traits)
is captured at run start: enabled adds region IDs and a readable measurement
side panel; disabled exports only outlines/axes at the original image size.
With labels enabled, the source image stays native-resolution at the top
left, but the report canvas grows to include the side panel.

Reports use original RGB, never the enhanced preview or crop. The raw
`.image.png`, masks and CSV values are unchanged. **Annotated PNGs are
presentation images, not aligned training inputs or binary masks.** Pair
the raw `.image.png` with full masks, or the RGBA crop with its matching
cropped mask, rather than substituting the labelled report.

Zero detections still produce a report; with labels enabled its legend says
No regions detected. CSV measurement-error regions get a QC warning card
instead of numeric labels. If rendering/saving the annotated PNG alone fails,
valid masks and CSVs are kept; the batch index/completion dialog records the
missing report and error rather than claiming success. Report paths and label
settings are recorded in the portable image bundle and batch index.

See [folder export checkpoints and verification](../docs/FOLDER_EXPORTS.md).
The original paired-mask checkpoint passed 162 tests, and the phenotype CSV
checkpoint passed 178. The annotated-image checkpoint passed 192; the progress,
safe-stop and resume follow-up brings the complete suite to **220 passing
tests**, including 28 new resume/stop/integrity checks. Changes include the
shared background folder scheduler, GUI-free inference snapshots, versioned
completion proofs, same-root recovery, output locking, and export-only repairs.
Tests use real Tk commands/file roundtrips and mocked model inference;
no model training or accuracy validation is implied. Nothing is committed.
The live-preview follow-up adds a bounded report-thumbnail loader and a
read-only, zoomable viewer inside the progress window; checkpoint and resume
formats are unchanged. That checkpoint passed **232 tests**, including
12 new preview regressions, and `git diff --check` passes.
See [the preview work log](../docs/FOLDER_EXPORTS.md#live-completed-image-previews)
for implementation and verification details.
The Previous/Next follow-up adds pinned review, a position/mode indicator,
Live / Latest, and an independent bounded report reader. It changes neither
saved result formats nor segmentation/resume fingerprints. The complete suite
at that checkpoint passed **245 tests**, including 13 new history/navigation regressions;
`git diff --check` passes. Nothing is staged or committed.
The completed-image dropdown follow-up adds direct indexed jumps using the same
asynchronous history reader and pinned selection, without changing inference,
saved artifacts, or resume behavior. See the dropdown checkpoint in the
[folder export work log](../docs/FOLDER_EXPORTS.md#completed-image-dropdown).
The full suite passed **252 tests on recheck**, including 7 new dropdown
regressions. An initial native-GUI run hit window mapping/destruction failures
in existing tests; the isolated checks and full rerun passed without disabling
tests. Inference remains mocked. `git diff --check` passes; nothing is committed.

### Filename Search and Local Checkpoint

Added a filename-only Search field and Clear button to the completed-image
dropdown. Filtered choices map to their original history entries, so choosing
the first match cannot accidentally load a different image. Pinned review,
Live updates, and safe stop/resume are unchanged. Three focused GUI examples
passed: mixed-case matching/clear, a filtered jump to the third image, and a
no-match filter receiving a new matching result during segmentation. Inference
was mocked; no full-suite rerun was performed for this small follow-up. Earlier
test totals above are historical checkpoints, not a new full-suite result.

This checkpoint includes the accumulated app, documentation, tests, and
dependency lists in a user-authorized local commit. Earlier "not committed"
notes describe those earlier checkpoints. Commit identity for this checkpoint:
`nirwan1265 <tandukar.nirwan@gmail.com>`; it is not a GitHub push or account login.
Unrelated research notes/outputs are outside the app commit.

**File-size policy:** commit files must be **strictly below 25,000,000 bytes**
(decimal 25 MB, also below 25 MiB). New model checkpoints, the current large TIFFs,
and the oversized Keynote file are ignored and remain local. OS metadata,
generated Python bytecode, local environments and generated auricle exports
are ignored; previously tracked metadata/bytecode are removed from Git's index
only, not deleted locally. Existing small tracked assets (including older
already-tracked model files) are preserved; ignore rules do not untrack them.
Gitignore cannot express a file-size condition, so every staged blob is checked
before this commit; future large files need their own ignore rule or a separate
data/model distribution route. No history rewrite or remote push is included.

## Phenotype Measurements

After segmentation or loading/editing masks, the app automatically measures
the current mask regions in the background. It works with SAM2, YOLO, and
custom segmentation; no new model training is required for these measurements.

1. Select a region, then click **Inspect measured traits** or open the right-hand **Traits** tab.
2. Open the left dock's **Export** tab, then **Open phenotype table** for all regions. Selecting a table row selects that mask and exposes every trait in Traits.
3. Use **Export image phenotypes CSV** or **Export cached folder phenotypes CSV** for analysis in R, Python, Excel, or a downstream genetics workflow. Folder export also reads unvisited saved batch bundles; it does not segment unprocessed images automatically.
4. The existing header **Export > Masks and phenotype tables** also uses the same measurement engine and provides individual and joint-summary CSV files alongside masks.

| Group | Examples |
| --- | --- |
| Size | Pixel area, straight PCA length/breadth, transverse breadth, minimum-area calipers, maximum Feret diameter, image-axis bounding width/height. |
| Shape | Perimeter, hull area, solidity, extent, circularity, eccentricity, aspect ratio, equivalent diameter, centroid, orientation. |
| Color | Original-tissue RGB/HSV statistics, floating-point Lab L*/a*/b*, circular hue mean, RGB greenness proxies. |
| Quality/provenance | Components, holes, border contact, angular-outline review, estimated geometry, observed/predicted areas, source image, mask row, model/class/score, method version. |

### Measurement Overlays and Annotated Images

After segmentation, open **Export > Measurements > Measurement overlays**
and enable **Show measurement overlays**. Quick **Measurements / Labels**
switches are also available in the right-hand **Traits** tab.

- Gold outlines show the mask boundary, green lines show **PCA length**, and blue lines show **PCA width**. Labels show region ID, length, width, area, and orientation.
- **Show labels** hides/shows the text without hiding outlines or measurement axes. Turn off **Show measurement overlays** to hide everything from the canvas.
- Choose **All regions** or **Selected regions** to control both the canvas and annotated export. Region IDs match the current zero-based mask list, not persistent biological IDs.
- Labels use **mm / mm^2** only after applying calibration; otherwise they use **px / px^2**. Changes to masks or calibration refresh annotations automatically.
- Orientation follows the phenotype table: **0 degrees is image-right; positive angles are clockwise**. The axis is undirected, not a leaf-tip direction. Near-round masks are marked **ambiguous**. Length/width are straight PCA projection spans, not curved midrib length or local blade width.
- Completed/inferred shapes are marked **ESTIMATED**, not presented as observed tissue. Every mask row is included in All regions; remove unwanted background/duplicate masks before reporting.

Click **Export annotated image...** for **PNG** (recommended, lossless) or
JPEG. The export uses the original RGB image and current masks, not a screen
capture, crop preview, or enhanced image. It honors scope and the Labels
setting even if canvas overlays are disabled. With labels enabled, a readable
legend/measurement rail is added to the right; the source image retains its
native resolution at the top left. Without labels, export dimensions match
the original image and only outlines/axes are drawn. Padding in labelled
reports is for presentation, not additional specimen area.

These are separate presentation images, **not analysis masks**. The source
RGB, binary masks, and numerical measurement definitions are unchanged;
export refuses to overwrite the source image. Preview annotations are
suppressed on unaligned crop/custom views and during ruler calibration.
With overlays enabled, selecting a mask keeps the full image visible so its
measurements remain aligned. For crowded scenes, use Selected regions.

### Native Curved Ruler, Angles, and Named ROIs

No ImageJ/Fiji installation, Java, or loaded AI model is required. Open an
image, then use **Curved ruler**, **Angle**, or **Named ROIs** above the canvas.
The right-hand **ROIs** tab contains drawing and management controls.

1. **Curved ruler:** click points along a leaf/stalk, or hold and drag to trace freehand. Choose **Finish** or press **Enter**. **Undo point** removes the last vertex; **Esc / Cancel** discards only the unfinished trace. Length is the sum of the traced straight segments, not the endpoint chord or an automatically inferred midrib.
2. **Angle:** click **endpoint, corner/vertex, endpoint**. The second point is the corner; the third saves a 0-180 degree angle with a visual arc. This is a manually defined angle, distinct from a mask's PCA orientation.
3. **Polygon ROI:** in **ROIs**, click **Polygon**, mark its border, then **Finish** to close it. Self-crossing/degenerate borders are rejected. Area counts foreground pixels in the rasterized polygon, not analytic polygon area.
4. **Mask ROI:** select one or more masks in **Regions**, switch to **ROIs**, and choose **From masks**. This creates independent named snapshots, preserving every fragment and hole. Completed masks retain the **ESTIMATED** flag. Later segmentation edits do not change those snapshots.

Enter an optional **ROI name** while drawing, or select a row and **Rename**
afterwards. Names are unique per image; stable ROI IDs survive renames and
JSON reloads. Select rows to highlight them, **Delete** unwanted ROIs, and
use **Undo ROI edit** for additions, renames, deletions, and imports. This
history is separate from segmentation-mask Undo. **Show ROIs / Labels**
control canvas visibility without deleting measurements.

Curved lengths use **mm** only after applying the existing ruler calibration;
otherwise they use **px**. Areas similarly use mm^2 or px^2; angles stay in
degrees. Calibration changes update displayed/CSV measurements without moving
the drawn points. Zoom, pan, Fit, and window resize do not change geometry.

**Save JSON** explicitly saves this image's named ROIs for a future session.
**Load JSON** validates the complete file before replacing current ROIs, asks
before replacement, and allows **Undo ROI edit** afterwards. The native file
stores points/exact mask runs, names, IDs, and an RGB image fingerprint. It is
not an ImageJ `.roi`/`.zip` file. Imports require matching image dimensions and
pixels; renamed/moved copies are accepted if their decoded RGB is identical.
Saved calibration is informational and is **not automatically applied**.
**Export ROI CSV** writes all current-image manual ROI measurements separately
from the segmentation phenotype CSV.

ROIs remain in memory per image/frame during the session, but are **not
automatically saved**. Cropping, rotating, or changing the working image uses
a separate frame; old ROIs are not silently stretched or rotated onto it.
Switching tools or showing a different preview cancels unfinished drawings.
Use **Named ROIs** or select an ROI row to return to the full image. Source
images and segmentation masks are never modified by these tools.

These are manually traced **2D projected measurements**, not automatic
anatomical landmarks or 3D measurements. The existing annotated-mask PNG/JPEG
export remains a segmentation report; native manual ROIs are persisted in
their own JSON and measured in their own CSV. See
[the native ROI implementation log](../docs/NATIVE_ROI_TOOLS.md).

### Pixels Versus Millimeters

Measurements default to **pixels / pixels squared**, not invented physical
units. To calibrate against a ruler in your image:

1. Open the image and click **Scale** in the canvas toolbar (or **Export > Measurements > Draw ruler line**).
2. Drag along a known ruler length, or click its two endpoints. The tool shows the full image and pixel distance; zoom/Fit remain available. Press **Esc** to cancel.
3. Enter the reference length in **mm**, check the calculated **px/mm**, and click **Apply calibration**.

This works before or after segmentation and updates millimeter and
square-millimeter traits automatically. The line uses original-image pixels,
so zooming, panning, and window resizing do not change its measured length.
Cancel, invalid values, or a changed image leave the previous calibration
untouched. Annotations do not alter the source image or masks.

Alternatively, enter **Scale (px/mm)** manually under **Export > Measurements**
and click **Apply**. For example, 150 pixels across a known 10 mm reference
means **15 px/mm**. Length divides by 15; area divides by 15 squared.
Blank + Apply returns that image to pixels.

A scale is image-specific for the current session unless you explicitly
enable and confirm **Use scale for this folder**. Only do that for a shared
imaging scale and specimen plane; explicit per-image overrides take precedence.
Calibration factors are included in CSV files. Reapply/verify them in a new
session or after changing image resolution/camera geometry.
Use a long ruler reference at the same specimen plane; this isotropic scale
does not correct perspective or lens distortion.

**These are 2D projected traits.** Bounding-box height is not true plant
height. A single image does not provide tissue thickness, 3D surface area,
volume, mass, or pigment concentration. PCA length is a straight span, not
curved midrib length. Color and greenness proxies depend on illumination and
camera settings; they are not NDVI or chemical assays.

### Measurement Integrity

- Analysis uses the original image and aligned binary mask, not colored overlays or enhancement previews. Misaligned inputs get an explicit error, not a silently stretched mask.
- Holes and every connected component are retained. Raw binary mask exports now preserve exact segmentation pixels; closing/erosion/feathering affect visualization RGBA crops only. Use binary masks, not cleaned/feathered alpha crops, for quantitative analysis.
- Known inferred/completed pixels are excluded from color measurements. Geometry is labelled estimated. Portable bundles now preserve `geometry_source` and optional `.predicted.png` sidecars; keep those files with the bundle. Unknown observed color remains missing.
- Older bundles may lack completion provenance. The app cannot identify previously invented tissue pixels from an unlabelled binary mask alone; review or regenerate those exports before using their colors.
- One mask row is not necessarily one leaf or other organ. Remove background, duplicate, or unwanted masks before analysis. Joint summaries distinguish summed area from union area so overlaps are visible; dimensionless ratios are not meaninglessly summed.
- QC flags are review cues, not automatic biological diagnoses. Perimeter/circularity and small/coarse outlines are particularly sensitive to segmentation and pixel resolution.

### Phenotyping Change Log - 2026-11-29

Saved in stages without commits or pushes. Replaced duplicate measurement
paths with a common **version 2.0** engine; fixed clipped rotated dimensions,
largest-fragment-only geometry, incorrect full-image extent, and inferred-color
contamination. Added live Traits/table views, calibration, folder CSV export,
QC/provenance, and pixel-preserving binary exports.

**2026-11-30 update:** added non-destructive measurement axes/labels,
All/Selected scope, automatic calibrated units, explicit estimated/ambiguous
labels, and original-resolution PNG/JPEG annotated reports. Saved without
staging, committing, or pushing. Implementation and verification checkpoints
are recorded in `docs/PHENOTYPING.md`.

**Native tools update (2026-11-30):** added a curved/polyline ruler, three-point
angle with an arc, polygon/exact-mask named ROIs, rename/show/hide controls,
independent ROI undo, explicit JSON save/load, and separate manual ROI CSV.
The ROI inspector scrolls and uses compact wrapping controls on small windows.
Latest complete suite: **137 tests passed**, including **26 native ROI tests**.
No new dependencies, staging, commits, or pushes. See `docs/NATIVE_ROI_TOOLS.md`.

Some corrected definitions change numerical results from older CSV exports.
Retain `measurement_version` and regenerate datasets consistently rather than
mixing old and new measurements. See [the full field definitions and checkpoint log](../docs/PHENOTYPING.md).
The auricle reference script informed this generic workflow; anatomy-specific
tip/chord/depth traits and XLSX reporting are not added in this pass.

Original phenotype checkpoint: **72 automated checks passed**, including 30 new geometry,
color, calibration, QC, and phenotype UI/export tests plus the 42 existing
checks. An existing saved auricle image/mask bundle was also measured as a
smoke test without changing its files. This does not replace biological or
physical-reference validation.

## YOLO Segmentation

Choose **YOLO** in the Setup model selector to use instance segmentation
without loading SAM2. SAM2 and Custom model remain separate options: switching
backends preserves their loaded models and parameter values. An explicit
backend selection takes precedence over the older custom-model checkbox.

### Install the Optional Runtime

From the project root, in the same environment that launches the app:

```bash
python -m pip install -r requirements-yolo.txt
python app/plant_segmenter.py
```

This adds Ultralytics 8.3+ (8.x) and enforces the project's PyTorch/Torchvision
minimums. Installing packages can change their resolved versions; prefer the
separate environment below if your current SAM2 installation must stay untouched.
Ultralytics is no longer installed by the core
`requirements.txt`. The app does not import Ultralytics or download YOLO
weights at startup. SAM2/custom-model mode works without it.

To avoid changing a working SAM2 environment, use a separate environment:

```bash
python3.11 -m venv .venv-yolo
source .venv-yolo/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-yolo.txt
python app/plant_segmenter.py
```

Tkinter must be available as described in Installation. SAM2 itself needs
its separate installation only if you also want SAM2 in this environment.

### Download or Load a Model

1. Choose **YOLO** in **Setup > Model**.
2. Choose a YOLO11 Nano/Small/Medium/Large/Extra large segmentation preset and download folder. Nano is the smallest starting option.
3. Click **Download**. The app fetches that checkpoint from Ultralytics' official GitHub assets release, shows progress, and supports cancellation. Existing valid cached downloads are reused. Default folder: `~/.cache/plant-segmenter/yolo`.
4. Click **Load model** after the download, or **Browse** for your own trusted segmentation `.pt` checkpoint and load it. Loading an existing file never implicitly downloads a missing model.
5. Use **Classes** to inspect the loaded model's class IDs. Open an image and click **Segment**, or open the left dock's **Export** tab and click **Segment folder**.

Use a segmentation checkpoint (`yolo11n-seg.pt`, for example), not a
boxes-only detector. A custom segmentation checkpoint may simply be named
`best.pt`; the app checks the loaded task rather than relying on the filename.
Only load trusted weights, since PyTorch checkpoint loading can execute code.
No images are uploaded to perform inference.

### Independent Settings

| Setting | Meaning |
| --- | --- |
| Confidence | Minimum object detection score; higher generally keeps fewer objects. |
| NMS IoU | Duplicate suppression overlap threshold for NMS-based models such as YOLO11; not SAM2's predicted mask quality. End-to-end/NMS-free models may ignore it. |
| Image size | Model input resolution, in multiples of 32; larger uses more compute/memory. |
| Max objects | Maximum instances per image. |
| Min area (px) | Minimum mask area in the original image's pixel coordinates. |
| Device | CPU, supported Apple MPS, or NVIDIA CUDA/GPU index. |
| Class IDs | Blank for all, or a comma-separated list such as `0,2,5`. |
| High-resolution masks | Request masks on the original image canvas. Lower-resolution padded masks are unpadded and restored before use. |
| Apply image adjustments | Off by default; explicitly enable to feed the adjusted image to YOLO. |

Each detected instance becomes an individual mask, including instance zero.
Masks use the shared inspector, selection, edit/combine/duplicate/delete,
completion/unfolding, measurement, and export tools. **Refine** remains a
SAM2-specific operation and requires explicitly selecting/loading SAM2.
Disconnected pieces belonging to one YOLO instance are not split into new
objects. Areas and bounds are calculated from its full-resolution mask.

Class labels and scores appear in the inspector. Mask manifest CSV files add
`model_source`, `class_id`, `class_name`, `confidence`, and `model_weights`;
portable JSON bundles preserve the same provenance on reload. Existing
measurement columns remain unchanged. Scores describe the original model
prediction, not the accuracy of a subsequently edited/completed mask.

Saving/loading settings preserves YOLO options and paths but never executes
a checkpoint or initiates a download. **Segment folder** now saves each image
automatically to the chosen output root, as well as caching results for review.
Use **Export > Batch results** only to export cached results again.

### What Pretrained Models Know

The downloadable YOLO11 checkpoints are COCO-trained general-object models.
They are **not trained to identify individual leaves, kernels, lesions, or
your other user-defined phenotypes**. An empty prediction on a plant image
does not necessarily indicate an integration error. Use SAM2/custom
segmentation, or load an appropriately trained YOLO segmentation checkpoint.
Use **Model training > Separate masks per object > Train > Model family: YOLO** to fine-tune a segmentation model
on your corrected instance masks (workflow below). Normal instance segmentation
does not reconstruct hidden leaf boundaries.
See the [official YOLO11 model guide](https://docs.ultralytics.com/models/yolo11/)
and [segmentation documentation](https://docs.ultralytics.com/tasks/segment/).

### Troubleshooting and Licensing

- **Optional runtime missing/too old:** install `requirements-yolo.txt` with the same interpreter used to launch the app. The GUI reports the dependency problem without disabling SAM2.
- **`torchvision::nms` missing / incompatible C++ operators:** PyTorch and Torchvision must be a compatible pair in that environment. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) and [Torchvision compatibility table](https://github.com/pytorch/vision#installation). Prefer a separate environment rather than blindly upgrading the one running SAM2.
- **No masks:** check the model's classes, class filter, confidence, and minimum area. A detection-only checkpoint is rejected rather than presented as segmentation.
- **GPU failure/out of memory:** select CPU or reduce input size/model size. No silent switch to another backend occurs.
- **Downloads:** require network access to GitHub; inference with local weights runs locally. Cancel/error handling removes the active partial download; a final checkpoint is installed only after a completed archive download.
- **Licensing:** review Ultralytics' [AGPL-3.0 / Enterprise options](https://www.ultralytics.com/license) before distribution or commercial use. Adding this backend does not change this repository's license automatically.

### YOLO Change Log - 2026-11-29

Saved in four stages without commits or pushes: optional adapter/downloads;
model/settings panel; single-image/folder and export integration; tests/docs.
See [the YOLO checkpoint log](../docs/YOLO_INTEGRATION.md) for the saved stages
and exact verification results.

Verification: **42 automated checks passed** across the workspace and YOLO
adapter/UI. In an isolated macOS CPU environment, a real YOLO11 Nano model
also produced six instances on Ultralytics' public sample image, both through
the adapter and through the GUI's queued workflow. This is an integration
smoke test, not a plant-phenotyping accuracy benchmark. GPU and other-platform
tests were not performed; the existing SAM2 environment was not upgraded.

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Installation

### Complete Conda Setup (SAM2 And YOLO)

Use one permanent, dedicated environment named **`plant-segmenter`** for the
app. Conda manages its Python/Tk runtime; pip installs the app's Python
packages **inside that environment**, not in `base`. Do not also create a
`.venv`. This is an alternative to the basic setup below, not an extra
environment layered on top of it.

The full setup also sets `PYTHONNOUSERSITE=1` **for this environment only**,
preventing unrelated `pip --user` packages from shadowing its dependencies.

**Create once on macOS or CPU-only Linux**, from the project root:

```bash
SAM2_BUILD_CUDA=0 conda env create -f environment-full.yml
conda activate plant-segmenter
python -m pip check
```

`environment-full.yml` installs Python 3.11, Tk, pip/Git, the core requirements,
the optional YOLO requirements and Meta's SAM2 package from a pinned upstream
revision verified with the app. It resolves Torch/Torchvision together in the
new environment. The CUDA extension is disabled for this command; Apple GPU
acceleration uses MPS, not CUDA. This recipe is not an exact cross-platform
lockfile or a CUDA/HPC build selector. NVIDIA users should use the manual
setup below to select a matched CUDA-enabled PyTorch build first, then install
both backends. Windows SAM2 users should follow Meta's WSL guidance below.

If `plant-segmenter` already exists, **do not delete or overwrite it**. Activate
it if already configured, or create an additional environment with
`conda env create -f environment-full.yml -n plant-segmenter-new` and activate
that name instead.

**Run in each new terminal** (from this repository's folder):

```bash
conda activate plant-segmenter
python app/plant_segmenter.py
```

The prompt should show `(plant-segmenter)`. Check the interpreter if unsure:

```bash
python -c "import sys; print(sys.executable)"
```

It should point inside the `plant-segmenter` environment, **not** directly to
Anaconda's `bin/python` in `base`. To run without activating the terminal:

```bash
conda run --no-capture-output -n plant-segmenter python app/plant_segmenter.py
```

In the app, use **SAM2 > Load bundle** for `SAM_bundle/sam2_bundle.pt`. For YOLO, use
**Download** for an official segmentation base or **Browse/Load** for trusted
trained `.pt` weights. A SAM2 bundle is not a YOLO checkpoint; model weights
are separate from installing the backends. Stock YOLO COCO weights do not
automatically recognize your plant phenotypes.

**Check both backends**, using the same activated interpreter:

```bash
python -m pip check
python -c "import torch, torchvision; from torchvision.ops import nms; print('Torch:', torch.__version__, 'Torchvision:', torchvision.__version__); print('NMS:', nms(torch.tensor([[0.,0.,10.,10.]]), torch.tensor([0.9]), 0.5))"
python -c "from sam2.build_sam import build_sam2; from ultralytics import YOLO; print('SAM2 + YOLO imports OK')"
```

If you see `operator torchvision::nms does not exist`, first check the Python
path: a mismatched Torch/Torchvision pair in `base` can fail **before** the app
reads any checkpoint. Switching Load checkpoint/Load bundle or redownloading
weights cannot repair that import error. Close the old app and restart it
from the dedicated environment. Follow the
[official Torchvision compatibility table](https://github.com/pytorch/vision#installation)
if repairing a different environment; do not blindly upgrade `base`.

On the macOS/CPU setup, SAM2 may warn that its optional `_C` extension is
unavailable and that some post-processing is skipped. This is expected when
`SAM2_BUILD_CUDA=0`; it is different from the fatal missing `torchvision::nms`
import error. Core SAM2 segmentation still works, with the extension-related
post-processing limitations described in Meta's installation guide below.

See [the permanent environment setup record](../docs/PERMANENT_ENVIRONMENT.md)
for the local installation path, tested versions and verification results.

### Conda Quick Start (Recommended)

Install Conda first (Miniconda, Miniforge, or Anaconda), then run these commands
in a terminal. If the project is already downloaded, skip the clone and enter
its existing folder instead. If `git` is unavailable, use GitHub's **Code >
Download ZIP**, extract it and open a terminal in that project folder; Git
will be included in the Conda environment for the later SAM2 install.

```bash
git clone https://github.com/nirwan1265/Image-Segmentation.git
cd Image-Segmentation
conda env create -f environment.yml
conda activate plant-segmenter
python -m pip check
python -m tkinter
```

Close the small Tk test window, then launch the app:

```bash
python app/plant_segmenter.py
```

The environment file installs **Python 3.11, Tk, pip and Git** from conda-forge,
then installs the Python packages in `requirements.txt` with pip. There is no
need to create a `.venv` inside this Conda environment, install packages in
`base`, or install Tkinter with pip. Create the environment once; in each new
terminal, run `conda activate plant-segmenter` before launching the app.

**Choose a backend after installing the app packages:**

| What you want to use | Additional step |
| --- | --- |
| SAM2 | Install Meta's `sam2` package using [step 3](#3-install-sam2-separately), then obtain a checkpoint/bundle and matching config. |
| YOLO | `python -m pip install -r requirements-yolo.txt`, then use Setup > YOLO > Download/Load model. |
| Custom segmentation / mask completion | No SAM2 or YOLO package is needed for inference. Load/train a compatible custom checkpoint. |

For example, on **macOS or CPU-only Linux**, install SAM2 in the activated
environment without its optional CUDA-extension build, then start the app:

```bash
SAM2_BUILD_CUDA=0 python -m pip install "git+https://github.com/facebookresearch/sam2.git"
python app/plant_segmenter.py
```

Skipping this extension omits some SAM2 mask post-processing. Follow the
[official SAM2 installation guide](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)
for CUDA builds and platform limitations. Meta recommends WSL/Ubuntu on Windows;
the GUI also requires a working graphical session (for example, WSLg).

**NVIDIA GPU/HPC users:** use the manual method below if you need to choose a
specific PyTorch build. Install a matched Torch/Torchvision pair using the
[official PyTorch selector](https://pytorch.org/get-started/locally/) for your
OS, driver and compute platform **before** installing `requirements.txt`.
The environment file does not select a CUDA version or guarantee GPU support.
CUDA is for supported NVIDIA hardware; supported Macs can use MPS if their
installed PyTorch exposes it. Choose CPU when no accelerator is available.

### Manual Conda Setup (Alternative)

Use this **instead of** `conda env create`, not in addition to it:

```bash
conda create --name plant-segmenter --override-channels -c conda-forge python=3.11 tk pip git -y
conda activate plant-segmenter
python -m pip install --upgrade pip
# For NVIDIA GPU/HPC: install the matched PyTorch pair from the selector here.
python -m pip install -r requirements.txt
```

Then install the backend(s) you need from the table above. Prefer a fresh
environment if your current one has conflicting packages. Install Conda
packages first and pip packages afterward; do not mix `pip --user` or system
Python packages into it. See [Conda's environment guidance](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#using-pip-in-an-environment).

### Package Files and Checks

| File | Purpose |
| --- | --- |
| `environment.yml` | Conda setup: Python 3.11 + Tk + pip/Git, followed by `requirements.txt`. |
| `environment-full.yml` | Alternative complete Conda setup, adding both YOLO and pinned official SAM2. Uses the same environment name; create one setup, not both. |
| `requirements.txt` | Main GUI, image processing, PyTorch, training/analysis helpers, and stronger completion encoders. |
| `requirements-yolo.txt` | Optional Ultralytics segmentation backend and compatible minimum PyTorch versions. |
| `requirements-extras.txt` | Optional presentation, plotting/demo helpers (`python-pptx`, seaborn, Gradio); not required for the GUI. |

Optional extras, if you use those separate scripts:

```bash
python -m pip install -r requirements-extras.txt
```

These files specify compatibility minimums, not a fully pinned cross-platform
lockfile. Pip resolves the available package versions for your platform.
Model weights and the SAM2 implementation are not included in `requirements.txt`
or `environment.yml`. Large checkpoints remain ignored in Git and must be
downloaded/shared separately. Do not copy `.venv` or Conda environment folders
from another computer.

Check the interpreter, dependencies and backend availability from the project root:

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
python -m pip check
python -c "import numpy, cv2, PIL, torch, torchvision, hydra, omegaconf; print('Core imports OK'); print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

For SAM2 or YOLO, also verify the backend you installed:

```bash
# SAM2 only
python -c "from sam2.build_sam import build_sam2; from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator; print('SAM2 imports OK')"
# YOLO only
python -c "from ultralytics import YOLO; print('YOLO import OK')"
```

The commands above are checks you run in your own environment; package import
success does not validate a checkpoint, model accuracy, or every GPU operation.
See the detailed installation and troubleshooting steps below. Homebrew is
**not** needed for Python/Tk when using the supplied Conda setup.

**Fresh-install verification (2026-11-30):** after a compatibility fix constraining
OpenCV to version 4 (`opencv-python>=4.7.0,<5`), the complete Conda/pip setup
and separate SAM2 installation succeeded in a new, isolated macOS ARM64
environment. The real app entry point opened all four workspaces with no Tk
callback errors. Loading the existing SAM2 bundle and invoking Segment on a
downsampled sample image produced six real mask proposals on CPU. Dependency
checks and a Torchvision NMS operation passed. Existing environments were not
modified. This is a runtime smoke test, not segmentation-accuracy, full-suite,
YOLO, GPU, or cross-platform validation. See the
[fresh-environment test report](../docs/FRESH_ENVIRONMENT_TEST.md) for versions,
parameters, warnings and isolation checks.

### 1. Choose Python and Open the Project

Use Python 3.11 for the setup below. Python 3.9 cannot evaluate some of the
type annotations used by the app. SAM2 requires Python 3.10 or newer,
PyTorch 2.5.1 or newer, and torchvision 0.20.1 or newer; see the
[official SAM2 installation instructions](https://github.com/facebookresearch/sam2#installation).

For the **venv alternative** on macOS with Homebrew, install Python and its
matching Tk support if needed (skip this when using Conda):

```bash
brew install python@3.11 python-tk@3.11
```

Open a terminal in your `Image-Segmentation` checkout. For a new checkout:

```bash
git clone https://github.com/nirwan1265/Image-Segmentation.git
cd Image-Segmentation
```

### 2. Create an Environment and Install Dependencies

If you used Conda above, your environment and app packages are already set up;
go to step 3 for SAM2 or install your other backend from the table above.
For the **venv alternative**, run these as separate commands from the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create the environment once. Activate it again in each new terminal before
running the app or installing packages. Using `python -m pip` installs packages
for the same Python interpreter that runs the app.

`requirements.txt` includes the GUI/image-processing stack, PyTorch, training/
analysis helpers and completion encoder packages. Unrelated experimental/
presentation extras have their own opt-in file, `requirements-extras.txt`.
Versions are not fully pinned; this is not a locked environment specification.

Tkinter is supplied by your Python/system installation, not by pip. Check it with:

```bash
python -m tkinter
```

This should open a small test window. On Linux, install the Tk package matching
your Python version if it is missing; running the desktop GUI also requires
a graphical session.

### 3. Install SAM2 Separately

This step is needed for SAM2 mode, not for YOLO or custom-model inference.

**Installing `requirements.txt` does not install the SAM2 implementation.**
A checkpoint such as `SAM_bundle/sam2_bundle.pt` contains model data, not the Python
`sam2` package.

With the same environment still active, install Meta's implementation:

```bash
python -m pip install "git+https://github.com/facebookresearch/sam2.git"
```

On macOS or a CPU-only machine, you can skip the optional CUDA-extension build:

```bash
SAM2_BUILD_CUDA=0 python -m pip install "git+https://github.com/facebookresearch/sam2.git"
```

The CUDA extension supports some post-processing operations; skipping it may
limit those operations. See [SAM2 installation troubleshooting](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md).

If you already maintain a SAM2 source checkout, install that instead:

```bash
python -m pip install -e /absolute/path/to/sam2
```

Keep that source folder when using an editable install. There is no need to
copy SAM2 files into `app/`.

Verify the imports from the Image-Segmentation project root, not from inside
the SAM2 source folder:

```bash
python -c "import sys; print(sys.executable)"
python -c "import numpy, torch; from sam2.build_sam import build_sam2; from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator; print('Imports OK')"
python app/plant_segmenter.py
```

### 4. Load a Model

- **SAM2:** Choose SAM2 mode and use **Load Bundle** with your bundle, or **Load Model** with a checkpoint and its matching configuration. Obtain standard checkpoints from [Meta's checkpoint links](https://github.com/facebookresearch/sam2#download-checkpoints). Large model files may need to be downloaded separately from this repository.
- **Custom Model (no SAM):** Load a model trained with the app's custom segmentation workflow. SAM2 is not required for this mode's inference.
- Choose CPU if no supported accelerator is available. CUDA requires an NVIDIA GPU; MPS is for supported Macs. Availability depends on your hardware and PyTorch installation.

## Starting Again Later

With the recommended Conda setup, open a terminal in the project root:

```bash
conda activate plant-segmenter
python app/plant_segmenter.py
```

You do not need to reinstall the packages every time. To stop using the
environment in that terminal, run `conda deactivate`.

With the venv alternative, from the project root:

```bash
source .venv/bin/activate
python app/plant_segmenter.py
```

For that venv, you can also launch without activating:

```bash
./.venv/bin/python app/plant_segmenter.py
```

## Installation Troubleshooting

### Conda Is Missing or Activation Fails

Install a Conda distribution first; on Windows, use its Conda/Miniforge prompt.
On macOS/Linux, if Conda asks you to initialize your shell, run `conda init zsh`
(or `conda init bash` for Bash), then close and reopen the terminal before
`conda activate plant-segmenter`. Check existing environments with `conda env list`.
If that environment already exists, activate it; do not repeatedly create it.

### Tkinter Is Missing or No Display Is Available

Tk is installed by the supplied `environment.yml`; do not run `pip install tkinter`.
If your manually created Conda environment lacks Tk, create it with `tk` using
the manual instructions above. A remote/headless HPC shell cannot show desktop
windows by itself; use an interactive desktop/OnDemand session or a configured
display. CLI training is separate from launching the GUI.

### No Module Named `sam2` or `numpy`

The package is missing from the Python environment running the app. Activate
the environment and check:

```bash
python -c "import sys; print(sys.executable)"
python -m pip --version
python -m pip show numpy SAM-2
```

Install NumPy with `python -m pip install numpy`; install SAM2 using step 3.
Do not mix packages installed under one interpreter with an app launched
under another. `python` and `python3` can refer to different installations.

### `.venv/bin/activate`: No Such File or Directory

The activation path is relative to your current directory. Check from the
project root:

```bash
pwd
ls -ld .venv
```

If the environment exists there but you are in `app/`, use
`source ../.venv/bin/activate`. If it does not exist, create it using step 2.
Virtual environments are machine-specific and are normally not included in Git.

### TypeError Involving `|` and `NoneType`

Check `python --version`. An annotation such as `np.ndarray | None` needs
Python 3.10 or newer unless annotation evaluation is postponed. Recreate your
environment using Python 3.11 rather than the older Apple Command Line Tools
Python. Upgrading pip does not upgrade Python.

## What The App Does

The GUI combines classic segmentation workflows with trainable modules:

- **Base segmentation (SAM2):** General-purpose mask generation from loaded image(s)
- **Custom Model segmentation:** Use your own trained lightweight model (no SAM needed)
- **Shape Completion:** Predict full leaf masks from partial/occluded observations
- **Batch workflow:** Process folder images, review masks, and export results

## Model Panel

The Model panel lets you choose between three segmentation modes:

- **SAM2:** Load a SAM2 checkpoint/bundle for general-purpose segmentation
- **YOLO:** Download/load an instance-segmentation checkpoint and use its independent inference settings
- **Custom Model:** Load a custom-trained lightweight model that doesn't require SAM

## Mask Editing Tools

The Masks panel toolbar includes editing tools:

- **Delete** - Remove selected masks
- **Clear all** - Remove all masks
- **Combine** - Merge selected masks into one
- **Refine** - Re-segment within mask regions
- **Edit** - Edit mask boundary by dragging control points
- **Duplicate** - Copy selected masks

### Edit Mask Boundary
1. Select a single mask
2. Click **Edit** to open the boundary editor
3. **Drag points** to reshape the mask boundary
4. **Add points**: Ctrl/Cmd+click OR toggle "➕ Add Point" button then click
5. **Delete points**: Shift+click OR toggle "➖ Delete Point" button then click
6. Click **Smooth** to smooth the contour
7. Click **Apply** to save or **Cancel** to discard

## Reviewed Text Labels (PP-OCRv6)

Images with specimen names can now use **Setup > Text labels (optional) >
Image has text labels**. This checkbox is **off by default, per image**.
When it is off, SAM2, YOLO and U-Net segmentation run normally, without
starting OCR or downloading OCR models. Text recognition does not require
segmenting the writing into a leaf/phenotype mask.

### Separate OCR Installation

PaddleOCR runs in an independent CPU subprocess, **not** in the working
SAM2/YOLO Python environment. From the repository root, create this optional
environment once:

```bash
conda env create -f environment-ocr.yml
conda activate plant-segmenter
python app/plant_segmenter.py
```

Keep launching the app from `plant-segmenter`, not `plant-segmenter-ocr`.
The review window looks for the sibling OCR environment's Python
automatically. If Conda environments are stored elsewhere, use **OCR Python >
Browse** and select the executable in that separate environment. For example,
on this Mac it is `/opt/anaconda3/envs/plant-segmenter-ocr/bin/python`.
To find it on another machine:

```bash
conda run -n plant-segmenter-ocr python -c "import sys; print(sys.executable)"
```

In the review window, click **Download OCR models** once and explicitly
approve the download. This prepares the official `PP-OCRv6_medium_det`,
`PP-OCRv6_medium_rec` and `PP-LCNet_x1_0_textline_ori` models under
`~/.cache/plant-segmenter/ocr/paddlex/official_models/`. Then click
**Detect + read text**. Recognition uses cached local models; no image is
uploaded to a recognition service. Missing models produce a setup message
rather than silently downloading during detection. **Cancel OCR** terminates
only the OCR worker and keeps the previous review.

### Review, Then Segment

1. Open an image and enable **Image has text labels**. The text review window opens.
2. Click **Detect + read text**, select each candidate and edit its spelling. Click **Use corrected name** to accept it. No confidence score approves text automatically.
3. Use **Exclude text only** for writing that should not name a segment, or **Ignore false detection** for things that are not writing. **Ignore all remaining unreviewed detections** explicitly dismisses the rest.
4. If a name is split into pieces, select its rows and **Merge selected text pieces**, then correct/accept the merged name. For missed writing, **Draw missed label** lets you draw a box on the main canvas and type the name.
5. Click **Confirm text list**, then **Segment with reviewed labels**. Or use **Reapply nearest names** after correcting existing masks. Unreviewed text blocks this image's Segment action until reviewed or the checkbox is turned off.

Only a nearby, unambiguous, **mutual nearest** text/mask pair receives the
corrected name. Distance is measured between the text box and actual mask
pixels, not just bounding-box centers, and works with writing above, below
or beside a segment. Defaults: maximum gap **10% of the image diagonal**;
ambiguity margin **1.5%**. The review table reports unmatched/ambiguous cases.
Far-away masks, competing labels and ties **keep their normal default names**;
a label is never forced onto the second-nearest mask. Select one text row and
one mask in Regions, then **Confirm selected text / mask pair** to explicitly
resolve a nearby ambiguity. This still respects the distance limit and will
not name a mask that overlaps the writing.

Confirmed name/exclusion boxes remove **text-only mask proposals** when
segmentation finishes (at least 60% of a proposal inside reviewed text boxes).
They do not punch holes in genuine leaf masks or change the source image.
Ignored detections are not excluded. Writing touching/overlapping a leaf,
large inaccurate text boxes, and nested/duplicate SAM proposals still need
mask review. This is conservative post-processing, not a guarantee that a
segmentation backend can never propose writing or background.

### Names, Saving And Limits

- Regions, the selected-mask inspector and measurement cards show confirmed names. Only the matched mask is renamed; unmatched exports retain `<image>_0001`-style names.
- Named masks/crops use a safe label plus original index, such as `A1__0003.mask.png`; the index prevents collisions between duplicate/sanitized labels. Both full-canvas and padded-crop masks are still saved.
- Mask/phenotype CSVs include `segment_label` and `text_label_json`. The latter retains the original OCR reading, corrected text, text polygon, score, matching method/distance, and image/mask hashes. Formula-like CSV text is escaped for spreadsheet safety; JSON preserves the raw corrected label.
- Mask bundles restore names and a matching image's text review. **Save review / Load review** also saves a separate JSON review without requiring masks; loaded reviews must be confirmed again.
- Changing image pixels, cropping or rotating invalidates that image's review. Editing a mask's geometry invalidates its assigned name until names are reapplied. **Clear assigned names** removes names without deleting masks or text boxes.
- Segment folder now supports **reviewing each image before saving**; see the workflow below. It never accepts OCR suggestions unattended. With both text checkboxes off, folder segmentation stays automatic as before.

### Text Review During Segment Folder

1. **Open folder**, choose/load SAM2, Custom/U-Net or YOLO, and enable **Setup > Text labels > Review text during Segment folder**. Starting with **Image has text labels** already checked also enables review for that run.
2. Click **Export > Segment folder** and choose the output root. The run checks saved results first, then segments the next pending image. Its masks appear on the main canvas, and the text review window opens. For a new image without saved suggestions, the independent OCR worker starts automatically using already cached models.
3. Correct each candidate and click **Use corrected name**, or explicitly exclude/ignore it. Draw missed boxes or merge split pieces as usual. No score is accepted automatically, and a failed/empty OCR result does not advance the folder run.
4. Click **Confirm text list**, then **Apply reviewed names** to inspect nearby matches. Resolve ambiguity by selecting one text row and one nearby mask and confirming the pair. Text-only proposals are filtered without cutting genuine leaf masks.
5. Click the pinned **Save reviewed image & next** button. It also applies names if you have not done so yet. Only that approved image is saved: both mask representations, RGBA crops, phenotype CSV, annotated image, names and review provenance. The progress window receives its saved preview, and the next image awaits your review.
6. If an image has no text, or you prefer not to use its OCR suggestions, click **Use default names & next** and confirm. This explicitly saves with default segment names; no text suggestion becomes a name.

**Resume text review** in the progress window brings the pending image back if
you close/hide the reviewer or navigate elsewhere. Saving is rejected if the
canvas has moved to a different image or result. The reviewer supports drawing
on the main canvas; its pinned approval buttons remain accessible while the
review content scrolls. A separate single-image Segment action is blocked
during an active folder run, rather than overwriting its pending masks.

**Stop/resume:** while reviewing or before approval, Stop leaves the current
image pending and preserves previously saved packages. If an approved image
is already being saved, that save finishes. Restart with the same inputs,
model/settings and output root: verified approved results are skipped, without
another OCR review or segmentation. Missing derived CSV/report files are
repaired from verified masks and reviewed names. Compatible older/plain masks
can enter text review without repeating inference. Unsaved pending images may
need inference again on restart. Existing files are kept; new exports use
non-colliding image folders.

Corrected labels appear in each image's CSV and the final combined CSV. Saved
bundles record explicit folder approval and a review/name fingerprint; changed
review metadata requires review again instead of silently reusing a name.
Changing the OCR interpreter/cache does not itself force new segmentation.
This is an interactive desktop workflow, not unattended OCR or headless batch
processing. To revise a completed image's approved labels, load its bundle and
review/re-export it; a normal compatible resume intentionally skips it.

**Handwriting still needs human review.** The earlier 9/12 PP-OCRv6 result
was recognition of manually cropped/rotated labels, not whole-image naming
accuracy. Full-image detection can split a name, miss it, or produce different
readings. For example, the real `A1_D1.png` integration check detected five
pieces for four names, requiring corrections and merging `D` + `1`.
Do not infer reliable specimen identity from a high OCR score.

Implementation, verification and change bookkeeping:
[Reviewed text label workflow](../docs/TEXT_LABEL_WORKFLOW.md).

## Handwriting OCR Pilot (Historical Experiments)

Before automatically naming nearby leaf segments, a **separate recognition-only
test** is available in `experiments/handwriting_ocr.py`. It compares local
Microsoft TrOCR, EasyOCR and (on macOS) Apple Vision on explicitly selected
text crops, with side-by-side HTML review, raw JSON predictions and CSV export.
It does **not** yet locate text throughout an image, match labels to masks,
rename segments or add an OCR button to the app. The separate reviewed app
workflow above now adds those capabilities; this section records the original
recognizer comparisons and how to reproduce them.

The first real test used 12 handwritten specimen IDs from three repository
images, plus a blank-paper control. On the manually cropped/rotated inputs,
TrOCR and EasyOCR each matched **1/12** IDs exactly; Apple Vision matched
**4/12**. Tighter cropping did not make any recognizer sufficiently reliable.
TrOCR also invented text on the blank control. These small, specific tests are
not a general OCR ranking: **automatic naming should not be enabled on these
results**. Neither filenames nor expected labels were passed to the models.

**Newer-model follow-up:** on the exact same crop pixels, **PP-OCRv6 medium
matched 9/12 IDs from the original crops**, versus Apple Vision's 4/12, and
returned no text on the blank-paper control. PP-OCRv5 server reached 6/12
original / 8/12 tighter crops. This is promising for **reviewed suggestions**,
not unattended sample naming: PP-OCRv6 still misread A6, B6 and C6, sometimes
with high scores. The app therefore requires reviewed corrections rather
than automatic acceptance. See the
[modern OCR comparison](../docs/HANDWRITING_OCR_FOLLOWUP.md) for all four newer
models, separate test environments, reproducible commands and limitations.

Keep these experimental dependencies out of the working app environment.
From the project root on macOS/Linux, make an isolated test venv that reuses
the app's existing Torch/Torchvision stack:

```bash
conda activate plant-segmenter
python -m venv --system-site-packages .venv-ocr-test
source .venv-ocr-test/bin/activate
python -m pip install -r requirements-ocr-test.txt
python experiments/handwriting_ocr.py \
  --output ocr_test_results/my-first-test \
  --models trocr easyocr apple --variants raw tight --download-models
```

Omit `apple` on non-macOS systems. The explicit download flag permits initial
model downloads (TrOCR's safetensors checkpoint is about 1.33 GB); images are
processed locally, not uploaded to a recognition service. Later runs can omit
the flag and reuse `~/.cache/plant-segmenter/ocr`. Use a new output directory
for every run. Reports and experiment venvs are ignored in Git. `deactivate`
exits the test venv; no new OCR dependencies need to be installed into `base`
or the permanent app environment.

Open the generated `review.html` to inspect the handwriting next to each raw
prediction. See [the OCR test notes](../docs/HANDWRITING_OCR_TEST.md) for the crop
manifest format, actual results, limitations and test coverage. These pilot
environments are not required for the reviewed PP-OCRv6 app workflow above.

## Training And Shape Workspaces

Use the top workspace tabs to switch between these workflows:

### Model Training

Select **Separate masks per object**, then choose **U-Net** or **YOLO** under
**Train > Model family**. Both reuse the same corrected
mask dataset; neither needs SAM2 for inference after training. Existing U-Net
architectures, foreground-mask training, weights-only resume and `.pth` loading
remain available. Switching the training selector does not unload SAM2 or U-Net.

#### Corrected Masks To YOLO

1. Segment with SAM2 and correct the boundaries using the mask-editing tools.
2. Choose a dataset folder in **Model training**. Select **all intended instances
   of your target class** in an image and click **Add selected masks as target**.
   For example, label every leaf if your class is `leaf`; unlabeled leaves would
   otherwise be taught as background. Use **Mark image as NO target** for genuine
   negative images. Do not save successive incomplete annotation sets of the same image.
3. Refresh and review every saved object/NO-target label in **Dataset & Label
   Review**. Then choose **Train > Model family: YOLO** and enter one phenotype/class name (`leaf`,
   `kernel`, `lesion`, etc.). This version trains **one class per dataset**, with
   each saved mask retained as a separate object. U-Net instead learns their union.
4. Click **Download YOLO11 Nano base**, **Browse** for trusted segmentation `.pt`
   weights, or **Use loaded YOLO weights**. Training never silently downloads a
   missing base checkpoint. Install the optional runtime in your app environment:

   ```bash
   python -m pip install -r requirements-yolo.txt
   ```

5. Set an output parent folder outside the annotation dataset, epochs, image
   size (multiple of 32), batch size, learning rate, device, validation fraction
   and split seed. **Epochs** are passes through the dataset, not U-Net training
   steps. Start with a short smoke run before a longer experiment.
6. Click **Train YOLO**. Logs appear in the training workspace; every run gets a
   new `yolo-seg-*` directory. **Stop YOLO after current epoch** finishes that
   epoch and saves its checkpoint. Closing the app during YOLO training offers
   the same safe-stop behavior; force-killing Python cannot guarantee a final save.
7. In **Evaluate & Use**, click **Load trained YOLO** to load `best.pt` into the independent YOLO
   inference backend, then adjust its confidence/class filters in Setup. Choose
   `last.pt` manually if needed. YOLO does not read U-Net `.pth` weights.

Each run contains `dataset/dataset.yaml`, copied train/validation images and
polygon labels, `dataset/conversion_report.json`, `training/weights/best.pt`,
`training/weights/last.pt`, metrics and `training_summary.json`. Failed runs
record a diagnostic summary when preparation/training raises an error. These
artifacts do not overwrite the original corrected masks or U-Net checkpoints.
The learning-rate field is passed to AdamW (not Ultralytics' LR-overriding Auto
optimizer); training uses one device, `workers=0` and mixed precision disabled
for a conservative cross-platform starting point. YOLO optimizer-state resume
is not exposed yet; using trained weights starts a new fine-tuning run.

**Annotation checks:** masks must be full-image, aligned binary `*_instNN.png`
files next to their matching saved images, using the app's `images/` + `masks/`
dataset layout. Cropped/mismatched/colored/empty masks, duplicate instances and
conflicting annotations are rejected, never silently resized or discarded.
Unlabeled images are skipped, not silently treated as negatives. Explicit
`*_nomask.txt` examples are included only when the negative-image option is on.

YOLO polygon labels cannot exactly represent holes or disconnected pieces of
one object. Default behavior rejects these with a helpful message. The explicit
**Allow polygon approximation** option fills holes and connects fragments with
zero-width bridges, keeping one label per instance. Review the per-instance
topology and polygon-mask IoU in the conversion report; source binary masks
stay untouched. Thin/degenerate polygons are rejected even with approximation.

Validation requires at least **two distinct positive source-image groups**.
New captures record the source image in `manifest.json`, which is preserved
across app sessions. Captures from the same source stay together; exact image
duplicates with identical labels are deduplicated and conflicting label sets
are rejected. Legacy datasets without source metadata use image-pixel hashes.
This does **not** automatically identify different photos/crops of the same
plant: for scientific evaluation, group those by plant/experiment yourself
(the manifest's `source_image` can hold a shared group ID) and keep a separate
untouched test set. The split seed makes the same dataset split repeatable,
not the entire hardware-dependent optimization perfectly reproducible.

For headless/HPC training, use the same backend (no GUI window opens):

```bash
python app/yolo_trainer.py \
  --images /path/to/annotations/images --masks /path/to/annotations/masks \
  --weights /path/to/yolo11n-seg.pt --class-name leaf \
  --run-dir /path/to/new-run --epochs 50 --size 640 --batch 2 \
  --lr 0.001 --device auto --val-fraction 0.2 --seed 0
```

Add `--exclude-negatives` or `--allow-approximation` only when intended.
Creating `new-run/stop.requested` requests a checkpoint-saving stop at the end
of the active epoch. The YOLO training CLI does not import Tkinter or need a
display. Review the Ultralytics licensing note above before distribution.

#### Compute Device Dropdowns

SAM2 loading, custom U-Net loading/training, YOLO inference and YOLO training
now use readonly, human-readable device dropdowns instead of free-text fields:

| Selection | Behavior |
| --- | --- |
| Auto | First visible NVIDIA CUDA GPU (`cuda:0`), else available Apple MPS, else CPU. |
| CPU | Always uses the CPU. |
| NVIDIA GPU N | Uses that specific visible CUDA GPU; each detected card has its own entry/name. |
| Apple GPU (MPS) | Uses supported Apple GPU acceleration through PyTorch MPS. |

Unavailable hardware is labeled and an explicit unavailable selection reports
an error rather than silently switching to CPU. Auto checks availability, not
free memory; reduce batch/image size for out-of-memory errors. GPU acceleration
requires a compatible PyTorch installation and is not guaranteed to be faster
for every small workload. Auto selects **one** GPU, not multi-GPU training.
On HPC, GPU numbers are logical devices after `CUDA_VISIBLE_DEVICES` filtering;
request a GPU through the scheduler first. Reload SAM2/custom checkpoints after
changing their device; the training and inference choices are independent.

Implementation stages, verification and known limits are recorded in
[the YOLO training log](../docs/YOLO_TRAINING.md).

### Leaf Completion

Complete partial/occluded leaf masks using interactive shape templates. The
fitter now searches position, rotation, width and length rather than simply
placing a shape at the mask centroid. Its score balances uncovered visible
tissue, added area and boundary agreement, with a hard automatic-growth cap.

1. Select a mask from the mask list
2. Pick a template from the Geometric or Crop Species gallery, set the fitting controls below, and click "Preview"
3. Adjust the shape using:
   - **Size**: `+`/`−` buttons to grow/shrink by 5%
   - **Position**: Drag on the preview to reposition
   - **Rotation**: `↶`/`↷` buttons to rotate by 5°
   - **Zoom**: `+`/`−` buttons or mousewheel to zoom preview
4. Click "✏ Edit Shape" to fine-tune the boundary by dragging control points
5. Click "Update" to apply the completed shape to the mask
6. Or click "Cancel" to discard changes

**Fitting controls:**

- **Added-area cost** defaults to **0.6**. Increase it for a more conservative fit; decrease it to tolerate more inferred area. This is a geometric penalty, not a model confidence threshold.
- **Max auto-added %** defaults to **50% of the current mask's area**. For example, a 1,000-pixel mask may automatically gain at most 500 pixels. Set 0 for no automatic addition. The cap is checked again at original image resolution; surplus additions are trimmed by distance from observed tissue if needed.
- **Fit-support coverage** describes template overlap before the original mask is merged back in. The search is deterministic and bounded; it reports the best fit it found, not a guaranteed global optimum or biological confidence.
- Dragging, rotating, resizing or editing is an explicit manual override of the automatic growth bound. Every original foreground pixel is still retained, including stalks and disconnected observed pieces. Manual editing can remove proposed additions, but cannot erase observed foreground through this completion tool.

Every gallery thumbnail now comes from the **same canonical silhouette used
for fitting**. All 18 Crop Species choices have actual species-inspired
templates, not an ellipse fallback. These are **stylized, adjustable priors**,
not traced specimens, learned species models or validated anatomy. Arabidopsis
is one rounded blade plus petiole (not a whole rosette); barley is one blade
(not a tiller cluster). Tomato/Potato use compound-leaf silhouettes and Soybean
uses a trifoliate silhouette; for one isolated leaflet, choose a geometric
Ovate/Elliptical form instead. Choose the unit you actually segmented.

Registration results are cached, so manual movement reuses the fitted
geometry rather than running optimization on every drag. Tiny stray observed
components may be excluded from fitting support when one component holds at
least 90% of foreground, but **none of their original pixels are removed**.
New disconnected template islands are not added. The fitting options are in a
scrollable sidebar, with Preview/Update/Cancel pinned below it, to keep the
main actions accessible.

Applying a completion recomputes area/bounds and marks newly added pixels as
**estimated**, including their predicted-pixel export mask. Observed-color
measurements exclude these inferred pixels; geometric measurements include
them with estimated-geometry provenance. Undo restores the previous mask. A
preview cannot overwrite a mask that changed since it was created.

This workflow fits a chosen shape and allows manual boundary refinement. It
is distinct from the learned mask-to-mask completion CLI described below;
a fitted template is not evidence that a hidden biological boundary has been recovered.
Implementation and validation bookkeeping: [bounded leaf fitting](../docs/LEAF_SHAPE_FITTING.md).

### Leaf Unfolding

Approximate a flat folded flap by reflecting it across an estimated crease:

1. Segment/select the main leaf and its flap as **2+ masks belonging to the same leaf**. This tool does not automatically identify/split folded tissue from RGB.
2. Open **Leaf unfolding > Preview Unfolding**. The app proposes the flap and crease from shared outlines, draws the crease in the Original view, and previews the reflection. The role suggestion includes a smaller-flap preference; it is not a learned fold classifier.
3. Inspect the selected flap radio button and crease. A whole visible-leaf mask plus a flap subset often gives useful outer-edge evidence. For separate disjoint parts, the visible junction can be an occlusion edge rather than the true crease; the tool flags that instead of silently using the flap's main axis.
4. If needed, choose the correct flap or click **Draw crease (2 points)** and click along the real crease in the Original view. **Auto crease again** restores automatic estimation. Angle controls tweak the crease, not rotate the flap rigidly. Drag adjusts the reflected part's position; Zoom/Fit affect only display.
5. **Apply** creates a new estimated unfolded mask. Uncertain geometry, excessive reflected overlap or out-of-frame tissue disables Apply until you correct it or explicitly check **Allow warned approximation**. If no crease can be estimated, drawing one is required; the checkbox does not invent a crease.
6. Choose whether to remove the original parts. **No** keeps them for comparison; Undo restores the previous mask list either way. Preview/Apply/Cancel stay pinned while options scroll.

The reflection uses inverse image/mask mapping and normalized masked color
interpolation, not rounded forward-pixel splatting followed by gap filling.
Stationary mask pixels and their colors are preserved; reflected pixels are
not clamped into stripes at image borders. The source canvas size stays fixed,
so out-of-frame tissue is dropped and explicitly reported, not silently
recovered. Oblique pixel-grid resampling is still approximate.

The moved flap is not automatically duplicated at its old position. If the
main mask does not cover that footprint, tissue hidden underneath remains
unknown; a warning makes this explicit rather than inventing it. This is not
3D flattening, curl correction or completion of a leaf hidden by another leaf.
Even a clear geometric proposal is **not biological confidence**.

Saved RGBA crops now use the unfolded texture shown in the preview, not RGB
from the old pixel positions. Bundles/manifests include the transformed patch,
its original-canvas bbox and reflection provenance, allowing correct reload.
Masks retain original-canvas dimensions. Transformed geometry is marked
estimated and separated from observed-color measurements. Stale previews
cannot overwrite changed images/masks. SAM2, YOLO, U-Net and OCR remain separate.
Implementation and validation: [automatic leaf unfolding](../docs/LEAF_UNFOLDING.md).

## Training Scripts

The modular app's supporting files live in `app/`:

- `app/gui_app.py` - Main GUI and event handlers
- `app/sam2_utils.py` - SAM2 loading, bundles, and configuration helpers
- `app/tip_segmenter_trainer.py` + `app/tip_segmenter_model.py` - Custom segmentation training and inference
- `app/mask_completion.py` - Mask-only U-Net training, testing, and inference
- `app/leaf_shape_fitting.py` - Shared silhouettes, bounded geometric registration and pixel-preserving completion
- `app/leaf_unfolding.py` - Conservative crease/flap proposals and inverse-mapped 2D reflection
- `app/tab_train.py`, `app/tab_leaf_completion.py`, `app/tab_leaf_unfolding.py` - Workflow panels
- `app/image_processing.py`, `app/mask_utils.py`, `app/phenotyping.py` - Image processing, mask operations, and phenotype export
- `app/color_filter.py` + `app/app_visuals.py` - Color filtering and GUI styling

---

## Mask Completion (CLI - Amodal Leaf Segmentation)

**Goal:** Predict the full leaf shape from a partial/occluded leaf mask using ML.

**Script:** `app/mask_completion.py`

> **Note:** The Leaf Completion gallery uses bounded geometric template fitting (geometric and species-inspired silhouettes), not a trained model. The separate learned mask-to-mask completion workflow below remains available; neither method guarantees the true hidden outline.

### How It Works

```
Complete leaf mask → Synthetic occlusion → Partial mask
                                    ↓
                            U-Net learns to predict
                                    ↓
                        Partial mask → Full mask
```

The model is a simple U-Net that takes a binary mask as input and outputs the completed binary mask. No RGB needed - just mask to mask.

By default, augmentation overlays other leaf masks to remove part of the input;
the target remains the complete mask. Use `--occlusion-min`,
`--occlusion-max`, and `--num-overlays` to configure it. The
`--no-leaf-occlusion` flag switches to the older edge/rectangle/ellipse approach.
Use at least two complete masks for leaf-on-leaf augmentation.

### Data Setup

```
leaf_completion/
├── complete/           # Complete leaf RGB images (optional, for reference)
├── complete_mask/      # Complete leaf binary masks (white leaf on black)
└── incomplete/         # Real incomplete leaves for testing (optional)
```

Mask naming: `ara2012_plant001_mask_crop_2.png`

### Training

```bash
python app/mask_completion.py train \
    --masks /path/to/complete_mask \
    --output mask_completion.pth \
    --device cpu \
    --occlusion-min 0.15 \
    --occlusion-max 0.30 \
    --num-overlays 1 \
    --steps 2000
```

### Testing (with synthetic occlusion)

```bash
python app/mask_completion.py test \
    --model mask_completion.pth \
    --masks /path/to/held_out_complete_masks \
    --output ./test_results \
    --num 6 \
    --device cpu
```

The test command writes a visual comparison and reports overlap scores on
synthetically occluded masks. Use held-out leaves, preferably from plants
not used for training, rather than testing on the training folder.

### Inference (on real incomplete masks)

```bash
python app/mask_completion.py infer \
    --model mask_completion.pth \
    --mask /path/to/partial_mask.png \
    --output completed.png \
    --device cpu
```

### Extract Boundary

After getting the completed mask, extract the leaf boundary:

```python
import cv2
mask = cv2.imread('completed.png', cv2.IMREAD_GRAYSCALE)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boundary = contours[0]  # Leaf outline points
```

Use `--device mps` or `--device cuda` instead when supported. Run
`python app/mask_completion.py train --help` for all training options.

Predicted hidden regions are estimates, not observed tissue. Validate on
held-out data and realistic occlusions before using completed shapes for
biological measurements. Synthetic preview scores alone do not establish
real-world accuracy.

---

## Notes

- Legacy GUI variants were moved to `old_files/old_models/`.
- Main development target is `app/plant_segmenter.py` and its supporting modules.
- Root-level scripts include older implementations and experiments; do not assume they behave identically to the modular app.
- Images and binary masks used together must share the same pixel coordinates and dimensions. Crop both using the same bounding box; do not resize a full-image mask onto an unrelated cropped image.
- Installation commands and dependency versions should be checked for your operating system; a clean-install compatibility matrix is not yet provided.
