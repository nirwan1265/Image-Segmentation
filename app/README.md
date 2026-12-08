# app/  —  Plant Segmenter (modular package)

This folder is the current, final version of the plant/leaf segmentation GUI.
It is a refactor of the original single-file `plant_segmenter.py` in the
project root, which is kept untouched for reference.

## Workspace Layout

Training modules: `training_workflow.py` builds the three steps;
`target_review_panel.py` and `target_label_review.py` review saved objects and
negatives; `root_training_panel.py` retains the compatible binary-mask/native
training adapter. Existing model/trainer filenames remain valid.

Native tiled-U-Net **Train** also includes `augmentation_panel.py` controls for
paired flips, quarter-turns, zoom and experimental local thickness, plus
image-only brightness/contrast. `training_augmentation.py` implements validated,
deterministic operations without GUI dependencies. **Preview training
variations** uses the selected dataset image and no model. Options are shared
by local/HPC configs and locked during resume; old default behavior remains
compatible. Original files, validation/test data and other model families are
unchanged. See [the augmentation guide](../docs/TRAINING_WORKFLOW.md#training-augmentation).
For server commands with every type enabled, see the [all-augmentation HPC pilot](../docs/HPC_ALL_AUGMENTATIONS.md).

### Dataset Review, Train, Evaluate & Use

The **Model training** workspace has three steps: **Dataset & Label Review**,
**Train**, and **Evaluate & Use**, for any foreground shape. Select **One
foreground mask per image** for native tiled-U-Net/HPC, or **Separate masks
per object** for classic U-Net or YOLO. These are dataset formats, not biological
categories. State is preserved when switching; data and checkpoints are never
silently converted. See [the training workflow guide](../docs/TRAINING_WORKFLOW.md).

Both formats have native mask review, rectangle erasing, round/square brushes,
size-filter previews and explicit approval. Object masks remain separate;
classic U-Net combines them only during training, while YOLO keeps instances.
Explicit NO-target images are reviewed too. Changed image/mask hashes require
reapproval. The native workflow retains group-aware splits, fixed validation
previews, optimizer resume and Slurm export. Export is file generation, not
remote submission. The previous `root_*` files/formats remain compatible.

See [the full root/HPC guide](../docs/ROOT_TRAINING_HPC.md) for the independent
server Conda environment and `/share/maize/ntanduk/plantsegmenter` layout.
Returned root checkpoints can predict the current Segmentation image through
overlapping tiles. They segment visible roots; root tracing/branch identity
and biological measurement validation are not implemented by this feature.

Root label review includes **Erase rectangle**, **Round/Square** brushes with
source-pixel radius and footprint cursor, optional preview/apply connected-region
area filtering, and bounded **Undo edit** history. Amber means proposed removal;
it does not change labels until Apply. No largest-component rule is applied.
Edits stay in memory until explicit approval, and every edit clears the review
acknowledgment. Original images are never modified by these cleanup tools.

The current UI has four top-level workspaces: **Segmentation**, **Model
training**, **Leaf completion**, and **Leaf unfolding**. Training and shape
tools no longer occupy a permanent panel below the image.

Segmentation uses an image-editor layout:

- **Left dock:** Setup (model/input/backend-specific settings), Adjust (enhancements), Export (measurements, saving, and batch tools).
- **Center:** image document, crop/pick/zoom tools, original/overlay views, dimensions, and zoom readout.
- **Right dock:** Regions (editing and selection statistics), Color filter, or Traits (measured phenotypes).
- **Header:** persistent open, segment, and export actions.
- **Footer:** status, file/model information, undo count, and Quick guide.

### Contrast (No Trained Model)

**Setup > Contrast** adds grayscale threshold segmentation alongside SAM2,
YOLO and Custom. Pick dark objects on a light background (default <205), or
light objects on a dark background (preset >50), adjust the cutoff, and click
**Segment**. Native-resolution processing uses no weights or GPU and bypasses
the image-adjustment and leaf-color pipelines. Area cleanup is off at the
default 0; connected-region splitting is optional and no largest-only filter
is used. The first returned mask is a real selectable foreground mask.

Single images and Segment folder use the same `contrast_segmentation.py`
function. `contrast_panel.py` owns independent controls and queued CPU work;
`batch_inference.py` snapshots its options for folder runs. Backend metadata,
settings (`contrast_segmentation`, distinct from the old brightness/contrast
knob), resume fingerprints and normal exports are preserved. Thresholding can
include shadows/debris/text and is not root-specific recognition. Changes are
saved locally; no commit/push is made for this addition yet.

Use **Focus canvas** to temporarily hide the docks. Advanced adjustment and
inference sections expand on demand; hiding them does not disable their
values. Mask selections persist when switching to completion/unfolding.

### Bounded Leaf Shape Fitting

Leaf Completion now searches translation, rotation and independent width/
length scales for the chosen template. **Added-area cost** (default 0.6)
penalizes excess growth; **Max auto-added %** (default 50%) limits automatic
additions relative to the current mask area, including a native-resolution
check. Increase the cost/lower the cap for more conservative fits. The search
is bounded/deterministic, not a guarantee of a global optimum or true anatomy.

All Crop Species have actual stylized templates, and gallery icons use the
same raster definitions as the fitter. Arabidopsis means a single blade plus
petiole; Barley means one blade. Tomato/Potato/Soybean are compound-leaf
priors; choose an Ovate/Elliptical geometric form for an isolated leaflet.
These priors are neither traced specimens nor learned species recognition.

Original foreground is preserved in preview, manual contour editing and
application. Explicit manual resizing/moving/rotation/editing can exceed the
automatic growth cap, but cannot erase original pixels. Fitted geometry is
cached for interactive adjustments; new disconnected template islands are
discarded. Controls scroll in the options sidebar while Preview/Update/Cancel
stay pinned below it. Apply recomputes area and
bounds, records inferred pixels as estimated, supports Undo, and rejects stale
previews. Predicted-pixel mask export keeps observed color measurements
separate from inferred geometry. No model/dependency/environment changes.

Implementation and verification: [leaf shape fitting log](../docs/LEAF_SHAPE_FITTING.md).

### Automatic Leaf Unfolding

Select the main leaf and folded flap masks (same leaf), then use **Leaf
unfolding > Preview Unfolding**. The app proposes the flap/crease from shared
outlines and shows the crease on the Original image. A whole visible leaf
mask with a flap subset often provides better evidence than disjoint parts.
It does not automatically segment folds from RGB. Crease geometry scores are
heuristics, not biological confidence.

Use the flap radio buttons or **Draw crease (2 points)** when needed. Angle
controls tweak the crease; dragging shifts the reflection. Bad/ambiguous
geometry, overlap and clipping require correction or explicit **Allow warned
approximation** acknowledgment before Apply. A missing crease must be drawn.
Preview/Apply/Cancel are pinned; options scroll.

Reflection uses inverse raster mapping with normalized masked RGB, preserving
stationary pixels/colors and avoiding clamped border stripes or uncolored gap
fills. The canvas is unchanged; out-of-frame loss is reported. No hidden base
tissue is invented where the old flap was, and the operation is not 3D/curl
reconstruction. Apply is stale-preview guarded and undoable; originals can be
kept. Inferred geometry is flagged estimated. RGBA exports, annotated reports
and bundle/CSV reload use stored transformed texture, with crease/matrix and
patch-bbox provenance. Details: [unfolding log](../docs/LEAF_UNFOLDING.md).

### Optional Reviewed Text Names

Setup now includes **Text labels (optional)**, off by default per image. With
**Image has text labels** checked, review PP-OCRv6 suggestions first, correct
each name (or explicitly exclude/ignore it), confirm the list, then Segment.
Only an unambiguous nearby mask gets that name; all others keep default
names. Writing itself does not need to be segmented. Text-only proposals are
removed after segmentation, without cutting pixels out of real leaf masks.

The reviewer supports editable crop previews, drawing missed labels, merging
split OCR pieces, saved review JSON, distance/ambiguity controls, and explicit
confirmation of a selected nearby text/mask pair. Labels appear in Regions,
the inspector, measurement cards, mask/crop filenames and phenotype CSVs.
Names and review provenance round-trip through mask bundles. Changes to mask
geometry invalidate names until reapplied; changing image pixels requires a
matching review.

**Folder review:** enable **Review text during Segment folder** in Setup (or
start with **Image has text labels** checked), then use **Export > Segment
folder**. Each pending image is segmented and displayed, OCR suggests labels,
and the run waits for your review before naming/saving it. Correct/confirm the
text, apply nearby names or explicitly pair an ambiguous nearby mask, then use
the pinned **Save reviewed image & next** button. **Use default names & next**
requires confirmation and accepts no OCR names. Unmatched masks stay default.
The progress window's **Resume text review** restores the pending image.

Stop during review leaves that unapproved image pending; all earlier saved
images remain intact. An approved save already underway finishes. Resume into
the same output skips verified approved images without OCR or inference;
damaged derived reports are repaired with their reviewed names. Compatible
plain/older masks can be reviewed without new segmentation. Unapproved pending
images may need inference again. Per-image/combined CSVs, bundles and annotated
images carry confirmed names. Both text checkboxes off preserves the normal
automatic folder workflow. No unattended OCR acceptance is added.

Create the independent optional runtime once from the project root:

```bash
conda env create -f environment-ocr.yml
conda activate plant-segmenter
python app/plant_segmenter.py
```

In the review window, **Download OCR models**, then **Detect + read text**.
Paddle runs only in that separate CPU subprocess; no Paddle dependency was
added to the SAM2/YOLO environment. If necessary, browse to the independent
environment's Python. Recognition is local and never approves a reading just
because its confidence is high. Details and limitations:
[root guide](../docs/DETAILED_GUIDE.md#reviewed-text-labels-pp-ocrv6) and
[implementation/testing log](../docs/TEXT_LABEL_WORKFLOW.md).

New modules: `text_labels.py` (native review/controller),
`text_label_geometry.py` (conservative matching and exclusion), and
`text_ocr_worker.py` (isolated PaddleOCR worker). Export naming/measurement
helpers propagate labels without modifying SAM2 or YOLO model internals.

The redesign uses Tkinter/ttk and the existing callbacks, not an embedded
browser. See [the root README](../docs/DETAILED_GUIDE.md#phenotyping-workspace) for setup,
the dated change log, and checks; see [the handoff log](../docs/UI_REDESIGN.md)
for saved checkpoints and test limitations. No commits were made for this
redesign.

## How to run

For a complete new installation on macOS / CPU-only Linux, run from the project root:

```bash
SAM2_BUILD_CUDA=0 conda env create -f environment-full.yml
conda activate plant-segmenter
python -m pip check
python app/plant_segmenter.py
```

Create it once, activate it again in each new terminal. The full environment
includes Python 3.11, Tk, core app packages, SAM2 and YOLO; do not recreate it
each time or install these into `base`. The smaller `environment.yml` remains
an alternative without the two backends. Do not create both with the same name.
See the root [complete Conda setup](../docs/DETAILED_GUIDE.md#complete-conda-setup-sam2-and-yolo)
for daily use, verification and platform limitations, or the
[basic quick start](../docs/DETAILED_GUIDE.md#conda-quick-start-recommended) for optional-backend
installation. Unrelated experimental helpers
are in `requirements-extras.txt`, not the app's default install.

Once your environment/backend is set up:

```bash
# from the project root
python app/plant_segmenter.py

# or from inside app/
cd app
python plant_segmenter.py
```

For SAM2, choose **SAM2** and click **Load bundle**, then pick your
`SAM_bundle/sam2_bundle.pt`. Alternatively choose **YOLO** or **Custom model**; neither
requires SAM2 for inference.

Dependencies are listed in `../requirements.txt`. SAM2 itself must be
importable (`sam2.build_sam`, `sam2.automatic_mask_generator`); set
`SAM2_CONFIG_DIR` if its configs aren't next to the checkpoint.
Installing `requirements.txt` alone does not install SAM2; `environment-full.yml`
does include it. Follow the
[installation guide](../docs/DETAILED_GUIDE.md#installation), including the separate SAM2
step, using the same Python environment that launches this app.

The package can also be imported from the project root (`import app`,
`import app.gui_app`) — `__init__.py` puts this folder on `sys.path` so the
modules' plain-name imports resolve either way.

## Optional YOLO Backend

Install `../requirements-yolo.txt` in the environment launching the app.
Choose **YOLO** under Setup, select a YOLO11 segmentation preset/download
folder, click **Download**, then **Load model**. You can also browse directly
for trusted custom segmentation `.pt` weights. Downloads are explicit, local
loading does not fetch missing models, and the runtime is imported lazily.

YOLO has separate confidence, NMS IoU, input size, max objects, minimum mask
area, device, class filter, full-resolution mask, and enhancement controls.
SAM2 parameter widgets are hidden while YOLO is selected; switching does not
replace the other model or its settings. Settings files store options/paths,
not checkpoint contents, and loading settings never loads weights.

Single-image and folder inference produce the same full-image-coordinate
mask records used by the inspector and exports. Every YOLO instance,
including index zero, remains selectable. Class/score/model provenance is
stored in portable JSON and mask-manifest CSV files and survives reload.
The original scores are not accuracy estimates for edited/completed masks.

Use the left dock **Export** tab's **Segment folder** button for folder
inference. Choose an output root; each successful image is saved automatically
in its own named folder. **Export > Batch results** re-exports valid cached
results. Both full and padded cropped binary masks are always included.
Refine remains explicitly SAM2-specific; the other mask editing tools are shared.

Stock COCO models are not trained for individual leaves/kernels/lesions.
YOLO training from corrected masks is now available in **Model training**;
normal YOLO segmentation does not perform hidden-shape completion.
See [setup, limitations, licensing, and troubleshooting](../docs/DETAILED_GUIDE.md#yolo-segmentation)
and [the staged integration log](../docs/YOLO_INTEGRATION.md).

### Train U-Net Or YOLO

Select **Separate masks per object**, then **Train > Model family** to switch
between the existing classic U-Net trainer and independent YOLO trainer. Choose the shared
annotation dataset, correct your SAM2 masks and save **all** intended target
instances for each image. U-Net learns their union; YOLO preserves each as an
object, with one user-named class per dataset in this version.

YOLO has its own base `.pt` selection/download, output parent, epochs, size,
batch, learning rate, device and validation split controls. Each run produces
a checked YOLO dataset, conversion report, metrics and best/last checkpoints.
Stop finishes the active epoch; **Load trained YOLO** routes its best checkpoint
to YOLO inference without unloading SAM2/custom models. U-Net `.pth` training
and checkpoint formats remain compatible. Classic U-Net now has an explicit
starting-weights path with strict architecture checks and a fresh optimizer.
Missing/cropped masks and unsupported
polygon topology are not silently "fixed"; holes/fragments require explicitly
opting into approximation. Keep independent source plants for validation.

All active SAM2/custom/YOLO device fields are readonly dropdowns: **Auto**, CPU,
individual visible NVIDIA GPUs, and Apple MPS. Auto chooses CUDA GPU 0, then
MPS, then CPU. Explicit unavailable choices error; multi-GPU training is not
automatic. Reload SAM2/custom weights when changing their inference device.

See the [complete corrected-mask workflow and CLI](../docs/DETAILED_GUIDE.md#corrected-masks-to-yolo)
and [training implementation/testing log](../docs/YOLO_TRAINING.md).

## Phenotyping

`phenotype_measurements.py` is the canonical, pure 2D measurement engine.
`phenotype_panel.py` provides automatic background calculation after new
results/edits, the Traits inspector, all-region table, calibration controls,
and image/folder CSV export. `phenotyping.py` retains compatibility helpers
and delegates its public measurement entry point to the same engine.

Select a mask and open **Traits**, or use the left **Export > Open phenotype
table** button. Physical mm/mm^2 fields require an applied positive **Scale
(px/mm)**. Calibration is per image/session unless a common folder scale is
explicitly confirmed. Errors are visible, not silently resized or dropped.

**Ruler calibration:** click **Scale** above the image (or **Export >
Measurements > Draw ruler line**), then drag or click two endpoints on a
ruler. Enter the real length in mm and choose **Apply calibration**. The
dialog shows the pixel distance and live px/mm calculation. Works before
masks exist, and recalculates existing physical traits. **Esc**, Cancel, or
Redraw never overwrites an applied scale. Zoom, pan, Fit, and canvas resizing
do not change source-pixel measurements. Use a same-plane reference, not a
screen ruler. Image/view changes cancel an unfinished line. `scale_tool.py`
owns the interaction and image-to-canvas transform; calibration still uses
`phenotype_panel.py`'s per-image/folder safeguards. No new dependencies.

**Measurement overlays:** enable **Export > Measurements > Measurement
overlays > Show measurement overlays**, or **Measurements** in the Traits
tab. Green = straight PCA length, blue = PCA width, gold = mask outline.
Labels show area and orientation too; **Labels / Show labels** hides text
without removing axes. Choose **All regions / Selected regions**. Calibration
updates units automatically (otherwise px/px^2). Orientation is clockwise
from image-right, undirected; near-round masks are flagged ambiguous.
Completed shapes are explicitly ESTIMATED. Selecting regions keeps the full
image visible while overlays are enabled; crop/unknown views suppress them.

**Export annotated image...** saves PNG/JPEG from original RGB and masks,
independently of canvas zoom or enhancement. It respects scope and Labels
even with canvas overlays off. Labelled reports add a right-hand legend and
trait rail; the original image stays native-resolution at top left. Hiding
labels produces a source-sized outline/axis image. Source RGB, masks and CSV
definitions remain unchanged, and source-file overwrite is blocked. These
presentation images must not be reused as binary analysis masks.

**Native manual tools:** toolbar **Curved ruler / Angle / Named ROIs**, or
**Export > Measurements > Manual tools / Named ROIs**. The right-hand **ROIs**
tab provides Curve, Angle, Polygon, and From masks. Curves support clicks or
freehand dragging; Finish/Enter stores a polyline. Undo point removes one
vertex; Esc/Cancel drops a draft. Angles use endpoint, **vertex**, endpoint
and save after three points (minor angle, 0-180 degrees). Polygon Finish
closes a non-self-crossing border; area counts rasterized foreground pixels.
From masks copies selected region masks exactly, including holes/fragments
and estimated-geometry flags, without coupling them to future mask edits.

Name/rename ROIs, highlight selected rows, hide outlines/labels, Delete, or
Undo ROI edit. Manual-ROI history is separate from mask Undo. Applied scale
updates curve lengths and areas; no scale means px/px^2, never assumed mm.
Source-pixel geometry is invariant to zoom/pan/Fit/resize. A fingerprint and
dimensions separate image/crop/rotation frames to prevent misplaced ROIs.

Use **Save JSON** to persist ROIs (no autosave) and **Load JSON** to restore
only matching decoded-RGB images/frames. Replacement is confirmed and
undoable; saved calibration is informational, never applied automatically.
**Export ROI CSV** writes all manual ROI measurements with IDs, names, units,
frame fingerprint and estimated flags. Native JSON is not ImageJ ROI format.
Manual ROIs are not included in the existing segmentation-only annotated
PNG/JPEG report or mask phenotype CSV; their own JSON/CSV keep them separate.
No new dependencies, ImageJ, Java, or model installation. Details:
[native-tool checkpoints and formats](../docs/NATIVE_ROI_TOOLS.md).

Binary masks remain pixel-exact; RGBA edge cleanup is visual only. Estimated
geometry retains provenance and optional predicted-pixel PNG sidecars through
portable exports. Never measure inferred fill colors as observed tissue.
Keep sidecars with their JSON/CSV manifests when moving results.

Generic size/shape/RGB/HSV/Lab/greenness descriptors are supported, not true
3D height/volume/mass/pigment concentration. Anatomical auricle tip/chord
traits require a dedicated validated profile. See the [phenotyping guide](../docs/PHENOTYPING.md)
for version 2.0 formulas, units, QA, intentional changes from older CSV files,
and the staged work log. No new runtime package is required for this feature.

## Segment on Hazel, view on your laptop

1. In an interactive desktop session: **Open folder**, select/load a model, then **Export > Segment folder**. Choose an output root and confirm. Results save automatically, one folder per image.
   The progress window shows completed/reused/repaired/failed counts. **Stop after current image** saves the active image before stopping in normal mode. With optional text review enabled, an unapproved image stays pending; an approved save finishes. Restart using the original input folder, the same loaded model/settings, and the **same output root** to skip verified completed images. SAM2, Custom, and YOLO folder inference all run off the Tk thread.
   A live preview displays every completed image's saved annotated report:
   gold mask outlines, green/blue length/width axes, and length/width/area/
   orientation labels when Labels was enabled at run start. It includes reused
   and repaired results, with **+ / -**, scrollbars, and **Fit** for inspection.
   **Previous / Next** reviews saved results while segmentation continues.
   **Completed images** jumps directly to any result. Numbered entries show
   filename, saved/reused/repaired/failed status, and region count; duplicates
   remain distinct. The dropdown is disabled until a result is available and
   grows as more finish. Direct jumps pin review just like Previous/Next, even
   when selecting the latest entry. Live / Latest re-enables automatic updates;
   all navigation controls stay synchronized.
   **Search** filters dropdown filenames by case-insensitive substring; **Clear**
   restores all choices. Matching new completions appear automatically. Search
   alone does not move the preview or change Live/Reviewing; Previous/Next/Live
   still use all history. No matches and a selected image outside the filter
   are labeled explicitly. Filtered jumps still open the correct original entry.
   Manual navigation pins the selected result; incoming completions do not
   replace it. **Live / Latest** jumps to the newest result and resumes automatic
   updates; Next alone does not re-enable Live. Position/mode show your place in
   this run's history, including reused/repaired results and error cards. Report
   thumbnails reload off the Tk/inference threads, with metadata-only history.
   Review stays available after stopping/finishing; a new run resets history.
   Previews do not
   change the editing canvas, source images, saved masks, or report resolution.
2. Both full-image and padded cropped masks are mandatory. **Padding (px)** defaults to 8; set 0 for a tight crop. RGBA segments have the same dimensions as their cropped masks. Full masks align to the saved RGB analysis canvas (rotated if rotation was enabled).
3. Copy the whole results root to your laptop (Globus, OnDemand download, or `rsync`).
4. Choose **Load batch results** and select that root. Step through images with Prev/Next. **Batch results** is only needed to re-export cached results.

```text
seg_results/
  batch_results.json
  phenotypes_combined.csv
  plant_1/
    plant_1.mask_bundle.json
    plant_1.image.png
    plant_1.segmented.png
    plant_1_annotated.png
    plant_1_0001.mask.png
    plant_1_0001.mask.crop.png
    plant_1_0001.crop.png
    mask_manifest.csv
    plant_1_phenotypes.csv
  plant_2/
    ...
```

Selected and single-image saves use the same per-image folders and filenames.
**Segment folder** and cached **Batch results** also save an automatic
`<image>_phenotypes.csv` per image plus `phenotypes_combined.csv` at the run
root. There is one row per segmentation region; no extra export action is
needed. Measurements use the existing engine, groups selected at run start,
and the applied per-image/folder scales captured at that time. Missing scale
means pixel-only values; unavailable mm fields stay blank in mixed batches.

Rows retain source names/paths, model/QC/provenance, scale and method version.
`Segment` matches `segment_id`; combine `image_folder` + `segment_id` to
identify a region uniquely within the run. Mask/crop filenames are local to
`image_folder`, so combined-table links resolve from the batch output root.
Empty detections write header-only image CSVs, not fabricated zero-trait rows.
Per-region measurement errors remain flagged rows with unavailable traits
blank. Failed image packages are excluded; combined-write errors leave valid
per-image tables intact and are recorded in the batch index/dialog. Native
manual ROI measurements remain a separate ROI CSV export.

Folder runs and cached Batch results also save `<image>_annotated.png` per
image. It uses original RGB and the same calibrated PCA/area/orientation
geometry as the CSV engine, with outlines, estimated/ambiguous flags and
measurement-error warning cards instead of bad numeric labels. Batch reports
always include all exported masks, irrespective of canvas visibility or the
Selected regions scope. Labels is snapshotted at run start: on adds the
readable side panel (source stays native-resolution); off gives source-sized
outline/axis PNGs. No new checkbox or model dependency is required.

These are presentation images, not training RGB or binary analysis masks.
Keep using `.image.png` as the full-mask reference. Empty detections get an
empty report; PNG-only failures leave valid masks/CSVs intact and are listed
in image/batch metadata and the completion dialog. The batch index contains
each report's relative path, saved/error counts, label setting and scope.

Row 0 is `_0001`; selecting row 5 alone preserves `_0006`. CSV `Segment` names
match those prefixes. Names are row-based, not persistent biological IDs;
mask edits/reordering or reloading subsets can change positions. Reloaded
bundles retain the original image stem rather than adding `.image` repeatedly.

Binary masks preserve exact pixels. Visual halo/closing cleanup affects only
RGBA alpha. Manifests record both tight `bbox` and padded `crop_bbox`; either
mask size can reconstruct the original canvas. All paths are relative to
their manifest, so original source files are not needed on the laptop.

Zero-detection images are saved with empty mask lists. Inference/save failures
are listed in `batch_results.json` and the completion dialog, never replaced
by stale cached predictions. Output folders are published after complete
writes. Segment folder resumes in the chosen root, checking source/model/settings
and saved-file hashes. Earlier image folders remain intact; new/repaired packages
get a numeric suffix. Export-only changes or missing derived files can reuse
saved masks without model inference. Older unverified results need confirmation.
Per-image files/checkpoints save as each image completes; the combined CSV is
rebuilt on completion or safe stop. Previous indexes/tables have numbered
`previous` backups. Explicit cached Batch results re-export still uses a fresh
`batch_export` child when its destination already contains a batch index/table.
The completion dialog gives the actual path. See
[export methods and verification](../docs/FOLDER_EXPORTS.md).

## File map

```
app/
│
├── plant_segmenter.py       ← entry point (just calls main())
├── gui_app.py               ← LeafSegmenterGUI: layout, panels, event handlers
│
├── app_visuals.py           ← all visual/style decisions
│   # COLORS, ICONS, apply_theme(root), ToolTip, AnimatedSpinner, status_color()
├── workspace_ui.py          ← editor-style shell and presentation components
│   # WorkspaceShell, ScrollRegion, FlowRow, Disclosure;
│   # focus mode, document metadata, region inspector, quick guide
│
├── tab_train.py             ← Training panel › "Train Custom Model" tab
├── tab_leaf_completion.py   ← Leaf Completion workspace
│   #   shape galleries: Geometric Shapes (Ovate, Lanceolate, …)
│   #                    Crop Species (Maize, Tomato, …)
├── leaf_shape_fitting.py    ← shared template rasters, bounded fit, safe mask application
├── tab_leaf_unfolding.py    ← Leaf Unfolding workspace
├── leaf_unfolding.py        ← crease proposals, inverse reflection, uncertainty diagnostics
├── color_filter.py          ← colour-based mask filter
│   #   2D Hue×Saturation picker + Value slider, multi-rectangle selections,
│   #   eyedropper pick from the preview canvas
│
├── image_processing.py      ← pure image math (numpy/cv2, no GUI)
│   # ensure_uint8_rgb, rotate_left_90, preprocess_for_edges,
│   # enhance_leaf_edges_rgb, flatten_background_whiten,
│   # compute_vegetation_indices, enhance_with_vegetation_index,
│   # denoise_nlm, single/multi_scale_retinex, morphological_tophat,
│   # guided_filter_enhance, enhance_lab_green, white_balance_*,
│   # difference_of_gaussians, local_contrast_normalization,
│   # adaptive_gamma, shadow_highlight_correction
│
├── mask_utils.py            ← pure mask math (numpy/cv2, no GUI)
│   # mask_iou, dedupe_by_mask_iou, split_masks_by_cc,
│   # save_binary_mask, save_masked_crop_rgba,
│   # predict_extend_mask  (rosette circle/hull-wedge/ellipse + tapered blade)
├── export_names.py          ← portable image/region names and collision-safe folders
├── mask_exports.py          ← exact paired masks + padded matching RGBA crops,
│   # portable manifests, crop reconstruction and complete image packages
├── folder_exports.py        ← automatic per-image saves for SAM2/custom/YOLO,
│   # background scheduler, progress window, cooperative stop and resume
│   # run index, failure reporting, single/selected/cached export orchestration
├── batch_inference.py       ← captured GUI-free inference settings/model identity
├── batch_resume.py          ← completion checksums, source proofs and output lock
├── folder_preview.py        ← worker-side saved-report thumbnails and read-only
│   # live mask/measurement preview, Previous/Next pinned review, Live / Latest,
│   # completed-image dropdown with indexed jumps and synchronized selection,
│   # filename-only search/clear with stable filtered-to-history index mapping,
│   # bounded independent history reader, fit/zoom/pan and nonfatal error states
├── batch_phenotypes.py      ← canonical per-region rows, atomic image CSVs,
│   # portable mask links and streaming combined folder phenotype table
│
├── phenotyping.py           ← measurements + CSV export (no GUI)
│   # RGB/HSV/vegetation-index stats, PCA angle & major/minor axes,
│   # length/width after de-skew, compute_phenotypes,
│   # build_individual_rows / build_joint_row, write_*_csv
├── phenotype_measurements.py ← canonical version 2.0 geometry/color engine
│   # strict alignment, all components/holes, calibration, QC, summaries
├── phenotype_panel.py       ← Traits inspector, all-region table,
│   # background measurements and calibrated image/folder CSV export
├── scale_tool.py            ← two-point ruler tool, source-pixel distance,
│   # known-length dialog and px/mm calibration (no model dependency)
├── measurement_overlay.py   ← non-destructive PCA axes/trait labels,
│   # selected/all scope and original-resolution PNG/JPEG annotated reports
├── roi_geometry.py          ← native curve/angle/polygon geometry, exact mask
│   # run encoding, validated image-bound ROI JSON, and manual ROI CSV
├── roi_tools.py             ← canvas tracing, angle arc, named ROI manager,
│   # per-frame state, labels, calibration refresh and independent edit undo
│
├── sam2_utils.py            ← SAM2 loading + Hydra config helpers (no GUI)
│   # _resolve_sam2_cfg (short name / YAML path / directory),
│   # make_mask_generator, load_sam2_model, load_sam2_bundle
├── yolo_segmentation.py     ← optional YOLO adapter (no Tkinter/SAM2)
│   # official downloads, lazy runtime, local checkpoint/task validation,
│   # inference options and original-coordinate instance masks
├── yolo_training_data.py    ← checked binary instance masks → YOLO polygons/splits
├── yolo_trainer.py          ← shared CLI/native-GUI YOLO training backend
├── yolo_training_panel.py   ← independent YOLO training controls and safe stop
├── compute_devices.py      ← GUI-free automatic/explicit device resolution
├── device_widgets.py       ← friendly readonly compute-device dropdowns
├── yolo_panel.py            ← YOLO controls, queued jobs, downloads,
│   # class viewer, single-image/folder workflow, settings persistence
│
├── mask_completion.py       ← learned mask → mask U-Net completion;
│                               runnable as a CLI (train / test / infer),
│                               distinct from interactive geometric templates
├── tip_segmenter_model.py   ← custom U-Net definitions + predict_tip_mask
├── tip_segmenter_trainer.py ← custom U-Net training (images/ + masks/)
├── tip_classifier_trainer.py← legacy TIP / NOT-TIP classifier for SAM2
│                               candidates (the GUI now prefers the U-Net)
│
└── __init__.py              ← package init; re-exports the public API
```

## Design principles

1. **Pure functions stay out of the GUI file.**
   numpy/cv2 code that doesn't touch `self` or tkinter lives in
   `image_processing.py`, `mask_utils.py`, or `phenotyping.py`, so it can be
   tested without launching the GUI.

2. **Visual decisions live in `app_visuals.py`.**
   To retheme the app (colours, fonts, button sizes), edit that one file.
   Workspace layout and presentation helpers live in `workspace_ui.py`;
   scientific callbacks remain in the existing GUI/modules.

3. **Large panels get their own module.**
   Each Training tab and the colour filter are built by a `build(app, tab)` /
   `attach(app, parent)` function that receives the `LeafSegmenterGUI`
   instance.

4. **SAM2 is optional at import time.**
   Import errors are caught, so the GUI still launches and shows a friendly
   message if SAM2 isn't installed.
   YOLO is independently optional: Ultralytics is not imported until a user
   explicitly loads a YOLO model. Install its companion requirements only
   when needed.

5. **Self-contained.** Everything the GUI imports lives in this folder; it does
   not depend on scripts in the project root.

## UI Checks

From the project root, in an environment with the app dependencies and a
graphical Tk session:

```bash
python -m unittest discover -s tests -p 'test_workspace_ui.py' -v
```

The 15 checks cover workspace navigation, responsive controls, focus mode,
document/region information, selection persistence, geometric preview,
delete/undo, matching mask/crop export sizes, unchanged source arrays in view switching, and the custom
training command's backend path. They use synthetic fixtures and mocked
training, not GPU inference or a long training run.

Run all workspace and YOLO checks with:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The synthetic/mocked tests do not require Ultralytics or SAM2 weights. A
separate real YOLO CPU smoke test was performed; see the integration log for
the tested versions and limits.
