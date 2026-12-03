# General Segmentation Training Workflow

Added 2026-12-03. This reorganizes existing training, not a replacement model
or a hidden-structure predictor. SAM2/YOLO inference, Custom models, Contrast,
leaf completion and unfolding remain independent.

## 1. Dataset & Label Review

Choose the format that matches your annotations, not the species or organ.

### One Foreground Mask Per Image

The former Roots / HPC workflow trains any foreground shape using aligned
binary masks and native-resolution image crops. Existing `root_dataset`
workspaces retain their manifests, reviewed masks, hashes and split groups.
The historical `root_*` filenames and `root-segmentation-v1` checkpoint format
are retained so server kits and returned models stay compatible.

Choose original images and a separate label workspace, then open existing
labels or prepare a pilot. Pilot preparation still uses a **dark-on-light
threshold proposal**, not universal anatomical recognition or SAM2; correct
or import each same-size binary mask before approval. It never overwrites an
existing nonempty workspace. Bright-on-dark or complex-background images need
appropriate corrected labels, not blind acceptance of the proposal.

Keep related plants/acquisitions together across train/validation/test. Inspect
guessed group IDs and held-out splits. You may explicitly approve an empty
binary mask when there is no chosen foreground in that image.

### Separate Masks Per Object

Use saved corrected masks from SAM2, YOLO, Custom or Contrast. Each image must
include **all instances of the chosen class**, not just your favorite object.

```text
my_dataset/
  images/sample.png
  images/negative.png
  masks/sample_inst01.png
  masks/sample_inst02.png
  masks/negative_nomask.txt
  label_review.json
```

Use **Add selected masks as target** or **Mark image as NO target**, then
**Refresh saved labels**. The table has one row per object or explicit negative.
Review every applicable row and click **Verify all labels**. UI launches pass
`--require-reviewed` to both existing trainers; direct legacy CLI calls retain
their previous opt-in review behavior.

Review keeps RGB imagery intact. Pink is the editable mask; cyan is the union
of the other saved objects, for context only. Brushes, rectangle eraser, Undo
and preview/apply size filtering change only the active mask. No resizing or
automatic largest-component filtering is performed. Fine detached fragments
can be valid, so inspect before applying a size filter.

Approval writes the corrected binary mask and its image/mask hashes to
`label_review.json`. Changes require review again. Missing annotations are
not negatives. **Remove selected object mask** backs up that mask under
`label_review_backups/`; removing the final object creates an **unreviewed**
NO-target marker. An empty positive mask cannot silently become a negative.
Painting a target into a reviewed negative replaces its marker with an object
mask. Neither review path changes original images.

## 2. Train

| Model family | Input / behavior | Starting weights / resume |
| --- | --- | --- |
| Classic U-Net | Saved instances become one target-pixel union; ResNet18 or small architecture; whole-image resizing/letterboxing as before | Own matching classic `.pth` via Starting model; weights-only, fresh optimizer. ImageNet encoder checkbox is separate. |
| YOLO segmentation | Saved masks stay individual objects; one named class per dataset; YOLO polygon conversion | YOLO segmentation `.pt`, Browse or Download; existing per-run output/checkpoint handling. |
| Native tiled U-Net | One reviewed binary mask per image; ResNet34 or small architecture; native crops and fixed validation previews | New runs initialize without pretrained downloads; Resume uses the matching run's saved model/optimizer/config. |

These checkpoint families are **not interchangeable**, even when two names
contain "U-Net". Classic initialization now fails on incompatible architecture
or weights instead of silently starting from scratch. A blank Starting model
path uses the output checkpoint only when initialization is checked. Existing
saved model formats are unchanged.

YOLO is generally not the right label format for a connected thin network;
polygon masks can lose holes, fragments and fine detail. Unsupported topology
is still rejected unless its existing approximation option is explicitly used.
Native tiled-U-Net offers connectivity guidance, but new GUI runs default its
weight to **0 (off)** so it does not impose a root-like prior on all shapes.
Previously exported configs and trainer defaults are not rewritten.

Device dropdowns retain Auto, CPU, NVIDIA CUDA and Apple MPS behavior. Native
Slurm export is under Train; it only writes a kit and does not submit a job.
See [the HPC guide](ROOT_TRAINING_HPC.md) for environment prefixes and commands.

## 3. Evaluate & Use

For native tiled U-Net, select the returned/local run in Train, then refresh
its status and validation preview here. Choose matching `best.pth`/`last.pth`
and predict the current image using saved tile settings. Classic U-Net loads
its chosen checkpoint; YOLO loads the trained best checkpoint or a selected
`.pt` through its existing backend. Existing loaded SAM2/other models are not
unloaded when switching training format or family.

Classic U-Net logs training-batch IoU, **not held-out validation**. Native fixed
crop previews and YOLO validation are useful diagnostics, not proof of accurate
biological traits. Always test independent images and compare measurements
against reliable reference annotations. This workflow segments visible pixels;
it does not infer occlusion, root identity or hidden topology.

## Change Record / Focused Checks

Implementation is split into `training_workflow.py` (three-step layout),
`target_review_panel.py` (instance/negative review UI), `target_label_review.py`
(approval/hash checks) and adapters to the existing trainers/reviewer. Existing
model implementations and checkpoint formats are preserved. Contrast and the
preceding rectangle/brush/size-filter review tools are included in this release.

Verification is restricted to changed review/layout/trainer-routing and
Contrast integration, using temporary synthetic images and mocked model/job
operations. No pretrained inference, full suite or real training is run for
this update. Local datasets, weights, environments and outputs are excluded
from the publication, and every staged file must be below 25,000,000 bytes.

**Verification:** 73 focused tests passed: 9 label/weight safeguards, 10
three-step workflow checks, 10 native workflow checks, 9 U-Net/YOLO routing
checks, 17 brush/editor checks and 18 Contrast checks. Training subprocesses
and model loads were mocked. The UI was rendered at 1448 x 875 and 1080 x 720;
the changed training controls fit horizontally and no Tk callback errors were
reported. These are software checks, not biological accuracy measurements.
