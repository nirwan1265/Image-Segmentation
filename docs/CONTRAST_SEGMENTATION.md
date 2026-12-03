# Contrast Segmentation - 2026-12-03

## Scope

An independent, weight-free thresholding backend in the main Model selector.
This generalizes the root-label proposal method to arbitrary dark-on-light
or light-on-dark images. It is explicitly NOT a trained model or root/fungal
shape recognizer. It does not replace or modify saved root-review masks.

## Controls

Select **Contrast** in Segmentation > Setup, open an image, and click Segment.

| Control | Default / meaning |
| --- | --- |
| Polarity | Dark objects on light background |
| Gray threshold | 205; foreground is strictly darker than cutoff |
| White background preset | Dark foreground, threshold 205 |
| Black background preset | Light foreground, threshold 50; strictly brighter than cutoff |
| Min region area | 0; no cleanup unless explicitly raised |
| Separate connected regions | Off; all foreground is one semantic mask |

Input is the uint8 RGB working image at original working dimensions, including
explicit rotation. Pillow's RGB-to-L conversion matches the existing root
proposal method. Contrast does not use the Adjust pipeline, custom-model leaf
color filters, SAM2 proposals, morphological smoothing or largest-only cleanup.
The original image is not modified. It is not a physical calibration method.

For dark objects, a HIGHER threshold selects more; for light objects, a LOWER
threshold selects more. Equality is excluded in either mode. Brightness alone
cannot distinguish roots from debris, uneven shadows, text or similarly dark
background. Transparent files should be composited onto the intended light/
dark background before use, as the shared app loader supplies RGB images.

Optional minimum area uses 8-connected regions: all surviving regions are
retained. Attached fine tips belong to their larger region, but disconnected
roots can be removed. Splitting outputs one mask per connected region, not per
biological root. More than 500 outputs, or outputs exceeding 256 million total
boolean mask pixels, raise an actionable error before allocating all masks;
choose a combined mask, increase minimum area or crop instead. No regions are
silently dropped because of that limit.

## Integration

- Single-image work runs on a queued CPU thread; Tk updates happen on the UI
  thread. Changed image pixels, regions, options or backend invalidate a late
  result. Errors preserve previous regions. Replacing existing masks supports
  the app's Undo. SAM2, YOLO and Custom model objects are not unloaded/mutated.
- Index 0 is a real foreground region, including in overlay, picking and
  inspection. It is not treated as a SAM-style aggregate/background entry.
- Contrast records identify `meta.source=contrast`, threshold, polarity,
  cleanup/split options and algorithm version. They do not fabricate a learned
  confidence or model-weight identity. Existing phenotype CSV fields report
  `model_source=contrast` and observed segmented geometry.
- Save/load settings uses `contrast_segmentation`, so the existing numeric
  image-adjustment `contrast` field is not overwritten by backend options.
- Segment folder uses frozen options and the same backend function, then the
  usual per-image masks/crops, phenotype tables, annotations, text review,
  progress/stop and verified resume pipeline. Threshold/polarity/area/splitting
  changes invalidate inference reuse. Other models' loaded weights do not form
  the Contrast identity. Mask corrections and biological validation are still
  required before scientific use.

## Files / Verification

`app/contrast_segmentation.py` contains the GUI-free algorithm and validated
options. `app/contrast_panel.py` contains controls and queued single-image work.
The GUI, frozen batch runner and folder inference signatures route Contrast
explicitly before trained-model fallbacks. No packages were added.

Testing is limited to the new backend and its UI/batch integration using tiny
synthetic images, including three folder inputs and verified resume. No SAM2/
YOLO inference, pretrained downloads, full-app suite or model training is run.
The root label-review changes are preserved. Initially kept local, Contrast
and review tools are included in the user-authorized publication of the
general three-step training workflow on 2026-12-03. Weights, environments,
local datasets and generated runs are excluded.

Verification: 18 focused tests passed (7 algorithm checks and 11 UI/integration
checks), including both polarities, exact root-proposal equivalence, settings
compatibility, mode isolation, first-mask picking, Undo, stale-result rejection
and three-image folder export/resume. Native controls were visually checked
at normal and 1080 x 720 window sizes without Tk callback errors. Synthetic
results do not establish biological accuracy on user images.
