# Automatic Leaf Unfolding

Implementation/validation log - 2026-12-01. The follow-up user request
authorizes a local commit under nirwan1265 after validation, without pushing.

## Problem And Scope

The previous implementation estimated a line through heavily dilated mask
overlap, fell back to the flap's main axis when the parts did not meet, and
forward-splatted rounded pixel coordinates. It clamped out-of-frame pixels
onto image borders, closed gaps in the mask without assigning corresponding
RGB, and wrote normal source-image crops rather than the texture displayed
in the unfolding preview.

The new workflow proposes flap and crease geometry from user-selected masks
of **one leaf**, previews a reflection, and requires user Apply. It is not a
fold classifier, automatic RGB flap segmentation or 3D reconstruction.
Uncertainty is shown explicitly, not hidden behind a confidence percentage.

## Implementation

- `app/leaf_unfolding.py`: GUI-free shared-boundary sampling, deterministic robust line proposals, flap-role suggestion, reflection matrix, inverse image/mask mapping and diagnostics.
- `app/gui_app.py`: cached proposals, source-canvas crease guide, two-point manual fallback, angle/position/zoom, stale-preview guards, estimated application and Undo.
- `app/tab_leaf_unfolding.py`: scrolling options and pinned actions, role review, warning acknowledgment, crease drawing and useful angle offsets.
- `app/mask_exports.py`: correct transformed RGBA pixels, optional `.unfolded.png` patch, bbox/provenance in bundle/manifest, and transformed texture in annotated display.
- `app/batch_resume.py`: a stored transformed patch is a core artifact, not something that can be silently repaired from the untransformed source RGB.

The geometry estimator uses nearby **boundaries**, not the interior overlap
of two broadly dilated masks. Nearest boundary pairs provide midpoints; fixed
seed robust line fitting evaluates support, span, one-sidedness and reflected
overlap. A half-pixel boundary correction handles a shared raster outline.
Candidate overlap evaluation does not accidentally penalize valid tissue that
leaves the selected parts' temporary bounding box. Full image clipping is
measured separately when rendering the result.

Role suggestion compares candidates with a small smaller-flap preference;
the user can choose another part. Close role/line alternatives are warned.
Tiny/distant/unsupported contacts do not trigger a silent flap-axis fallback.
Masks and the image must share original coordinates. Proposal caches avoid
re-running line estimation on every drag or zoom.

## Important Geometric Distinction

The junction between disjoint visible regions is not necessarily the physical
crease: a folded flap can lie over the main blade. A whole visible-leaf mask
plus its flap subset often exposes the true outer crease more directly. The
app can use that shared outline without incorrectly treating every interior
overlapping flap pixel as a contact.

When masks instead describe disjoint visible parts, mirroring around their
junction can overlap stationary tissue. The app flags that ambiguity. It
does not fabricate the hidden main blade under the old flap footprint. If
the stationary mask does not contain that footprint, it remains unknown and
the warning must be resolved/acknowledged. The old flap is relocated, not
automatically duplicated. Select the correct material unit and inspect the
proposal; even clear shared geometry cannot prove a biological crease.

## Reflection And Safety

The affine reflection has determinant -1. The binary flap uses nearest
inverse raster sampling; RGB uses linearly interpolated masked premultiplication
normalized by warped mask weights, avoiding background bleed/black hole fill.
There is no blanket morphological gap closure. Stationary foreground and its
RGB win over a reflected overlap. The input image/masks remain unchanged.
Oblique raster reflections are approximate, not lossless 3D unfolding.

Output stays on the original image canvas. Pixels leaving the frame are
dropped, never clamped to a border; the source-center loss fraction is shown.
Reflected overlap above 15% and clipping above 1%, ambiguous support/roles,
or a missing main-mask footprint all produce warnings. These cutoffs are
review heuristics, not validated detection thresholds. Apply is disabled
until corrected or explicitly acknowledged; acknowledgment cannot invent a
missing crease. Draw two points in the Original view for a manual line. Click
mapping follows the displayed crop/zoom, and resize redraws the guide.

Apply checks the original SegResult identity, path, image hash and selected
mask pixels before mutation. It creates a new estimated record and asks
whether to keep/remove the originals (default keep); Undo restores them.
The record stores transformed-only pixels, crease method/geometry, matrix,
role, offsets, warnings/acknowledgment and overlap/clipping fractions. Source
RGB stays unchanged, and transformed geometry is excluded from ordinary
observed-color sampling through the existing estimated-pixel provenance.

## Portable Exports

Each unfolded mask can save an additional `<segment>.unfolded.png` containing
its cropped transformed RGB patch. `unfolded_image_bbox` retains that patch's
original-canvas coordinates. `unfolding_json` / bundle metadata preserves the
crease and matrix. Existing full-size and padded masks remain lossless and
aligned; RGBA crops use the transformed patch at the correct location rather
than the original pixels there. The `.image.png` reference stays original.
Annotated reports composite transformed texture for display, not measurement.

JSON and CSV reload restore the patch and provenance; stale/misaligned patch
dimensions fail explicitly rather than being resized into place. The core
resume inventory includes this patch because the original RGB alone cannot
repair a missing transformed texture. Non-unfolded results remain compatible.

## Verification

New pure and native Tk tests cover supported nested flap/leaf geometry,
role selection, deterministic/rotated crease estimates, uncertain/disjoint
parts, distant/internal flaps, manual source-coordinate clicks at zoom,
invalid points, cache reuse, reflection matrices, overlap/static preservation,
border loss without stripes, oblique color coverage/background isolation,
no old-footprint duplication, stale previews, keep/remove originals with Undo,
estimated traits, portable JSON/CSV/texture round trips, missing-core-artifact
resume rejection and pinned buttons on smaller windows.

Initial complete suite: **431 tests passed** in 186.8 seconds. Focused new
checks: **30 tests passed**. These are geometric/export regressions, not a
real folded-leaf accuracy benchmark; no annotated fold dataset was supplied.

Native UI review also passed: the supported synthetic example selected flap
Region 001, drew the crease on the Original view, enabled Apply without
warnings and produced no Tk callback errors. The scrolling options and pinned
actions were visually inspected. Screenshot/report: `native-window.png` and
`native-ui.json` in the local evidence directory below.

```bash
PYTHONNOUSERSITE=1 python -m unittest discover -s tests
```

Local logs/artifacts are in `/private/tmp/plant-unfolding/`. No new dependency,
training run, model download or environment change is needed. SAM2, YOLO,
U-Net, OCR and existing completion fitting are not replaced. Unrelated
existing worktree changes are excluded from the requested commit.
