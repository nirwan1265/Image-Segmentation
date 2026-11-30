# Native Measurement Tools and Named ROIs

## Saved Stages (2026-11-30)

1. Pure geometry/file engine: polylines, three-point angles, polygon pixels,
   exact mask runs, image fingerprinting, validated JSON and manual ROI CSV.
2. Native Tk interface: toolbar, ROIs inspector, click/freehand input, angle
   arcs, names, show/hide, Finish/Undo point/Cancel, independent edit history.
3. Integration: calibration refresh, mode exclusion, full-source coordinates,
   per-image/crop/rotation frames; existing SAM2, YOLO and custom workflows
   remain independent. No new model, ImageJ/Fiji, Java, or dependencies.
4. Tests and README: synthetic geometry, actual Tk interactions, persistence,
   invalid imports, source safety, view/scale/frame changes and regressions.

Everything is saved locally without staging, committing, or pushing. Existing
uncommitted work is preserved. Current launcher: `app/plant_segmenter.py`.

## Controls

- Canvas toolbar: **Curved ruler**, **Angle**, **Named ROIs**.
- Right-hand **ROIs** inspector or Export > Measurements > Manual tools /
  Named ROIs. Opening a drawing tool returns to the full working image.
  The inspector scrolls vertically, with compact wrapping buttons so its
  naming/file controls remain accessible at smaller window sizes.
- Curve: click vertices or hold/drag freehand. Finish/Enter commits; Undo point
  removes one point; Esc/Cancel discards only the unfinished draft.
- Angle: endpoint, vertex, endpoint. The second click defines the corner.
  Three valid points commit an angle; an arc marks the corner. No reflex or
  directed angles; use separate mask PCA orientation for global direction.
- Polygon: click border vertices, Finish/Enter closes it. Degenerate and
  self-crossing/touching borders are rejected. A repeated closing vertex is
  normalized away. Freehand input is intentionally for curves, not polygons.
- From masks: select segmentation rows in Regions, then create independent
  exact named mask snapshots. Holes and components remain unchanged, and
  predicted/completed provenance remains explicit. No resampling or closing.
- Optional name while drawing; select exactly one row and Rename afterwards.
  Names are unique case-insensitively within each image frame, 1-100 characters,
  and cannot contain control characters. UUID identifiers persist independently
  of the name. Multi-select for Delete. Undo ROI edit restores up to 20 recent
  additions, renames, deletions, or imports for the current frame.
- Show ROIs and Labels affect display, not stored geometry or CSV inclusion.
  Selecting an ROI row highlights it and returns a crop preview to full view.

## Definitions and Coordinate Safety

`roi_geometry.py` is pure geometry/file I/O. `roi_tools.py` owns Tk state.
Geometry is stored as floating source-image coordinates, not screen pixels.
Actual canvas image-item bounds account for resize/placement rounding. Fit,
zoom, pan and canvas resizing do not modify recorded coordinates. Manual
tools, Crop, Pick, color eyedropper, and ruler calibration cannot draw at once;
switching cancels a draft, not existing ROIs. Stored labels are suppressed
during ruler calibration and on unaligned crop/custom previews.

Polyline length is the sum of consecutive Euclidean segments. There is no
implicit smoothing, spline, automatic skeleton or automatic biological midrib
detection. A curved trace is not the straight PCA span used in mask traits.
Accuracy depends on tracing, pixel resolution and calibration; all lengths
remain 2D projections, not true folded-surface or 3D lengths.

The unsigned minor angle uses atan2(abs(cross), dot) at the second point,
yielding 0-180 degrees; zero-length arms are rejected. Angles do not change
under the app's isotropic scalar calibration. Perspective/distortion and
anisotropic pixels are not corrected by this tool.

Polygon points are rounded to pixel centers and filled with OpenCV fillPoly.
Reported area counts foreground pixels, not analytic shoelace area. For example,
vertices (20,20), (40,20), (40,40), (20,40) include 21x21 foreground pixel
centers, so the area is 441 px^2. Existing mask ROIs use exact pixel runs;
holes/fragments are never filled implicitly.

Applied px/mm is shared with the existing phenotype/ruler controller. Length
divides by scale; area divides by scale squared. Without an applied scale,
only pixel lengths/areas are available. Typing a scale without Apply does not
calibrate. ROI data is separate from segmentation traits and does not change
measurement engine version 2.0 or previously defined PCA dimensions.

Per-session records are keyed by source path, dimensions, and decoded uint8
RGB SHA-256. Crop/rotation/changed working pixels get a separate frame;
returning to the same image/frame restores its in-memory records. Same-shaped
different pixels are not assumed to be aligned. Fingerprints are cached by
working-array identity; app operations replace source arrays rather than
modifying them in place. Mask conversion additionally verifies that masks'
source RGB matches the working frame. No geometry warping is inferred.

## Files and Persistence

**There is no autosave. Save JSON before closing the app.** Native ROI files
are not ImageJ `.roi` or `.zip` files, and don't include the source image.

JSON format `plant-segmenter-rois`, version 1:

- `image`: width, height, SHA-256, informational source path.
- `calibration_px_per_mm_at_save`: informational only; loading never changes
  the currently applied calibration or bypasses folder-scale confirmation.
- `rois`: stable ID, name, kind, estimated flag; curve/angle/polygon points,
  or row-major foreground runs `[start, length]` for exact binary mask ROIs.

Load validates the whole file before replacing anything. Dimensions and
decoded RGB must match; moving/renaming an otherwise identical image is okay.
Replacing current ROIs requires confirmation, and replacement is undoable.
Names/IDs must be unique; all points must be finite and on the canvas; mask
runs must be positive, sorted, non-overlapping and inside the image. Unknown
versions/types, invalid shapes, malformed coordinates, and invalid polygons
are rejected rather than guessed or resized.

Limits: 25 MB JSON; 1000 ROIs per image; 20,000 curve points; 1000 polygon
vertices; 100 million source pixels. Limits are safeguards, not performance
targets. Saving/loading large regions can still take time.

CSV writes all current-frame ROIs: source path, frame dimensions/fingerprint,
ID/name/type, estimated flag, applied scale, and appropriate path_length_px/mm,
angle_deg, or area_px2/mm2 fields. Unavailable physical values remain absent
or blank; they are never inferred from a saved scale. JSON carries geometry;
CSV is the measurement table. Use both for reproducible manual annotations.

JSON/CSV use same-directory temporary files and atomic replacement. Invalid
extensions/source-image overwrite are blocked; failed writes preserve the
previous destination. Images, masks and model checkpoints are untouched.

Native ROIs are snapshots, not live links to segmentation rows. Deleting or
editing a mask does not update an existing ROI. Explicitly recreate it when
needed. The existing mask annotated-image exporter remains segmentation-only;
manual ROIs are currently exported as their own JSON/CSV, not in that report.

## Verification

Complete regression suite: **137 tests passed**, including **26 new native
ROI tests**. `git diff --check` passed. Native Tk widgets/canvas interactions
and small-window geometry were exercised programmatically; no new native
screenshot or biological measurement validation is claimed.

26 added tests cover curve-vs-chord length, degenerate/0/45/90/180-degree
angles, pixel-area definitions, exact masks with holes/components, calibration,
invalid coordinates/runs/names, fingerprints, JSON/CSV roundtrips, bad imports,
atomic file errors, actual Tk click/drag/angle bindings, labels, tool switching,
zoom/pan/Fit/resize, crop/rotation/navigation, frame-mismatch rejection,
rename/delete/undo, independent mask snapshots, and scroll-accessible manager
controls with no horizontal button clipping at 1080x720. Unsupported manual
input disables ROI tools gracefully rather than breaking the image viewer.

Run the full suite:

```bash
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -q
```

Tests use synthetic images and do not load checkpoints or train models. They
are not biological or ImageJ numerical-equivalence validation.
