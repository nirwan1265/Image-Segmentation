# Phenotype Measurement Upgrade

## Scope and Saved Stages

1. **Measurement engine (saved):** validated mask/image alignment,
   rotation-safe geometry, color statistics, calibration, and quality flags.
2. **Interface (saved):** live selected-region traits, an all-region phenotype table,
   explicit scale calibration, image/folder CSV export.
3. **Integration (saved):** one engine for previews and existing phenotype exports;
   automatic measurement after segmentation/edits; preserve SAM2/YOLO.
4. **Verification/docs (saved):** synthetic geometry/color/calibration cases, export
   integration, existing regression suite, README definitions and limitations.
5. **Interactive ruler calibration (saved):** source-coordinate line drawing,
   known-length dialog, live px/mm calculation, pre-segmentation calibration,
   and regression tests. See the checkpoint below.
6. **Measurement overlays and annotated export (saved):** PCA length/width
   lines, region/area/orientation labels, show/hide and All/Selected scope,
   PNG/JPEG presentation reports, calibration/edit refresh, README and tests.
7. **Native manual tools (saved 2026-11-30):** curved ruler, three-point angle,
   polygon/exact mask named ROIs, independent edit history, explicit JSON
   persistence and separate manual ROI CSV. See `docs/NATIVE_ROI_TOOLS.md`.
8. **Folder and paired-mask exports (saved):** Segment folder auto-saves each
   image; shared stable-within-list names, full + padded binary masks, paired
   RGBA bounds, portable manifests and explicit failure handling. See
   `docs/FOLDER_EXPORTS.md`. Numeric trait definitions are unchanged; filename
   and Segment identifiers use the new shared zero-padded scheme.
9. **Automatic folder phenotype CSVs (saved):** per-image region tables and
   a streaming combined table, captured measurement flags/applied scales,
   portable mask links, QC error rows and atomic per-image CSV publication.
   See the follow-up checkpoint in `docs/FOLDER_EXPORTS.md`.
10. **Automatic batch annotated PNGs (saved):** original-RGB reports per image,
    matching calibration, run-start label visibility, all exported regions,
    empty/QC cues and nonfatal report-error metadata. See the annotated-image
    follow-up in `docs/FOLDER_EXPORTS.md`.
11. **Folder progress, safe stop and resume (saved):** background inference for
    SAM2/Custom/YOLO, image-count progress, finish-current-image Stop, per-image
    checkpointing, and content-verified same-output resume. Export-only changes
    and damaged derived reports reuse valid saved masks; changed sources/models
    require inference. Original result folders and previous index/table backups
    are retained. See `docs/FOLDER_EXPORTS.md` for recovery/verification details.
12. **Live folder report previews (saved):** each saved/reused/repaired image's
    annotated report appears inside the progress window with mask outlines and
    calibrated measurement overlays. Bounded thumbnails, fit/zoom/pan, explicit
    unavailable/failed states, and main-thread Tk cleanup. Preview display does
    not alter the editing canvas, masks, CSVs, report resolution, or resume keys.
13. **Folder preview history (saved):** Previous/Next review during inference,
    a pinned selection/zoom that new completions do not replace, position/mode
    indicators, and Live / Latest to follow results again. Metadata-only history
    reloads saved reports through an independent bounded reader; stale reads and
    missing reports cannot overwrite the chosen result or stall the batch.
14. **Completed-image preview dropdown (saved):** direct jumps to numbered
    source/status/count entries, including reused/repaired results and marked
    error cards. Selection stays synchronized with Previous/Next and Live;
    choosing an entry pins review while new completions append to the list.
    Uses the existing bounded reader; no inference/output/resume changes.
15. **Filename search (saved):** case-insensitive substring filtering and Clear
    for the completed-image dropdown; stable matching-index mapping, no-match/
    outside-filter feedback, and incoming matches while a batch continues.
    Three focused search examples were tested, not a new full-suite run.

No staging, commits, or pushes. Preserve existing uncommitted work.

## Overlay Checkpoint (2026-11-30)

- `app/measurement_overlay.py` contains the pure annotation builder, Pillow
  renderer, safe exporter, and Tk controller. Controls live under Export >
  Measurements > Measurement overlays, with quick Measurements/Labels
  checkboxes in Traits. Canvas overlays are off initially to avoid clutter;
  labels are enabled. All/Selected scope also controls exports.
- The canonical geometry engine exposes optional private PCA axis endpoints
  through `geometry(..., include_axes=True)`. Normal measurement dictionaries,
  CSV definitions and method version 2.0 are unchanged. Axes span the same
  projected pixel footprints as `length_major_px` and `width_minor_px`; they
  are not a curved midrib, local cross-section, caliper rectangle, or leaf-tip
  direction. Endpoints can extend outside the silhouette at a projection bound.
- Overlay geometry is computed separately from selectable CSV feature groups,
  so turning a CSV checkbox off does not remove a requested overlay trait.
  Exact foreground area includes holes/all components. Empty masks are omitted;
  mismatched masks produce visible errors, never implicit resampling.
- Green length and blue width axes have endpoint ticks; gold lines trace all
  mask contours, including holes. Per-region cards show zero-based region ID,
  PCA length/width, foreground area, and orientation. Units are px/px^2 or
  mm/mm^2 according to the **applied**, not merely typed, calibration.
- Orientation is axial (undirected), 0 = image-right, positive = clockwise.
  Near-round masks have ambiguous orientation and are labelled accordingly.
  Completed/inferred geometry is explicitly ESTIMATED using existing metadata.
  Missing historical completion metadata cannot be reconstructed here.
- The preview uses a transparent, separate canvas image with actual rendered
  source bounds and pixel-center transforms. Zoom/pan/Fit/resize affect only
  display. Known full-image views are explicitly tracked; crop/unknown views
  suppress annotations. Selecting masks while enabled keeps the full image.
  Ruler calibration suppresses overlays until it ends; cancel restores them.
- Background annotation jobs snapshot records without reading Tk variables
  from worker threads. Results are keyed to measurement generation, source
  result, image path, and scale. Stale results are discarded after edits or
  calibration changes; pending Tk timers are canceled on root destruction.
- Annotated export uses original RGB, never the enhanced preview, a selected
  crop, or screenshot. Labels enabled: add a separate right-side trait/legend
  rail, growing the report canvas as needed, without resampling the original
  at top left. Labels hidden: source dimensions, outlines/axes only. Export
  respects All/Selected scope and Labels even if canvas overlays are hidden.
  Read the image dimensions as presentation dimensions, not specimen extent.
- PNG is lossless; JPEG is supported at quality 95 and is lossy. Export refuses
  to overwrite the source (including same-file aliases). A same-directory
  temporary file plus atomic replace prevents partial reports on save failure.
  Errors remain visible. Source RGB and binary mask arrays are untouched;
  annotated presentation images are not quantitative analysis masks.
- Verification: **111 tests passed** in the complete suite, including **22 new
  overlay tests** covering canonical axes/values, rotated translation,
  scale powers, holes/fragments, ambiguity/estimated flags, transparency and
  hide-label behavior, native-resolution PNG/JPEG, safe/failed saves, real Tk
  controls, selected scope, mode/context handling, zoom/pan/resize, calibration,
  edits/undo, stale jobs, and export errors. Synthetic overlay/report PNGs were
  rendered and visually inspected; this was not a native app screenshot or
  biological accuracy validation. No new dependencies or model training.

Run the complete suite with:
`PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -q`.

## Ruler Tool Checkpoint (2026-11-29)

- `app/scale_tool.py`: drag or two-click ruler tool, measured pixel overlay,
  positive finite millimeter entry, live px/mm, Apply / Redraw / Cancel.
- Uses the actual rendered image-item bounds (including integer resize and
  Tk placement rounding), converting endpoints back to floating source pixels.
  Zoom, pan, Fit, focus mode, and window dimensions do not alter the reference.
  Points outside the image and lines shorter than one source pixel are rejected.
- Starts from the full source image. Crop, Pick, and the color eyedropper are
  mutually exclusive with ruler drawing. Esc cancels. Changing source image,
  working-image array, path, or preview context cancels pending calibration.
- No source RGB or binary mask edits. Applied scales flow through the existing
  phenotype controller, including explicit confirmation of shared folder scale.
  Invalid input, Cancel, Redraw, or declining folder confirmation preserves
  the last applied calibration. Calibration works with no segmentation masks.
- Image navigation also refreshes the scale field before masks exist, avoiding
  a stale previous-image calibration label. Per-session storage is unchanged;
  CSV files record the applied factor. No new dependencies, commits, or pushes.
- Verification: **89 tests passed**, including **17 ruler-specific tests**.
  Command: `PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -q`.
  Real Tk widget/canvas tests cover drag/two-click input, live dialog validation,
  cancel, redraw, folder confirmation, source changes, mode switching, zoom/
  pan/Fit/resize geometry, the small-window toolbar, unchanged masks/RGB, and
  recalculated mm^2 traits. No new model training or biological validation was
  performed; visual appearance was not verified through a native screenshot.

## Reference and Audit

The supplied `auricle_shape_analysis (1).py` was read as reference, not run or
imported. It shows useful mask-driven traits, scale handling, and QC. Its
auricle-specific tip/chord/depth assumptions are not applied to every object.
Pigmentation/color fractions are proxies, not chemical measurements.

The original application has duplicate measurement implementations. The
rotation/deskew path can clip masks, geometry can mix area from all fragments
with perimeter/hull from just one, the standalone extent uses the image area
rather than the region's bounding box, and inferred pixels can contaminate
color measurements. These are measurement correctness issues, not model issues.

## Measurement Rules

- Use aligned original RGB and binary masks, not display overlays or enhanced
  previews. Reject mismatched sizes; do not resize a mask to make it fit.
- Preserve holes and all components. Do not smooth, fill, or choose the largest
  component silently before measuring.
- Default units are pixels and pixel-squared. Physical units require explicit
  positive, finite pixels-per-millimeter calibration at the specimen plane.
- Report straight PCA spans and caliper dimensions, not curved midrib length.
- Bounding-box height is image-axis height, not biological plant height.
- Exclude known predicted/filled pixels from color statistics. Reconstructed
  geometry is labelled as estimated; never invent observed color for it.
- Summed object areas may double-count overlaps. Also report union area.
- RGB/Lab/HSV descriptors and vegetation indices depend on lighting/camera;
  they are not calibrated reflectance, pigment concentration, or NDVI.
- Generic mask geometry cannot uniquely identify biological auricle tips or
  homologous landmarks. A specialized profile needs separate validation.

## Resume

### Saved Engine / Interface Checkpoint

- Added `app/phenotype_measurements.py` and `app/phenotype_panel.py`.
- Measurement fields include pixel area, PCA spans and cross-sections,
  calipers, maximum Feret diameter, image-axis bounds, centroid/orientation,
  contour perimeter/all components/holes, convex hull, shape ratios,
  RGB/HSV/Lab descriptors, normalized RGB greenness proxies, calibration,
  estimated-area separation and quality flags.
- Added Traits inspector tab, per-image phenotype table, calibration controls,
  automatic background measurements, and image/cached-folder CSV export.
- Existing GUI phenotype exports and standalone `compute_phenotypes` now
  delegate to the same engine. No automatic model inference is involved.
- First 58-test run passed (42 existing + 16 initial measurement cases).
  Additional calibration/provenance/UI checks are still being added.

### Saved Integration Checkpoint

- Per-image calibration is session-scoped. A scale applies to that image only,
  unless the user explicitly confirms a common scale for the folder. Per-image
  overrides take precedence; unrelated paths do not inherit a scale.
- Physical columns are added only with a valid applied scale. Pixel columns
  always remain available. CSV includes the applied `scale_px_per_mm`.
- The Traits tab and existing/new CSV exports use the same canonical engine.
- Binary mask exports now preserve exact segmentation pixels/holes. Closing,
  erosion, and feathering affect RGBA visualization crops only, not binary
  measurement masks. Prefer binary masks, not feathered alpha, for analysis.
- Estimated/completed geometry provenance survives JSON/CSV bundle reload.
  Known predicted pixels are saved in `.predicted.png` sidecars; colors exclude
  these pixels. Unknown reconstructed color is left missing, not guessed.
- Folder CSV export includes unvisited lazily loaded batch bundles, not just
  masks already visible in the cache. Errors become explicit CSV rows.
- Existing joint summaries distinguish summed vs union area; ratios are not
  summed, and axial/circular means handle wrapped orientations.
- The supplied saved auricle bundle in `Leaf_auricle_output` was measured
  without modifying its files: image/mask both 547 x 1009; 50,753 mask pixels;
  PCA spans 483.35 x 222.16 px; calipers 497.65 x 199.59 px. This is a smoke
  test, not an independently validated biological measurement. No mm units
  were invented without a calibration.

### Saved Verification Checkpoint

- **72 tests passed**: 42 previous workspace/YOLO checks, 18 measurement-engine
  checks, and 12 phenotype GUI/export checks. Run:

  ```bash
  PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -v
  ```

- Known rectangles, translation/rotation, fragments, holes, tiny/empty masks,
  masked colors/Lab units, calibrated lengths vs squared areas, invalid scales,
  strict alignment, inferred-color exclusion, wrapped orientation summaries,
  union vs summed area, legacy helper consistency and heterogeneous CSV
  columns were checked.
- Real Tk tests checked automatic measurement, table/mask selection,
  calibration isolation, invalid inputs, edits/undo refresh, existing CSV
  consistency, exact binary exports, predicted-pixel export/reload, calibrated
  CSV export, and lazy folder-bundle export.
- Root/app README and field definitions were updated. Python/shell syntax
  and whitespace checks passed. No new dependency was installed for this pass.
- A cosmetic busy-window decoration failure observed on the local Tk build
  now falls back to a normal progress window rather than aborting export.

### Verification Limits

- Tests ran with the existing macOS Conda/Tk environment. No native screenshot
  inspection or Windows/Linux visual verification was performed.
- Synthetic geometry tests and one existing auricle bundle are not a biological
  accuracy validation against expert measurements or a calibrated ruler.
- No segmentation/completion model was retrained or changed by this feature.
- Saved files from earlier measurement versions were not rewritten. Their
  definitions/results can differ; regenerate comparable datasets consistently.
- No staging, commits, pushes, or edits to the supplied Downloads script or
  the existing auricle image/mask files.

## Field Definitions (Version 2.0)

- `area_px2`: foreground pixel count, including every component and excluding
  holes. No hidden largest-component selection or mask cleanup.
- `length_major_px` / `width_minor_px`: spans projected onto the PCA axes,
  including each pixel's unit-square footprint. Not curved midrib length.
- `length_bbox_px`: retained legacy name, now an alias for the PCA long-axis
  span; not the image's vertical dimension.
- `width_row_max_px` / `width_row_p95_px`: maximum / 95th percentile transverse
  envelope breadth in one-pixel longitudinal PCA bins. Gaps between separated
  tissue within a cross-section count toward envelope breadth.
- `bbox_width_px` / `bbox_height_px`, `axis_width_px` / `axis_height_px`: tight
  image-axis bounding-box dimensions. Centroid is in original image coordinates.
- `orientation_deg`: major-axis direction relative to image x; image y points
  down. `deskew_angle_deg` is the equivalent alignment angle, not a raster
  rotation performed before measuring. Nearly round masks have ambiguous axes.
- `caliper_length_px` / `caliper_width_px`: long/short sides of the minimum-area
  enclosing rotated rectangle of the pixel footprint.
- `feret_max_px`: maximum separation on the convex envelope of pixel squares.
  It is not automatically a biologically homologous auricle tip-to-tip chord.
- `perimeter_px`: OpenCV contour-length estimate, including all components
  and hole boundaries, on pixel-center contours. Resolution/annotation-sensitive.
- `contour_area_px2`: net polygon area of those pixel-center contours, which
  differs from the foreground pixel count, especially on small/thin objects.
- `circularity`: `4*pi*contour_area_px2/perimeter_px^2`. Both numerator and
  denominator use the same contour convention; unlike the old formula, it
  does not mix pixel count with a smaller point-center contour perimeter.
- `hull_area_px2`: continuous convex-envelope area of foreground pixel squares;
  `solidity = area_px2/hull_area_px2`. Holes/fragments reduce solidity.
- `hull_perimeter_px`: pixel-center convex hull contour length;
  `perimeter_hull_ratio` uses the same center-contour convention.
- `extent`: foreground area / tight bounding-box area, not / full image area.
- `equiv_diameter_px`: diameter of a circle with the same foreground area.
- `eccentricity`: PCA covariance eccentricity (0 round/isotropic, near 1 elongated).
- `components`: 8-connected foreground regions. Holes use complementary
  4-connected background connectivity; `hole_area_px2` counts hole pixels.
- `mean/median/sum/std_R/G/B`: original masked RGB values, 0-255. No overlay,
  enhanced preview, or predicted fill color contributes.
- `mean_H/S/V` etc.: OpenCV H 0-179, S/V 0-255. The legacy arithmetic hue
  descriptors remain; `hue_circular_mean_deg` is the wrapped mean in degrees,
  excluding zero-saturation pixels. Undefined hue is missing.
- Lab uses OpenCV floating RGB conversion: L* 0-100 and signed a*/b*.
  `lab_red_fraction` is the fraction with a*>0, a color proxy, NOT anthocyanin.
- ExG/ExR/ExGR/GLI use RGB normalized to 0-1, independently of the RGB checkbox.
  `green_frac` is G>R and G>B, not a trained stress class or calibrated NDVI.
- `observed_area_px2`, `predicted_area_px2`, `geometry_source`: distinguish
  known observed-color tissue and inferred geometry. Unknown predicted extent
  is missing, not zero. Completed geometry stays explicitly estimated.
- `qc_flags`: review cues, not automatic rejection. Angular outlines may be
  real anatomy, not bad annotations. Small-mask and perimeter traits need care.

Older bundles lacking completion provenance cannot be retrospectively
classified as observed vs predicted tissue from a binary shape alone. Review
or regenerate those files; this upgrade cannot recover missing provenance.

## Physical Units and Image Conditions

Click **Scale** in the canvas toolbar or **Export > Measurements > Draw
ruler line**. Drag along a known ruler interval or click both endpoints.
The canvas switches to the full source image, not a selected mask crop.
Enter the interval's real length in mm in the dialog; its live calculation
is source-pixel distance / mm. Example: 150 pixels over 10 mm gives 15 px/mm.
Apply calibration to update lengths (divide by 15) and areas (divide by
15 squared). A ruler at the same specimen plane is essential.

This also works before segmentation. Alternatively, type 15 into Export >
Measurements > Scale and Apply. Blank + Apply removes that image's scale.
Reapply/verify after resampling or a changed camera setup.

The calibration is isotropic and does not correct perspective, lens distortion,
folding, or out-of-plane surfaces. A single picture does not measure true plant
height, thickness, 3D surface area, volume, mass, or pigment concentration.
Color comparisons need controlled lighting/camera settings and ideally a color
standard. Physical-unit calibration is not color calibration.

Individual CSV has `source_image`, `segment_idx` (current zero-based mask row),
class/model provenance, method version, applied scale, QC, and trait columns.
Mask list edits can renumber rows; these are not biological tracking IDs.
Mask+phenotype exports use zero-padded `Segment` names matching the source
mask-list row (`row 0 -> _0001`), not the selected-subset ordinal, and include
`segment_idx` to identify that row. See `docs/FOLDER_EXPORTS.md` for naming
and paired-mask changes made after the original measurement checkpoint.
Missing values are blank; a mixed calibrated/uncalibrated folder keeps all
columns and leaves unavailable physical values empty.

No arc/tip/homology-specific auricle traits, skeleton/geodesic length, texture
panel, XLSX report, or chemical/3D inference is claimed in this generic pass.

Read this file and the working-tree diff. Current app: `app/plant_segmenter.py`.
The older root-level GUI is not the target. Existing GUI/YOLO checkpoints
remain in `docs/UI_REDESIGN.md` and `docs/YOLO_INTEGRATION.md`.
