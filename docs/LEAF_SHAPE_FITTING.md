# Bounded Leaf Shape Fitting

Implementation log - 2026-12-01. Changes were validated locally first; a
subsequent user request authorized committing under nirwan1265, without pushing.

## Changes

The Leaf Completion gallery previously centered a hand-drawn shape at the
visible mask centroid, aligned it using PCA and used visible projected
extents for size. It did not optimize overlap. Crop Species thumbnails had
separate drawing code, while fitting those names fell through to an ellipse.
Some thumbnails also represented an entire rosette/tiller cluster rather
than the individual leaf being completed.

The current implementation uses one shared geometric/species template
registry for gallery icons, the selected icon and fitted masks. All 18 crop
choices have an explicit silhouette. Unknown names raise an error rather
than silently becoming an ellipse. Templates are stylized priors, not traced
specimens, species-identification models or validated biological anatomy.

Arabidopsis is one blade and petiole; Barley is one blade. Tomato/Potato are
pinnate compound-leaf templates and Soybean is trifoliate. An isolated leaflet
should normally use a suitable geometric form instead. Lobed Cassava,
Cotton, Grape and Cucumber templates have actual lobes; grasses have distinct
blade profiles; other crops have their own blade/petiole combinations.

## Search And Controls

`app/leaf_shape_fitting.py` is GUI-free NumPy/OpenCV code. It performs a
deterministic bounded multistart pattern search over center, orientation,
width and length. PCA/projected extents initialize the search rather than
constituting its final answer. Both apex/base orientations are considered.
Orbicular remains circular instead of being stretched into an ellipse.

The score balances:

- Uncovered fitting support: weight 3.
- Added area divided by fitting-support area: user cost, default 0.6.
- Boundary distance/support term: weight 0.06.
- Small scale regularizer: weight 0.01.

**Added-area cost** increases the price of excess tissue. It is not a model
confidence threshold. **Max auto-added %** defaults to 50% of the original
mask's area, not 50% of an unknown complete leaf. Increase cost/lower the
limit for conservative guesses. Zero permits no automatic addition. The
search has a growth-constraint penalty and chooses the best admissible
candidate it found; the result is checked at native resolution too.

A padded downsampled working canvas bounds work independently of photograph
size. Candidate extents must stay inside that padded search canvas, avoiding
an apparent area benefit from hiding part of a template outside it. Search
is local/multistart, not a guarantee of a mathematical global optimum. The
displayed coverage is before the union with observed foreground, so it is
not artificially 100% just because originals are preserved.

If one component contains at least 90% of observed foreground, fitting can
ignore tiny peripheral components as support. Their pixels are still kept in
the final mask. The automatic native-resolution growth cap trims surplus
new pixels by distance to observations if rasterization makes it necessary.
Disconnected template islands that touch no original tissue are discarded.
The result stays in the original image canvas; no new image border is created.

The GUI caches up to four registrations by mask pixels/shape, template and
controls. Manual drag/rotation/size changes reuse the registration, and
resizing now retains existing translation/rotation. Explicit manual changes
override the automatic growth cap, with an on-screen notice. They still
cannot erase observed foreground. All options are in a scrollable sidebar;
Preview, Update Mask and Cancel stay pinned below it.

## Pixel Preservation And Provenance

Preview combines template foreground with the original mask. Manual contour
editing and final application enforce the same rule, so users can remove
proposed additions but not accidentally delete original tissue through this
tool. A pending preview is tied to its image/result and original mask
geometry. It cannot overwrite a different result or a mask edited since
preview. The historical direct Extend Shape action uses the same path.

Application supports Undo, recomputes bbox/area from actual pixels and records
new tissue as `meta.extended_bool`, with `geometry_source` set to
`estimated_or_completed`. Previously estimated pixels are retained when still
inside the mask. Existing exporters save the predicted-pixel PNG and restore
that provenance. Geometric traits describe completed geometry as estimated;
observed-color traits exclude inferred pixels. The source RGB image is not
painted or modified. In-memory `shape_fit` metadata contains the selected
fit parameters/score; these extra diagnostics are not currently exported by
the generic bundle writer.

## Verification

Pure tests cover all 36 gallery entries (Ellipse/Elliptical are intentional
aliases), distinct/non-ellipse crop silhouettes, connected templates,
determinism, malformed input/settings, no original-pixel loss, bounded native
growth at multiple resolutions, no floating new islands, observed outliers,
frame-edge leaves, explicit manual transforms and stale-preview/provenance
handling. Native Tk tests cover shared icons, cache reuse, transform
preservation, cost-triggered refitting, manual contour safety, application,
Undo, stale results, zero growth, invalid entries and export/reload of
predicted-pixel masks.

Synthetic regression: 12 analytic ellipses with four rotations and three
missing-region patterns. Mean full-mask IoU rose from **0.745** for the prior
centroid/PCA implementation to **0.900** for the bounded fitter. All original
pixels survived and automatic growth stayed within 50%. This is a controlled
geometric regression, not an independent real-occlusion accuracy estimate.
It does not validate true hidden leaf boundaries, species or stalk anatomy.

A full-resolution saved SAM2 maize mask (136,452 observed pixels) was also
fitted with the Maize prior. The result preserved every observed pixel,
added 26,981 pixels (19.8%, below the 50% cap), and took about 0.225 seconds
locally for registration plus native rendering. There is no hidden-mask
ground truth for this example, so it is a preservation/runtime smoke check,
not a reconstruction-accuracy claim.

Local evidence: `/private/tmp/plant-leaf-fit/` contains the synthetic comparison,
real-mask report/preview and regression logs. Run tests in the app environment:

Final regression: **401 tests passed** in 182.8 seconds, including 18 new
pure fitting checks and 12 native completion UI checks. The native workspace
was also rendered/inspected: no Tk callback errors, original pixels retained,
and pinned Preview/Update buttons visible inside the window. All 242 recorded
app environment package metadata files were unchanged. `git diff --check`
was clean. The subsequent commit check passed all 30 focused fitting/UI tests
again in 9.2 seconds. Unrelated worktree edits, model weights and environments
are excluded from the commit; no push was requested.

```bash
PYTHONNOUSERSITE=1 python -m unittest discover -s tests
```

No additional dependency or trained model is installed. SAM2, YOLO, U-Net,
OCR, folder-review logic and checkpoint files are not replaced. Unrelated
existing worktree edits are left alone.
