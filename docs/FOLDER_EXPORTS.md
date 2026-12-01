# Folder Segmentation and Paired Mask Export

## Reviewed Text Names (2026-11-30)

Optional **Setup > Text labels > Review text during Segment folder** now
pauses before saving each new/unapproved image. Starting with **Image has
text labels** checked also enables it for that run. The current masks appear
on the editing canvas and PP-OCRv6 suggests text in its independent process.
Correct/confirm the labels, inspect/apply nearby names, then **Save reviewed
image & next**. Unmatched/ambiguous masks keep default names. **Use default
names & next** explicitly saves without accepting any OCR suggestion.

The pinned save/default/stop buttons stay visible while the reviewer scrolls.
Use **Resume text review** in the progress window if it was hidden or you
navigated away. No image is exported just because OCR finished or found no
text. Text-only mask proposals can be removed, without modifying leaf pixels.

Stop before review approval leaves that image pending; previous packages are
kept. An approved save in progress finishes. Resume into the same output
skips verified approved images without OCR or segmentation, and repairs
derived files with their reviewed names. Compatible plain masks can gain
review/names without new inference. Unsaved images may need inference again.
Both text options off keeps normal automatic processing and Stop behavior.
The bundle and completion proof bind review/name metadata to the saved
result; per-image and combined phenotype CSVs contain the confirmed names.

Details and verification: [text review implementation log](TEXT_LABEL_WORKFLOW.md#folder-review-follow-up---2026-11-30).
No additional package installation, model/backend changes or commits were
needed for this follow-up.

## Saved Checkpoints

1. Audited Segment folder, selected/all exports, phenotype tables, portable
   bundle loading and the three model backends. Found memory-only folder
   runs, inconsistent batch filenames, selected-subset renumbering, cropped
   masks off by default, stale bbox/area use, and repeated `.image` names.
2. Added `export_names.py`, `mask_exports.py`, and `folder_exports.py`. All
   user-facing mask exports now share the same paired-mask/package writer.
   Dead duplicate mask-save methods and placeholder phenotype handlers were
   removed; active public actions keep their original method names.
3. Connected automatic per-image saves to SAM2/custom/YOLO folder runs,
   preserving each backend's independence and cache for reviewing results.
4. Updated README/workflow docs and added 25 export regressions. Complete
   suite: **162 tests passed**, with `git diff --check` clean. No new runtime
   dependency, staging, commits, pushes, dataset moves, or checkpoint edits.

## Workflow and Output

Open folder, choose/load the selected model, then **Export > Segment folder**.
Choose an output root and confirm. Successful images are saved as they finish,
not merely held in memory. Batch results is now an optional cached re-export.
Selected masks, All masks and Phenotype tables create an image folder too.

```text
output/
  batch_results.json
  phenotypes_combined.csv       added by the automatic phenotype follow-up
  leaf_01/
    leaf_01.image.png
    leaf_01.segmented.png
    leaf_01_annotated.png
    leaf_01_0001.mask.png
    leaf_01_0001.mask.crop.png
    leaf_01_0001.crop.png
    leaf_01_0001.predicted.png   optional known inferred-pixel provenance
    mask_manifest.csv
    leaf_01.mask_bundle.json
    leaf_01_phenotypes.csv
  leaf_02/
    ...
```

- `.mask.png`: lossless 0/255 PNG at the RGB analysis canvas dimensions.
- `.mask.crop.png`: exact binary subset using padded `crop_bbox`.
- `.crop.png`: RGBA segment with exactly the same crop dimensions/coordinates.
- `.image.png`: unenhanced RGB analysis reference, self-contained for reload.
- `.segmented.png`: model-input/processing preview, not necessarily a painted
  segmentation overlay; measurement always uses the original RGB reference.
- `.predicted.png`: full-canvas known predicted pixels when available.

Both binary mask sizes are mandatory, including when old settings files had
only one size enabled. Compatibility variables remain, but saved settings and
the UI now describe the actual pair. **Padding (px)** defaults to 8, accepts
0-1024, and clips to image edges; 0 gives the tight foreground box. Padding is
black background/context, not new foreground or resized tissue.

Bounding boxes/areas are recomputed from the actual binary mask, not trusted
from potentially stale model/edit metadata. Holes and all components are
preserved. Visual close/erode/feather settings affect only RGBA alpha, never
the binary masks. Raw RGB, masks and source files are not modified. Cropped
mask and RGBA file dimensions agree even with nonzero visual cleanup.

The full mask is in the same frame as `.image.png`. If rotation was enabled,
that is the rotated working canvas. The exporter does not infer or silently
resample back to the original unrotated file. Use the included RGB reference
for full-mask alignment; inverse-transform exports are not claimed.

## Naming and Collision Rules

Segment IDs are `<safe source stem>_<original current mask row + 1:04d>`.
Selecting row 5 alone produces `_0006`, exactly as exporting that row among
all masks. JSON/CSV carry zero-based `segment_idx`, one-based `mask_idx`, and
the exact filename prefix `segment_id`. Phenotype `Segment` values match.
Row numbers are not biological tracking IDs: deleting/reordering masks,
resegmenting, or loading only a subset can change row positions.

The portable result retains a logical `source_name` independently of its
copied `*.image.png` path. Single-image/selected/cached-batch re-export does
not grow `.image.image` prefixes. Geometry method version 2.0 and numeric
trait definitions are unchanged; filenames/Segment identifiers intentionally
use the new zero-padded scheme. Do not join new outputs to old ordinal names
without checking the index/source fields.

Unsafe filename characters and Windows device names are sanitized; names
are normalized for portable case/Unicode collision checks. Same-stem inputs
with different extensions use `leaf__png`, `leaf__jpg`, etc. Remaining
same-name collisions use a source-path hash, independent of processing order.
Original source names/paths remain in metadata for identification.

Existing image folders are not replaced: a new `__002`, `__003`, etc. folder
is allocated for new or repaired results. Segment folder now resumes in the
chosen root, while explicit cached Batch results re-export allocates a fresh
`batch_export` child if that root already has an index or combined table. The
completion message gives the actual output root. Select/copy that exact root
for Load batch results, rather than an older parent index.

## Portability and Failure Handling

Each image exports to a temporary directory under the selected root and is
published as a completed folder only after all images/masks/manifests save.
Failed writes remove only that newly created staging directory. Existing
source/results folders are untouched. PNG writes raise I/O errors instead of
silently ignoring OpenCV's Boolean save status. Index writes are atomic.

Paths inside each manifest are relative to that manifest, not the launch
directory or a different export root. New JSON version 2 adds `crop_bbox`,
requested padding, image dimensions and explicit region indices. Loaders
still accept legacy full/tight-crop exports. If a full mask is absent, a
cropped mask is restored to the reference canvas using `crop_bbox` (legacy
`bbox` fallback), with dimensions/bounds validated rather than resizing.

Zero detections produce a valid image package and empty mask list. Inference
and export failures are recorded separately per source path in the batch
index/dialog. Previous cached predictions may remain for review, but are
not exported as fresh results after inference failure. Cached re-export also
excludes those stale failed entries until replaced by a new result. Fresh
predictions whose disk export failed are retried by Segment folder on resume.
Successful files already published remain usable if a later image fails.
If a run is interrupted before its index writes, Load batch results can find
the completed per-image bundles via its existing directory scan.

SAM2 folder processing now uses the same enhancement pipeline as single-image
processing, retaining unmodified RGB for measurements. The rotation checkbox
is respected by all folder paths. A target filter returning zero masks is no
longer silently bypassed with unfiltered background masks. This is a behavior
correction, not a new model or accuracy claim.

The original synchronous SAM2/custom loop has been replaced by the background
folder scheduler described below. All three backends now share progress,
safe stopping, checkpointing, and verified resume. These are workflow tests,
not biological accuracy validation on live models.

## Verification

25 new tests exercise actual PNG/JSON/CSV files and Tk commands with synthetic
images and mocked model inference:

- Full/padded/cropped RGB alignment, edge clipping, exact holes/fragments,
  stale bounds/area, cleanup-independent binary pixels and prediction sidecars.
- Selected/all/folder filename agreement, case/extension/source collisions,
  non-destructive repeated exports, original names after reload, and CSV joins.
- Automatic SAM2/custom/YOLO folder saves, rotation-off behavior, zero targets
  without filter bypass, empty image bundles, stale failed cache exclusion,
  clear inference/save errors and atomic package cleanup.
- Portable batch reload, full-mask-missing crop reconstruction through JSON
  and CSV, legacy tight crops, invalid bounds/padding, and preset persistence.

Existing YOLO/provenance/layout tests were adjusted to the intentional new
per-image folder layout; their mask/metadata assertions remain intact.

```bash
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_*.py' -q
```

The original paired-mask checkpoint passed 162 tests. Tests do not train or run live SAM2/custom/YOLO checkpoints,
validate plant phenotypes biologically, or establish fresh-install/platform
compatibility. No commits were created.

## Automatic Phenotype CSV Follow-Up

Segment folder and cached Batch results exports now always include a
`<source stem>_phenotypes.csv` in each successfully published image folder,
plus `phenotypes_combined.csv` in the run's output root. There is one row per
segmentation mask region, not an image mean, biological organ guarantee or
manual ROI. Single-image explicit Phenotype tables and manual ROI CSV export
remain their existing separate workflows.

`app/batch_phenotypes.py` centralizes row generation using the existing
`phenotype_measurements.measure_record` engine. The live phenotype panel now
delegates to that same row builder, avoiding divergent CSV/table values.
Numeric trait definitions and method version 2.0 are unchanged. Run-start
measurement flags and **applied** per-image/folder scales are snapshotted on
the Tk thread. Later control changes do not silently mix measurement groups
or calibration choices within a run. Saved calibration is still not applied
automatically when loading portable masks.

Per-image CSVs have original/logical source names, source paths, the actual
`image_folder`, source `segment_idx`, filename `segment_id` / matching
`Segment`, local `mask_png` / `mask_crop_png` / `crop_png`, model provenance,
measurement version, applied scale, selected traits and QC/error fields.
Resolve file links from a combined table as:

```text
batch_output_root / image_folder / mask_png
```

The pair `(image_folder, segment_id)` identifies a region within the run,
even when two original extensions share a source stem. These remain mask-row
identifiers, not longitudinal biological IDs. Absolute source paths are
informational; local artifact links stay portable when the root is moved.

The image CSV is written **inside the image package staging directory** before
publication. A failed CSV write therefore does not expose a misleading partial
image export. Mask/RGB arrays are not changed. Individual measurement errors
are different from file errors: their identifiable row is retained with
`qc_flags=measurement_error`, a message, and unavailable traits left blank,
rather than inventing zero values or dropping a mask from the table.

Images with zero detections get header-only image CSVs. A fully empty or
all-failed batch still has a header-only combined file; the index distinguishes
successful zero-detection images from failed paths. The combined table uses
only published image CSVs, never stale cached predictions. Rows include QC
errors if present, so its row count equals exported mask rows, not necessarily
usable biological measurements.

At completion, the combiner unions headers and streams the existing image
tables into an atomic replacement file. It does not keep all phenotype rows
for the entire folder in RAM. Calibrated and uncalibrated images may have
different physical-unit columns: unavailable mm/mm^2 entries are blank, not
zero, while raw pixel measurements remain. Empty image headers guarantee a
readable table even with no regions. This is concatenation, not numerical
aggregation or averaging across images.

`batch_results.json` now records per-image CSV paths/counts/applied scale and
measurement error counts, plus a `phenotypes` block with combined path/count,
captured measurement flags and explicit combined-write errors. The completion
dialog reports these outputs and QC errors. A combined-write failure leaves
already published image tables intact and records the failure without
claiming a completed combined export. A root containing an existing combined
report, even without an index, gets a fresh batch_export child for explicit
cached re-export rather than silently overwriting that report.

No new dependencies, model training, staging, commits, or pushes. Verification
passed **178 tests** in the complete suite, including 16 new tests for
per-image/combined numerical equivalence, portable filename
joins, same-stem collisions, mixed calibration and blank mm values, empty
detections, measurement error rows, run-start snapshots, stale failure cache
exclusion, atomic rollback, combined-write errors, cached re-export and
existing-report preservation. Existing custom/YOLO folder tests also assert
that the new CSV artifacts are generated. Inference is mocked; actual CSV,
PNG and index files are written and read in temporary folders.

## Automatic Annotated-Image Follow-Up

Segment folder and cached Batch results now generate
`<source stem>_annotated.png` inside every successfully exported image folder.
This reuses the existing measurement annotation renderer, not a screenshot,
enhanced inference input, crop preview, or new model. The original RGB analysis
canvas and binary masks remain untouched; the presentation PNG is a separate
file and is never substituted for the bundle's raw `.image.png` reference.

The report draws all exported mask outlines (including holes/components),
straight PCA length and width axes, area, orientation, region IDs, estimated
geometry and ambiguous-orientation cues. Geometry and calibration match the
phenotype engine; the annotation still shows these four geometric traits when
their CSV groups are disabled. CSV columns remain controlled by the run-start
measurement flags. Region 000 corresponds to mask row 0 / filename `_0001`.

Automatic batch reports ignore canvas overlay visibility and the current
Selected regions scope: all exported regions in each image are included.
The **Labels / Show labels** Boolean is snapshotted once at run start, for
SAM2, custom and YOLO alike. Labels on produces a native-resolution source at
top left with a readable right-hand legend/measurement rail. The report canvas
can grow in width/height; it is not an analysis RGB/mask pair. Labels off
produces source-sized outlines/axes with no text or side rail. Physical units
use the same snapshotted per-image factor as the CSV (otherwise px/px^2).

Zero detections still generate an image; its legend says No regions detected
when labels are on. With labels off it is an unaltered source copy. CSV
measurement-error regions keep their outlines/axes but replace numeric cards
with an explicit QC warning when labels are visible. If geometry itself
cannot be rendered, the report error is recorded rather than guessed.

Reports are attempted inside each image's private staging directory. An
annotation-only failure is **nonfatal**: its partial PNG is removed, while
valid masks, image references and phenotype CSVs are retained. The complete
core package and error metadata are then published. If even the core files or
bundle metadata cannot be written, normal image-export failure handling still
applies. Successful inference is never replaced by stale cached annotations.

Portable image bundles record `annotated_png`, `annotation_error`, label
visibility, scope, scale, dimensions on success, and CSV-QC error region IDs.
The batch index records per-image relative report paths/errors and an
`annotated_images` block with saved/error counts and captured label/scope
settings. Completion messages report missing images and preserve the separate
CSV/combined-table statuses. Existing report folders are never overwritten;
logical source stems survive portable reload and cached re-export.

The 100-million-pixel source/report limit is enforced to avoid oversized
presentation canvases. A large legend can hit the report limit even when the
raw image is smaller; disabling Labels before cached re-export can reduce its
size. This does not change the masks, trait values or inference results.

No new dependencies, staging, commits, or pushes. Fourteen added tests cover
actual PNG generation, canonical/CSV scale agreement, original RGB integrity,
label on/off dimensions and snapshots, sparse indices, empty detections,
QC cards, nonfatal PNG write/partial-file failures, portable re-export naming,
all-region scope despite canvas selection, and stale inference failures.
Existing custom/YOLO folder tests also check report creation. A synthetic
per-image package/report was rendered and visually inspected; this is not a
native-app screenshot or biological/model accuracy validation. Model inference
in these tests is mocked; PNG/CSV/bundle/index files are real temporary files.
The complete regression suite passed **192 tests**; `git diff --check` passed.

## Progress, Safe Stop and Resume

### Saved Checkpoint (2026-11-30)

Added `batch_inference.py` and `batch_resume.py`; replaced the old blocking
folder loop with one scheduler in `folder_exports.py`. SAM2, Custom, and YOLO
remain independent backends, using captured settings/model references rather
than reading Tk variables from worker threads. No new runtime dependencies,
training, model downloads, staging, commits, or pushes.

### How To Use It

1. Open the original input folder, load the desired model, and check settings.
2. Choose **Export > Segment folder**, select an output root, and confirm.
3. The progress window first verifies saved results, then processes outstanding
   images. It reports done/total plus new, reused, repaired, and failed counts.
   Done includes failed attempts; those errors remain visible in the summary
   and are retried on a future run. Verification reads and hashes saved files;
   for large folders/models it can take time even when no inference is needed.
4. **Stop after current image** finishes the active call and publishes that
   image's files, then writes the final checkpoint and combined CSV. No next
   image is started. An active CPU/GPU model call is not forcibly interrupted.
   Closing the progress window requests the same safe stop. Closing the main
   window asks to stop/save first, then exits when saving is finished.
5. Restart **Segment folder** with the original sources and the **same output
   root**. Do not choose one image's child folder or the copied RGB references
   from Load batch results as training/input sources. Verified completed images,
   including zero-detection images, do not run through the model again.

Settings, measurement flags, applied per-image scales, and label visibility
are captured once at start. The progress window is modal while inference and
export run in a background worker; settings changes do not affect an active run.

### What Is Saved and Verified

Each package is staged privately and published only when its core files save.
The bundle includes a versioned `resume` proof with the canonical source path,
SHA-256 of source bytes, inference/export fingerprints, and an artifact size/
checksum inventory. The JSON bundle is the completion marker, not mere folder
existence. Hidden `.mask-export-*` staging folders are never treated as complete.

The inference fingerprint includes backend, actual loaded model identity,
effective rotation, preprocessing/filter/backend options, and implementation
hashes. SAM2/custom identity hashes loaded tensor weights. YOLO hashes the
trusted checkpoint bytes at load, avoiding false invalidation when Ultralytics
fuses layers on its first prediction. Reopening the same checkpoints can resume
across app sessions. Unsupported third-party model objects without weights
receive session-only identities; they cannot be verified across restarts.
Source relocation or a changed inference fingerprint conservatively requires
segmentation again. Code changes can also invalidate compatibility.

- All core masks/reference RGB and derived artifacts valid, compatible settings:
  **reused**, no segmentation or duplicate image directory.
- Core masks/reference valid, but report/CSV/crop missing or corrupt, or only
  padding, visual export cleanup, calibration, measurement flags, or report
  labels changed: **repaired**, measurements/exports regenerated without model
  inference. A new numbered image folder preserves the older output.
- Source bytes, model, inference options/code changed, or full masks/reference
  damaged: **new inference**, published in a new numbered image folder. An
  unrelated existing folder is never sufficient proof to skip an image.
- Older bundles without proofs: explicit **default-No** confirmation is needed
  to reuse masks. Only approve if you know the model/settings were appropriate;
  the saved reference pixels must still match the current rotated input. This
  manual adoption is recorded in the new proof, not claimed as verified history.

Every successful per-image package contains masks, its phenotype CSV, and an
annotated PNG (or explicit nonfatal annotation-error metadata). The batch index
is atomically checkpointed after each completed/reused/repaired/failed image.
Pending sources remain distinct from failures. Missing per-image completion
data is never replaced with stale cached masks. Source changes detected during
processing are rejected rather than sealed as valid results.

The combined CSV is streamed/rebuilt at completion or safe stop using just the
current run's successfully saved/reused images. It does not append duplicates
and excludes incompatible older numbered folders. While active, the index
marks `combined_pending`; an existing combined CSV may describe the previous
run until finalization. Per-image tables remain available throughout. Before a
new run writes its index/table, the previous versions are copied to numbered
`*.previous_001.*` backups. Old image folders are not edited or deleted.

### Interrupted Runs and Output Locks

After an abrupt exit, resume scans sealed image packages even if the last batch
checkpoint was not written. It verifies saved artifacts before skipping them.
An interruption during an image can require that image again; earlier published
packages remain usable. A safe Stop does not intentionally leave a partial
published image folder. No software promise can protect against underlying
disk/filesystem loss or forced termination mid-write.

Each active run holds `.segment-folder.lock` with its PID/host so another app
cannot write the same root concurrently. Dead same-host PIDs are recovered
automatically. Live, other-host, or unreadable locks are refused; investigate
the other process before manually removing a lock. Checkpoint/finalization
errors stop processing and report that image directories already saved remain
intact. Load batch results respects a valid empty index rather than displaying
unrelated historical image directories as this run's results.

### Verification

New tests use real Tk progress/Stop actions, temporary PNG/CSV/JSON files, and
mocked inference. They cover responsiveness during a blocked model call,
finish-current-image stop, per-image checkpoints before the next image finishes,
same-root resume and nonduplicated combined tables, source/settings/weights
changes, corrupt core vs derived artifacts, export-only repairs, zero masks,
orphaned sealed packages, legacy adoption/refusal, early Stop, output locks,
path traversal rejection, and all three independent backends. This does not
claim training runs, real GPU cancellation, or model accuracy validation.

Complete regression suite: **220 passing tests**, including 28 new stop/resume/
integrity regressions. `git diff --check` passes. The original folder, phenotype,
annotation, independent backend, scale, ROI, and workspace tests remain enabled.

## Live Completed-Image Previews

### Saved Checkpoint (2026-11-30)

Added `folder_preview.py` and connected it to the shared folder scheduler for
SAM2, Custom, and YOLO. The resizable progress window now contains a read-only
report canvas, latest source/region-count/result-status heading, zoom controls,
scrollbars, and Fit. The Stop/Close button remains accessible at the bottom.
No dependencies, model downloads/training, staging, commits, or pushes.

Every newly saved, verified reused, or repaired result loads its **published**
`annotated_png` in the worker. The report is thumbnailed to at most 1600 x 1200
pixels before delivery to Tk; only the latest thumbnail/PhotoImage is retained
by the viewer. A PNG decoder can still temporarily need the full image while
reading it; the bound applies to the retained preview, not decoder memory.
Rendering and PhotoImage creation take place on Tk's thread. Zoomed display
dimensions are capped at 2400 x 1800, with resize redraws debounced. Destroying
the window cancels pending redraws and releases its PhotoImage and Tk variables
on the GUI thread, avoiding worker-side Tk resource finalization.

The viewer displays exactly the saved annotation report, not recomputed or
rescaled trait values: gold mask contours, green PCA length and blue width
axes, and the existing legend with length, width, area and orientation. All
exported regions are included, even if only some are selected on the editing
canvas. Run-start Labels and per-image calibration match the exported PNG.
Uncalibrated values remain pixels; physical units require a valid applied
scale. Zero detections show an explicit zero-region heading and the saved
empty report (with its No regions detected legend when Labels is enabled).
Inferred/estimated geometry and QC warnings remain as recorded in the report.

Each successful image package and its batch checkpoint are saved before the
preview is displayed and before the next source starts. While the next image
is processing, the title identifies the last completed source separately from
the current processing phase. Fit/zoom are presentation-only; each newly
displayed result resets the view to Fit. Fast results advance automatically in
Live mode without a per-image confirmation or pause. Previous/Next now pins
an earlier result for review, as described in the follow-up below. The selected
preview remains visible on stop/completion; saved reports also remain available
from their image folders.

No main-canvas image/mask selection or measurement-overlay switch is changed.
No inference is added on resume; reused reports are read directly from disk.
No extra preview files are saved, no manifests/proofs are altered, and the
saved full-resolution PNG, binary masks, RGB reference, and CSV values remain
unchanged. This preview-only change does not invalidate existing resume keys.

In Live mode, an inference/export failure clears the previous preview and names
the failed source; pinned review is not interrupted. Old artwork is never
presented as a failed result. A missing,
unreadable, or unrenderable preview is shown as unavailable, not as an empty
segmentation. Preview-only problems do not mark a saved package failed or stop
the run. An earlier annotation-export error remains distinct: masks/CSVs can
still be saved successfully even when there is no report to preview.

### Verification

Twelve new regressions cover bounded/read-only thumbnails, real saved-report
pixels and calibration, every new/reused/repaired source being presented,
display before the next blocked inference finishes, off-thread report I/O,
unchanged editing state, zero regions and Labels-off behavior, nonfatal preview
and annotation errors, stale-preview clearing, zoom bounds, small-window Stop
access, and redraw/image-resource cleanup. Tk commands and PNG/CSV/JSON files
are real; model inference is mocked. No biological or GPU accuracy claim.

Complete suite: **232 tests passed**, including all earlier stop/resume and
backend regressions. `git diff --check` passed. Nothing was staged or committed.

## Previous/Next Review During Segmentation

### Saved Checkpoint

Added Previous, Next, Live / Latest, and a position/mode indicator to the
progress-window report viewer. The shared scheduler registers every saved,
reused, or repaired result after publication/checkpointing. Failed attempts
have explicit history error cards, not stale masks. Entries follow the order
they are registered, which can put reused images before new inference during
resume verification. History belongs to this progress-window run, not a new
persistent biological/image tracking index.

### Navigation Behavior

1. The viewer starts in **Live** mode and follows completed results.
2. **Previous / Next** switches to **Reviewing** and pins your selection. New
   successes or failures increase the history count without replacing the
   image, zoom, or pan you are inspecting. Segmentation and saving continue.
3. Next at the newest result stays pinned. **Live / Latest** explicitly jumps
   to the newest available entry and follows future completions again.
4. Previous/Next disable at the ends. Before any result is registered, all
   history buttons are disabled. Navigation to a different entry resets Fit;
   returning to a failed attempt clears the image and displays its own error.
5. Browsing still works after safe Stop or completion. Closing the progress
   window discards only its in-memory history; saved reports remain intact.
   A new folder run/resume builds a new history from that run's results.

### Independent, Bounded Reads

Older entries keep only root/report paths, source names, status/count metadata,
and error text, not image/mask arrays. Navigation reads an annotated PNG using
a separate daemon reader from the folder inference/export worker. The reader
has one active read, one replaceable pending request, and at most one queued
thumbnail result. Rapid clicking coalesces pending requests rather than
starting unbounded threads or decoding every skipped image. Retained thumbnail
and zoom limits from the live preview still apply; decoding can temporarily
require the original report's full image memory.

Selection tokens ensure a slow response for an earlier click cannot overwrite
the current selection or a newer Live result. Tk polls the reader queue and
creates PhotoImages only on the GUI thread. Report read errors show a clearly
named unavailable card; Previous/Next can still load other entries. Reading a
history report never re-runs a model or modifies masks, CSVs, annotations,
completion proofs, scales, labels, or the editing canvas.

Stop/finalization do not wait for the history reader. On viewer destruction,
poll/redraw callbacks are cancelled, pending requests/history are cleared,
late read responses are discarded, and Tk resources are released on the GUI
thread. An active file read can finish in the background without touching Tk.
No new dependencies or output schema/fingerprint changes. No commits/pushes.

### Verification

Added regression checks for real Tk navigation during blocked inference,
selection/zoom retention as new results finish, explicit Live return and future
following, empty/single-result/end boundaries, error cards without review jumps,
missing reports, reuse/repair history reset, metadata-only entries, coalesced
requests, stale-result rejection, read failures, closing during a read, and
safe Stop/save while a history read is blocked. Inference is mocked; report,
mask, CSV and checkpoint files and Tk interactions are real temporary outputs.

Complete suite: **245 tests passed**, including 13 new reader/history/navigation
regressions and all earlier stop/resume, live-preview, and independent-backend
checks. `git diff --check` passed. Nothing was staged, committed, or pushed.

## Completed-Image Dropdown

### Saved Checkpoint

Added a read-only **Completed images** dropdown to the folder preview, alongside
the existing history controls. It is disabled before the first result and
appends entries as saved, reused, or repaired images finish. Failed attempts
are included as explicitly marked error-card entries, consistent with history.
Labels show a stable completion ordinal, filename, status and region count.
Equal filenames from different directories remain distinct numbered choices;
selection uses the history index rather than parsing or matching names.

Choosing an entry invokes the same asynchronous history loader as Previous/
Next, switches to Reviewing, and resets Fit for that newly chosen image. New
completions update the available choices without changing a pinned selection,
image, zoom, or pan. Choosing the newest entry still pins it; **Live / Latest**
is the explicit way to resume following future completions. Programmatic
selection updates from Previous/Next/Live or incoming Live results do not
trigger a second jump or accidentally disable Live mode.

The selected entry remains usable after Stop/completion. A new run resets
the list along with history. Dropdown navigation retains stale-read rejection,
bounded/coalesced background reads, and explicit unavailable/error cards.
There is no new inference, image/mask cache, output file, dependency, or
fingerprint/schema change. Stop/resume and the editing canvas are unaffected.
No staging, commits, or pushes.

### Verification

New real-Tk regressions cover empty/first-result state, direct jumps during
blocked inference, pinned selection/zoom as choices append, synchronization
with Previous/Next/Live, equal source basenames mapping to the correct reports,
reused/repaired/failed entries and new-run reset, rapid selection with stale
reads, and missing-report recovery. Saved PNG/checkpoint/CSV files are real
temporary outputs; inference is mocked.

Seven new dropdown tests passed; the full suite passed **252 tests on recheck**.
The first full native-GUI run encountered window mapping/destruction failures
in existing stop/phenotype tests. The isolated phenotype checks and full rerun
passed without disabling or changing those tests. `git diff --check` passed.
No staging, commits, or pushes.

## Filename Search

The progress preview now has **Search** beside Completed images and a **Clear**
button. Matching is case-insensitive substring search on source filenames only,
not result status, region counts, or ordinals; surrounding search whitespace is
ignored. A blank query restores all history choices. Labels retain their full
history ordinals, and an explicit filtered-index map selects the right entry.

Search changes never load an image, reset zoom/pan, pin review, or disable Live.
The current preview can therefore be outside the filter; the dropdown clearly
says so instead of silently selecting the first match. No matching filenames
disables the dropdown while Search/Clear stay usable. New completions are
filtered by the current query and append without interrupting pinned review.
Previous/Next/Live still navigate all history. Choosing a matching entry uses
the existing independent asynchronous reader and pins review as before.

Three focused real-Tk examples passed with mocked inference: mixed-case
substring/clear preserving preview and zoom, a one-item filtered list mapping
to the third history image, and an initially empty filter receiving a matching
completion during the batch. These also check filename-only matching, no-match
feedback, global history navigation, and Clear. No full-suite rerun for this
follow-up; prior suite totals are historical. No output/schema/resume changes.

The user has now authorized a local app/docs/tests/dependencies checkpoint
commit as `nirwan1265 <tandukar.nirwan@gmail.com>`, superseding earlier "no
commits" requests. Staged file blobs must be below 25,000,000 bytes. Large local
checkpoints/TIFFs/Keynote assets are ignored; tracked caches/OS metadata leave
the index only, with local files preserved. Unrelated research files stay out.
No remote push or history rewrite is authorized/performed.
