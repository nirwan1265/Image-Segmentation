# Phenotyping Workspace Redesign

## Scope

Requested: a professional, image-editor-style interface for presenting and
using the phenotyping app. No commits or pushes. Preserve existing model,
segmentation, mask, and export behavior unless a UI fix is explicitly noted.

Current application: `app/plant_segmenter.py`. The root-level launcher is
the older implementation and is not being redesigned.

## Checkpoints

1. **Foundation (saved):** neutral graphite palette, restrained botanical
   accent, readable typography, consistent inputs/buttons, reusable workspace
   components. Inspect and preserve pre-existing uncommitted work.
2. **Workspace (saved):** persistent top actions; dedicated Segmentation, Training,
   Completion, and Unfolding pages; scrollable settings; image-centered layout
   with a region inspector instead of three vertically competing panels.
3. **Interaction polish (saved):** helpful empty states, image/zoom information,
   region selection summary, labelled editing tools, accessible workflow hints.
4. **Verification and documentation (saved):** GUI construction/callback checks,
   representative image/mask interactions, smaller-window layout checks,
   README and handoff notes. Record precisely what could not be tested.

Each checkpoint is saved directly to disk; Git commits are deliberately not
used as checkpoints. This file is the resumption point for another session.

## Design Direction

- Graphite chrome, quiet surfaces, mint/teal primary action; no purple cast.
- The scientific image is the focus, not a wall of parameters.
- Plain-language labels alongside controls; no reliance on emoji-only tools.
- Native Tkinter/ttk implementation, without adding a web app or dependencies.
- Reuse the existing callbacks and model backends.

## Baseline Findings

- The old screen permanently splits height between the image and training.
- Preview, regions, and color filtering compete in a second vertical splitter.
- All model/input/enhancement/measurement/export controls share one long list.
- The system `python3` in this checkout lacks NumPy; the existing
  `/opt/anaconda3/bin/python` has the app's GUI dependencies and Tk 8.6.
- Native desktop inspection through the computer-use service was unavailable
  at the beginning of this session. Programmatic Tk tests remain available.

## Handoff

### Saved Checkpoint: Layout and Theme

- `app/app_visuals.py`: graphite/teal visual tokens, font selection, consistent
  ttk controls and states. No external theme/font downloads.
- `app/workspace_ui.py`: separate workspace shell, scroll regions, wrapping
  control rows, document metadata, empty state, focus mode, and region summary.
- `app/gui_app.py`: reuses existing scientific callbacks inside the new layout.
  Dedicated workflow pages replace the permanent bottom training panel.
- First construction check: all four workspaces created with no callback
  errors. At 1448 x 875, canvas measured 742 x 544 before focus mode.
- Pre-redesign source backup is in
  `/tmp/plant-segmenter-ui-baseline.iTqkUb` (temporary local backup, not a
  durable archive). The user changes present at session start remain intact.
- This checkpoint was followed by the interaction and verification work below.

### Saved Checkpoint: Interaction and Responsive Controls

- Plain-language region edit/refine/combine/duplicate/delete/clear controls.
- Pixel area, bounds, and origin for a selected mask; explicit summed-area
  warning for overlapping multiple selections.
- Original/all-region views, dimensions, zoom readout, helpful empty state,
  focus-canvas toggle, and a quick guide (F1). Ctrl+1/2/3/4 switches workspaces.
- Setup/Adjust/Export panels use wrapping control rows. The color-filter
  controls also wrap; selected-color chips stack instead of clipping sideways.
- Advanced enhancement and inference/cleanup settings are collapsible.
  Collapsing does not disable an active setting or reset its value.
- Listbox selections persist across workspace changes (`exportselection=False`).
- Two overlapping custom-training controls were separated. The threshold
  spinbox now supports the existing 0.99 default.
- Tooltip bindings no longer replace pre-existing widget event handlers.
- Transparency previews use real square checkerboards rather than diagonal
  bands. Completion/unfolding previews fit and center in their actual canvas
  sizes; completion drag coordinates use the matching display scale.
- Small launch-wiring fixes: import `subprocess`, and resolve the custom
  trainer from the app's source directory. Model/training algorithms unchanged.

### Saved Checkpoint: Verification and Documentation

Command (existing local environment):

```bash
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m unittest discover -s tests -p 'test_workspace_ui.py' -v
```

- **15 checks passed**, using synthetic masks/images and mocked training.
- Includes all four workspace pages, document/zoom data, selected-region
  inspection, multi-selection warnings, selection persistence, geometric
  completion preview, delete/undo, non-mutating view changes, disclosure
  value preservation, focus/restore, wrapping controls, matching full/cropped
  mask and RGBA export dimensions, and trainer path.
- Window checks: 1448 x 875 gave a 742 x 544 canvas; 1080 x 720 gave
  a 520 x 389 canvas. Focus mode expanded canvas width to 1420 / 1052.
- A normal `app/plant_segmenter.py` launch was also exercised without
  supplying a checkpoint or running a training job.
- Root and app README files document the workspace and dated UI change log.

### Verification Limits / Next Review

- Native screenshot inspection was attempted twice, but the desktop
  computer-use service could not start. No screenshot-based visual QA is
  claimed. The user should review the rendered app before an interview.
- No model accuracy claim, GPU inference run, full training run, or new
  dependency installation was part of this UI pass.
- Tests ran on the available macOS/Tk/Conda setup, not Windows or Linux.
- Existing pre-session modifications and datasets were preserved. No commits,
  staging, or pushes were performed.

To continue: launch the modular app, visually review a real representative
image and export, then refine any platform-specific spacing. Do not replace
the scientific algorithms to address presentation-only issues.

Read this file, `README.md`, and the current working-tree diff before
continuing. Do not discard unrelated modified/untracked files. No user data,
trained weights, or datasets should be moved or deleted for this redesign.
