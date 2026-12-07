# Short Video Tutorials

## Still-Image Walkthroughs

The front-page README now uses still-image guides:

- [Workspace overview](images/workspace-guide.png)
- [Segment: parameters and an individual kernel](images/segment-guide.png)
- [Custom model: collect tip targets, train and inspect predictions](images/custom-model-guide.png)
- [Complete a leaf: region selection, shape fitting and preview](images/leaf-completion-guide.png)

The scripts below remain available as planning notes for possible future videos.

Production draft, 2026-12-07. The annotated overview is saved below. Video
recordings are not available yet: the desktop capture service still fails to
start, including after a Codex restart. No demonstration footage has been
generated or published.

![Plant Segmenter workspace overview](images/workspace-guide.png)

This is an AI-assisted annotation of the supplied app screenshot, not a
pixel-exact reference for small interface text. Consult the live app for exact
labels. The screenshot shows no image or model loaded; the segmentation video
will instead start with the bundle already loaded.

## Format

- Use real app recordings, not simulated interfaces or generated footage.
- Start with the bundle already loaded; do not include model-loading steps.
- One task per clip, 60-90 seconds maximum, with short on-screen captions.
- Record only the app window; hide personal paths, unrelated windows and notifications.
- Use an image that can be redistributed publicly and export to a demo-only folder.
- Keep a sharp master, then export H.264 MP4 at 1280x720 or higher if labels
  become unreadable. Zoom into controls rather than shrinking the whole desktop.
- Target less than 10 MB per published clip and always less than the project's
  25 MB repository-file limit. Check actual size after encoding.
- Silent captions are sufficient for the first edition; narration is optional.

## Workspace Tour Image

Capture the actual Segmentation workspace with a leaf image and reviewed masks.
Add numbered callouts outside important image regions, with a matching legend:

| Callout | Location | Description |
| --- | --- | --- |
| 1 | Top action bar | Open an image or folder, then segment |
| 2 | Workflow tabs | Segmentation, Model training, Leaf completion, Leaf unfolding |
| 3 | Left: Setup | Select a segmentation backend and its settings |
| 4 | Left: Adjust | Tune image appearance before segmentation |
| 5 | Center canvas | Inspect the image, segmentation and overlays |
| 6 | Right: Regions | Review and select masks |
| 7 | Right: Color filter | Refine foreground using color controls |
| 8 | Left: Export | Save selected results and access batch tools |

This map is based on the current source layout. Verify each pointer against the
captured screenshot before publishing. It is not itself a screenshot.

## 1. Segment Your First Leaf Image

Target duration: 70 seconds. Start with SAM2 ready and no modal dialogs open.

| Time | Action | Caption |
| --- | --- | --- |
| 0-5s | Show the leaf image and title | Segment leaves in a few steps |
| 5-15s | Open a public example image | Open your image |
| 15-25s | Point out Setup without loading the bundle | SAM2 is already loaded |
| 25-40s | Click Segment; trim long waits with a visible cut | Run segmentation |
| 40-55s | Select a leaf in Regions; zoom to inspect its boundary | Review the masks before saving |
| 55-65s | Use Export to save the selected result | Save selected results |
| 65-70s | Show the actual exported image and mask | Image and mask ready for analysis |

Do not imply every leaf is correctly separated. Use a successful, reproducible
example and show corrections in a separate tutorial if needed.

## 2. Adjust the Image

Target duration: 60 seconds. Use the same image for an easy comparison.

| Time | Action | Caption |
| --- | --- | --- |
| 0-8s | Show the starting image | Improve visibility before segmentation |
| 8-18s | Open Adjust | Find image adjustments here |
| 18-35s | Demonstrate small brightness, contrast and gamma changes | Make gentle adjustments |
| 35-45s | Demonstrate sharpening if it visibly helps | Inspect fine boundaries |
| 45-55s | Compare with the original appearance | Check that detail is preserved |
| 55-60s | Return to the preferred settings | Appearance changes are not a guarantee of accuracy |

Check the active enhancement pipeline: do not film sliders that have no effect
under the selected mode. Avoid changing calibration or geometry in this clip.

## 3. Preview Leaf Shape Completion

Target duration: 80 seconds. Use one incomplete leaf mask with enough margin.

| Time | Action | Caption |
| --- | --- | --- |
| 0-10s | Select the incomplete mask | Select a mask to complete |
| 10-20s | Open Leaf completion | Explore shape-based completion |
| 20-35s | Pick a suitable shape in Shape Gallery | Choose a shape prior |
| 35-50s | Click Preview; show Original Mask and Completed Mask | Inspect the proposed addition |
| 50-65s | Adjust size, position or rotation as needed | Refine the fit |
| 65-75s | Click Update Mask only after review | Apply the reviewed result |
| 75-80s | Show the resulting boundary | Estimated geometry, not observed tissue |

This clip demonstrates geometric shape fitting, not a trained model recovering
the true hidden anatomy. Verify that original mask pixels are retained. Do not
present reconstructed measurements as observed measurements.

## Hosting and Publication

Recommended: keep the annotated PNG and small thumbnails in the repository,
then link each thumbnail to a YouTube video or a GitHub-hosted video attachment.
This avoids adding large recording masters to Git history. YouTube publication
and public uploads require a separate review; nothing is uploaded automatically.

GitHub supports MP4, MOV and WebM attachments and recommends H.264. Its documented
video attachment limit is 10 MB for free-plan repositories and 100 MB for paid
plans, subject to uploader eligibility. These are attachment limits, not the
project's repository-file rule. See [GitHub's attachment documentation](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files).

Do not assume a relative MP4 link plays inline in the README. Test the finished
README on GitHub. Add real links only after clips are recorded and reviewed.

## Publication Checklist

- Verify every shown action works with the current app version.
- Confirm text is readable at normal playback size, including captions.
- Watch each exported MP4 from beginning to end and check duration and file size.
- Ensure the screenshot callouts match the captured interface.
- Exclude private data, personal paths, weights and environment files.
- Keep original observations distinct from estimated/completed geometry.
- Review the finished media before uploading or committing.
