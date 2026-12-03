# Reviewed Root Training and Slurm GPU Jobs

**UI update, 2026-12-03:** this native-resolution trainer is general pixel
segmentation, not restricted to roots. Open **Model training**, choose **One
foreground mask per image**, then follow **Dataset & Label Review > Train >
Evaluate & Use**. The former **Roots / HPC** tab is now spread across those
steps. Legacy `root_*` modules, manifests, checkpoints and Slurm commands below
remain compatible. See [the general workflow](TRAINING_WORKFLOW.md). New GUI
runs default optional connectivity loss to 0; existing configs are not rewritten.

**Augmentation update, 2026-12-03:** Train has optional paired quarter-turns,
gentle zoom and experimental thickness variation, alongside selectable legacy
flips/brightness. These settings are exported in `root_train.json`, saved with
the run and checked on resume. They do not modify originals or validation/test
data. Old configs retain legacy behavior. See [options, preview and JSON](TRAINING_WORKFLOW.md#training-augmentation).

Added 2026-12-01. This is visible-root semantic segmentation, not root identity,
hidden-root reconstruction, or validated branch tracing. Existing SAM2, YOLO,
U-Net targets, leaf completion and unfolding remain independent.

## What Was Checked Locally

`~/Downloads/root_images` contains 5,118 image files (about 10.73 GiB):

| Collection | Images |
| --- | ---: |
| Soybean_RVC_RootCrowns | 2,777 |
| Wheat_RVC_RootCrowns | 1,753 |
| root_images_several_species/herbaceous | 318 |
| root_images_several_species/maize | 100 |
| root_images_several_species/trees | 70 |
| root_images_several_species/wheat | 100 |

All image headers were inventoried, 12 representatives visually inspected, and
three native 1024-pixel crops tested with a threshold proposal of 205. This was
not an accuracy benchmark. No separate pixel masks were found. Measurement
CSVs cover all 588 multi-species scans; maize has repeated feature rows, so do
not assume one CSV row per unique image. These software-generated measurements
are comparison references, not independent biological ground truth.

The scan metadata specifies 600 DPI for herbaceous/maize/wheat and 800 for trees.
Do not use crown PNG header DPI as camera calibration without verification.
The RhizoVision metadata also contains filtering settings. They are NOT copied
blindly: this workflow does not retain only the largest component, fill root
holes, remove small roots or invent hidden connections.

A real 48-image pilot has now been prepared locally in the ignored
`root_dataset/` folder: eight images from each collection, assigned to 31
training / 11 validation / 6 test images by conservative groups. All 48 labels
remain **unreviewed**. Original images were not changed, and no real-data
training has started. Open the existing workspace in the app to inspect them.

## 1. Prepare and Review in the Desktop App

Run the current local app environment as usual:

```bash
conda activate plant-segmenter
python app/plant_segmenter.py
```

Open **Model training > One foreground mask per image**. The **Separate masks
per object** workflow retains
its existing controls.

1. Choose `~/Downloads/root_images` as **Original images**.
2. Choose a NEW empty **Reviewed label workspace**, e.g.
   the default `root_dataset/` inside the repository. It is ignored by Git.
   Keep it outside the source folder. If a pilot already exists, use
   **Open existing labels** instead of preparing over it.
3. Start with 48 pilot images and threshold 205. **Prepare pilot labels**
   balances collections and prefers distinct filename groups. It preserves
   native image dimensions and does not copy or modify originals.
4. Open each row with **Review selected label**. Zoom/pan, toggle the overlay,
   paint **Add foreground** or **Erase**, or import an exactly same-size binary mask.
   Choose **Round** or **Square** brush shape. Radius is 1-1000 source pixels,
   independent of display zoom, and the cursor shows the brush footprint.
5. Inspect fine roots and debris, then check the acknowledgment and **Save and
   approve** (or **Approve + next**). Reject unsuitable images. There is
   deliberately no bulk-approve.
6. Review `manifest.json` grouping BEFORE training. Default groups are
   conservative guesses: crown accession-like prefix, maize plant prefix,
   tree letter prefix, scan filename prefix. They are not verified biological
   identifiers. Keep repeated plants, views and scans together, and edit group/
   split fields if necessary. Keep all members of one group in one split.
7. Approve representative images in **train**, **val** and **test**, then use
   **Verify reviewed splits**. Unreviewed/rejected labels are not trained on.

The manifest stores relative source/mask paths, dimensions and SHA-256 hashes
of reviewed image/mask files. Modified files require another review. Images
and masks are never silently resized to match. Original image paths can be
rebased on the server without invalidating content hashes.

Pixel masks teach root/background, not which roots join at a crossing. A
threshold proposal must not be treated as expert ground truth without review.

### Rectangle Erase and Optional Size Filtering

Added 2026-12-02; these controls operate only on the label being reviewed.

- **Erase rectangle:** select it, drag a box over unwanted pink background,
  then release to erase. Dragging shows a dashed box without modifying pixels;
  Escape cancels the box. The rectangle is clipped to the image at native pixel
  coordinates, so reverse dragging, zoom and pan do not change the target area.
- **Round / Square** brushes work for both Add root and Erase. Radius is in
  source pixels, not screen pixels. Invalid intermediate size input is ignored.
- **Keep connected regions >= (px area):** enter an integer area such as 50,
  then click **Preview size filter**. Eight-connected mask regions strictly
  below that threshold are marked amber. The threshold is inclusive for kept
  regions and is an area, NOT a root width or brush diameter. No filter is
  automatic; the default 50 does nothing until Preview and explicit Apply.
- **Apply filter** removes the marked regions; **Discard preview** keeps the
  mask unchanged. The preview reports component counts and total pixels being
  proposed for removal. Analysis runs in a worker with stale-result checks;
  changing the mask or area setting invalidates the old preview.
- **Undo edit** (Ctrl+Z / Command+Z) restores one brush stroke, rectangle,
  imported mask or applied filter. History uses bit-packed patches, bounded
  to 30 operations and 64 MiB. There is no redo. Closing without approval
  leaves the saved label unchanged.

Connected thin tips remain part of their larger region; disconnected fine
roots can be small and can be erased by this filter. Multiple large fragments
are all retained. A noisy border connected to a root will NOT be removed by a
small-component filter: use the rectangle or brush for that case. Crossings
can join components in 2D without establishing biological branching.

Inspect after each applied cleanup. Editing clears the review acknowledgment;
an active size analysis/preview must be finished and applied/discarded before
approval. No original pixels, labels in other images, training settings or
model weights are changed. Testing is deliberately limited to synthetic mask
geometry and the standalone review window: no full app suite, SAM2/YOLO
segmentation, GPU job, or model training is run for this change.
All 17 focused tests passed (8 geometry/history tests and 9 standalone review
tests). The rectangle and amber-preview layouts were visually checked, including
an 820 x 640 review window, with no Tk callback errors. Changes are saved
locally; this label-editor update has not been committed or pushed yet.

## 2. Configure a Pilot and Export a Job

Suggested FIRST run, not a claim of optimal hyperparameters:

| Setting | Initial value |
| --- | --- |
| Architecture | `unet_resnet34` |
| Steps | 1,000 |
| Native tile | 512 pixels |
| Batch | 2 |
| Learning rate | 0.0001 |
| Connectivity loss weight | 0.2 |
| Preview interval | 100 steps |
| Validation preview crops | 3 |

The root trainer uses a U-Net/ResNet34 with random initialization, BCE + Dice
and an approximate differentiable soft-clDice term. It does not silently
download ImageNet weights. `unet_small` is available for CPU smoke tests.
Foreground-biased crops retain background examples. Train images are augmented;
validation uses repeatable native-resolution crops without augmentation.
This loss encourages connectivity; it cannot guarantee correct biological
topology or resolve hidden crossings.

Default Slurm fields reproduce the user's allocation example:

```text
Server project: /share/maize/ntanduk/plantsegmenter
Conda prefix: /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu
Partition: gpu_partners
QOS: short_gpu
GRES: gpu:rtx_6000_pro:1
CPU tasks: 8 CPUs, one task
Memory: 96G
Wall time: 01:55:00
```

Use **Export Slurm job kit** and choose a new empty output directory. The app
requires reviewed labels in every split, verifies hashes, and generates
`root_train.json`, `train_roots.slurm`, setup/probe helpers and a transfer
checklist. Export does NOT SSH, install, transfer data, or submit a job.
Local GPU availability is irrelevant to export. The server config explicitly
uses `cuda:0`, meaning the first GPU visible in its Slurm allocation; do not
set a physical GPU ID or override Slurm's `CUDA_VISIBLE_DEVICES`.

The generated config expects the kit under `hpc_job/`, originals under
`root_images/`, reviewed labels under `root_dataset/`, and a run under
`root_runs/pilot/`, all inside the server project. Python callers can override
the individual remote paths via `root_hpc.export_job`.

## 3. Clone the Code and Transfer Your Data

### Missing the Pilot and Job Files After Cloning?

The initial source-only release did not contain the locally generated pilot
or job kit. As of 2026-12-02, an attributed, portable **unreviewed** starter is
published under `examples/root_pilot/` (48 derived mask PNGs, about 10 MB total;
each file under 1 MB). Original images and trained weights are not included.

If your original image collections are already under `root_images/`, run in
the activated root environment on the SERVER:

```bash
cd /share/maize/ntanduk/plantsegmenter
git pull --ff-only
python hpc/install_root_pilot.py
ls root_dataset/manifest.json hpc_job/root_train.json hpc_job/train_roots.slurm
```

This verifies the source images against proposal hashes, creates a working
manifest/masks under `root_dataset/`, and generates the job configuration and
Slurm script under `hpc_job/`. It rebases paths to this checkout and uses the
usrapps environment prefix. It refuses to overwrite either existing folder.
It does NOT approve masks, change environments or submit training. The trainer
still requires reviewed labels in every split. Published proposals are under
CC BY 4.0 with attribution in `examples/root_pilot/NOTICE.md`; they are not
expert masks or independently validated ground truth.

For a headless server, review the existing local pilot in the Mac app and copy
that working folder back, from your MAC terminal:

```bash
cd /Users/nirwantandukar/Documents/Github/Image-Segmentation
rsync -av root_dataset/ ntanduk@login.hpc.ncsu.edu:/share/maize/ntanduk/plantsegmenter/root_dataset/
```

Do not review/edit `examples/root_pilot/` itself. Working labels and job kits
stay ignored, so updating source code cannot overwrite your corrections.
The starter addition passed all 35 root-workflow tests, including source hash
validation, no-overwrite behavior and preservation of the review gate. Its
installation was also checked against all 48 real source images in a temporary
workspace; no real labels were approved and no server job was submitted.

### Fresh Installation and Other Data

The root/HPC code is published in the GitHub repository. It does NOT include
the root images, local reviewed labels, generated Slurm kits, Conda environment
or model checkpoints. Those remain ignored assets. **SAM2 and its bundle are
not required for root U-Net training or root inference.** Copy a SAM2 bundle
separately and install the optional SAM2 backend only if you also want SAM2
segmentation on the server.

Use an authenticated terminal and your site's MFA process; do not share
passwords, keys or one-time codes in the app/chat.

For a new installation, clone on the SERVER before copying data:

```bash
ssh ntanduk@login.hpc.ncsu.edu
mkdir -p /share/maize/ntanduk
git clone --depth 1 https://github.com/nirwan1265/Image-Segmentation.git /share/maize/ntanduk/plantsegmenter
cd /share/maize/ntanduk/plantsegmenter
```

The clone destination must be new or empty. If it already contains data but is
not a Git checkout, do not overwrite/delete it: clone into a fresh neighboring
directory first and arrange the data paths explicitly. For an existing clean
checkout at the correct location, use `git pull --ff-only` instead of cloning.

From the LOCAL repository root, transfer your data and app-exported job kit
(replace the local kit path with your actual choice):

```bash
HPC=ntanduk@login.hpc.ncsu.edu
REMOTE=/share/maize/ntanduk/plantsegmenter

rsync -av --progress "$HOME/Downloads/root_images/" "$HPC:$REMOTE/root_images/"
rsync -av root_dataset/ "$HPC:$REMOTE/root_dataset/"
rsync -av /LOCAL/PATH/TO/EXPORTED-KIT/ "$HPC:$REMOTE/hpc_job/"
```

For local code changes that have NOT been pushed yet, copying `app/`, `hpc/`
and `requirements-root-hpc.txt` via rsync is an alternative to updating Git.

These commands do not delete remote files (`--delete` is intentionally absent).
Use a separate new kit/run directory when keeping previous experiments; the
default job config path is `$REMOTE/hpc_job/root_train.json`. Finish the copy
before submission, and do not replace active job configs or labels mid-run.
The full original collection is about 10.7 GiB. Transfer via an approved campus
data-transfer node/Globus instead if required by HPC policy.

The initial read-only SSH probe from the development session reached the login
host but returned `Permission denied (keyboard-interactive)`. No server install
or training was performed by that probe. The steps below require your own
authenticated session.

## 4. Create a Separate Conda Environment

On the SERVER, after loading the site's Conda/Miniforge module if needed:

```bash
cd /share/maize/ntanduk/plantsegmenter
conda env create -p /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu \
  -f environment-root-hpc.yml
conda activate /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu
python -m pip check
```

The YAML is the direct Linux GPU setup: `-p` is the exact installation path,
`-f` the environment definition. If the prefix already exists, skip creation
and activate it. The older `hpc/setup_root_env.sh` remains an alternative and
refuses to overwrite an existing prefix. Neither approach updates base,
the existing `biodes-gpu` environment, SAM2, or YOLO. Installation requires
network access and available quota; run on the site's approved setup node.

The environment belongs under `/usr/local/usrapps/maize/ntanduk`, NOT in the
shared data directory. The app's **Server Conda prefix** field controls the
Python path in newly exported training jobs. The setup script accepts that
prefix as its second argument (or `PLANTSEG_ENV`); the GPU probe and training
jobs also honor `PLANTSEG_ENV` and an explicit `PLANTSEG_PY` Python override.
An arbitrary custom-prefix setup does not rewrite existing job kits: set the
same field when exporting, or provide the matching environment override.

If an older job kit still points to `$PROJECT/conda-env/bin/python`, regenerate
it in the updated app. Alternatively, submit it with an explicit override:

```bash
export PLANTSEG_PY=/usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu/bin/python
sbatch hpc_job/train_roots.slurm
```

No existing environment is moved or deleted. This location correction was
made on 2026-12-02 and verified by all 29 root-workflow tests, including a
mocked setup that checks the separate prefix without installing packages.

The YAML installs Python 3.11 and the matched PyTorch 2.11.0 / torchvision 0.26.0
CUDA 12.8 wheels, and `requirements-root-hpc.txt`. This uses headless OpenCV
to avoid a server dependency on OpenCV's Qt/GL windows. The app uses Tk/Pillow,
not OpenCV's window system. Model/encoder downloads are not required by root
training. The alternative shell installer also includes Tk and writes a package
freeze to the project; the headless YAML does not need Tk or a display server.

The server's NVIDIA driver still must support the chosen CUDA wheels and GPU.
Loading a CUDA module is not proof of PyTorch GPU compatibility. See the
[official matched versions](https://pytorch.org/get-started/previous-versions/).

The core desktop app is installed, but SAM2/YOLO/OCR packages and weights are
not installed by this root-only setup. They are unnecessary for root training.
For an actual desktop session, use Open OnDemand/VNC if offered by the site,
or supported X forwarding. Tk cannot open a window inside a headless batch job:

```bash
python app/plant_segmenter.py
```

The recommended arrangement is the GUI on your Mac and headless GPU training
on the server. No X display is required by `root_trainer.py`.

## 5. Check the GPU, Then Submit

From the SERVER project directory:

```bash
mkdir -p logs
sinfo -p gpu_partners -o '%P %a %l %D %G'
sbatch hpc/check_root_gpu.slurm
squeue -u ntanduk
```

Inspect `logs/root_gpu_check_JOBID.out` and `.err`. The probe runs real CUDA
convolution/backprop, torchvision CUDA NMS, and root U-Net forward/backward;
it reports GPU name, VRAM and package versions. `cuda.is_available()` alone
is not considered a passing check. If the partition/QOS/GRES differ, adjust
the app fields and probe script based on your site's available resources.

After the GPU probe passes AND labels are reviewed:

```bash
sbatch hpc_job/train_roots.slurm
squeue -u ntanduk
tail -f logs/root_JOBID.out
```

Do not run training on the login node. The generated job also checks the GPU
and reviewed-label hashes before training. It uses `srun` and requests USR1
120 seconds before timeout so the trainer can finish a step and save. Slurm
may signal earlier than the exact requested second; an abrupt node failure or
forced kill still cannot guarantee a final save. See [Slurm signal semantics](https://slurm.schedmd.com/sbatch.html).

## 6. Results, Stop, Resume and App Prediction

The run directory contains:

- `config.json` and `dataset_snapshot.json`: settings and label provenance.
- `status.json`: state, step, loss, split counts and validation scope.
- `metrics.csv`: fixed-validation-crop IoU/Dice at preview intervals.
- `preview.png`: input, reviewed label and prediction for fixed validation crops.
- `best.pth`: highest validation-crop IoU checkpoint (after the first preview).
- `last.pth`: periodic/latest checkpoint with optimizer/scaler and RNG state.

Previews and metrics are not full-image measurement validation. Test images
are checked for label integrity but never used for fitting, previews or best
checkpoint selection. A separate held-out test evaluation is future work.

Stop a local run with the app's **Stop local root training**. For a server run:

```bash
scancel JOBID
```

The trainer catches TERM/INT/USR1, finishes its current step and saves last.pth
when the scheduler's grace period permits. It also checks `stop.requested` in
its run folder between steps. No automatic requeue or resubmission occurs.

Resume the SAME remote run by setting `"resume": true` in its job config,
retaining model/tile/batch/seed/loss/learning-rate settings and reviewed labels,
and raising `steps` above the saved step if necessary. Remove any intentional
`stop.requested` file before restarting. Resubmit the job. Dataset/contract
changes fail closed instead of silently continuing a different experiment.
For a new experiment choose a new run directory; nonempty runs are protected.

Copy results back from the LOCAL terminal (replace your chosen local run path):

```bash
mkdir -p root_runs/pilot
rsync -av --progress ntanduk@login.hpc.ncsu.edu:/share/maize/ntanduk/plantsegmenter/root_runs/pilot/ \
  root_runs/pilot/
```

In **Train**, select that run folder; in **Evaluate & Use**, refresh the
returned run / validation preview.
Remote progress is visible after syncing; there is no automatic SSH streaming.
Local root training refreshes the preview automatically. Pick `best.pth` (or
`last.pth`) and **Predict current image** to apply overlapping native-resolution
inference to the image open in Segmentation. No leaf color filters are applied;
all disconnected fragments stay in one semantic root layer. Region replacement
requires confirmation and supports Undo; stale results are discarded if the
image or masks changed. Generic app phenotype tools still do NOT become
validated root length/diameter/branch measurements by loading this model.

## Implementation / Verification

- `app/root_dataset.py`: balanced pilot proposals, grouping/splits, review/hash gate.
- `app/root_model.py`: independent architecture, loss and tiled inference.
- `app/root_trainer.py`: headless training, fixed validation previews, checkpoints/resume.
- `app/root_training_panel.py`: review/painting, job export, local training, results/inference.
- `app/root_hpc.py`: injection-checked Slurm/config generation; no network side effects.
- `hpc/`: isolated environment setup and Slurm GPU diagnostics.
- `tests/test_root_training.py`, `tests/test_root_training_ui.py`: synthetic regressions.

Only synthetic short training runs are used in software tests. No scientific
accuracy claim follows from passing tests. Original downloads and existing
environments are not modified. Root datasets, job kits, checkpoints, Conda
environments, logs and caches are ignored by Git. The implementation was
initially kept local; the user subsequently requested publishing the source
with author `nirwan1265 <tandukar.nirwan@gmail.com>`.

Verification: the broad suite completed 455 tests successfully. After final
root-specific refinements, all 27 root data/model/UI tests passed, including
signal-stop checkpointing, resume, native tiled inference, changed-source
review rejection, stale-result rejection, Undo and viewport resizing. Native
training/review windows were rendered and inspected. Bash syntax and Git
whitespace checks passed. CUDA and Slurm execution on the actual HPC remain
unverified because interactive authentication was unavailable.
