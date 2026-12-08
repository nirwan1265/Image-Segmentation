# Plant Segmenter

## Intro

An interactive desktop app for turning plant images into measurable phenotypes.
Segment leaves, seeds, kernels and other regions of interest; review and correct
masks; measure shape, size and color; and export images, masks and phenotype CSVs.

Choose SAM2, YOLO, a custom trained model or contrast-based segmentation. Train
models on your own reviewed masks, process image folders, and explore leaf
completion and unfolding in one workspace.

For full instructions, model training, HPC workflows, troubleshooting and
development notes, see the **[Detailed Guide](docs/DETAILED_GUIDE.md)**.

## How to Install

Install Conda (Miniconda, Miniforge or Anaconda) and Git first. From a terminal:

```bash
git clone https://github.com/nirwan1265/Image-Segmentation.git
cd Image-Segmentation
```

On **macOS or CPU-only Linux**, create the complete app environment with SAM2
and YOLO, then launch:

```bash
SAM2_BUILD_CUDA=0 conda env create -f environment-full.yml
conda activate plant-segmenter
python app/plant_segmenter.py
```

Create the environment only once. To open the app again, enter the project
folder, activate `plant-segmenter`, and run the same Python command. This keeps
the app's packages separate from your base environment.

**Model weights are separate.** For SAM2, use **Load bundle** with your trusted
bundle, or load a checkpoint with its matching configuration. For YOLO, use its
model download/load controls. Contrast segmentation needs no weights.

For **NVIDIA GPUs, HPC, Windows/WSL, optional OCR or a smaller installation**, use
the [platform-specific installation instructions](docs/DETAILED_GUIDE.md#conda-quick-start-recommended)
and [HPC guide](docs/ROOT_TRAINING_HPC.md). The CUDA-extension-free setup above
omits some SAM2 post-processing and still requires a graphical desktop.

## Phenotyping Workspace

The workspace brings model settings, image tools and region inspection together.
Use the workflow tabs to move between segmentation, model training, leaf
completion and unfolding. Click any guide to view it at full size.

[![Plant Segmenter workspace: numbered guide to the panels and controls](docs/images/workspace-guide.png)](docs/images/workspace-guide.png)

## Segmenting Images

Open an image, choose your segmentation backend, and click **Segment**. Review
the regions, inspect individual objects, and export the results you want to keep.
The example below shows maize kernels, the SAM2 settings used, and one isolated
kernel. In **2 — Inspect an individual kernel**, follow callout **4 — Get the
phenotypes** to the **Traits** tab to view measurements for the selected kernel.
Automatic results should be reviewed before measurement or training.

[![Segment: parameters, segmented maize kernels and an individual kernel](docs/images/segment-guide.png)](docs/images/segment-guide.png)

## Get the Phenotypes

Select a segmented region and open the **Traits** tab. Use **All-region table**
to compare objects and **Export image phenotypes CSV** to save their measurements.
The available measurement groups are listed below; enable the groups you need.

### Size and shape

| Phenotype group | Measurements |
| --- | --- |
| Area | Mask area, contour area and convex-hull area; observed and estimated/completed area reported separately |
| Length and width | Principal-axis length and width; maximum and 95th-percentile cross-sectional width; image-axis bounding-box dimensions |
| Caliper dimensions | Minimum-area rotated-box length and width; maximum Feret diameter; equivalent-circle diameter |
| Shape | Aspect ratio, eccentricity, solidity, extent and circularity |
| Boundary | Perimeter, convex-hull perimeter, perimeter-to-hull ratio, simplified outline vertex count and longest straight-edge fraction |
| Position and orientation | Centroid coordinates and principal-axis orientation |
| Mask structure | Connected-component count, hole count and hole area |

Lengths are in **pixels** and areas in **pixels²** until you set a valid
**pixels-per-millimeter scale**. Calibrated lengths and areas are also exported
in **mm** and **mm²**; positions remain image pixel coordinates and angles are
in degrees. These are **2D image measurements**, not volume or biomass estimates.

### Color and vegetation indices

| Phenotype group | Measurements |
| --- | --- |
| RGB color | Mean, median, sum and standard deviation of each red, green and blue channel |
| HSV color | Mean, median, sum and standard deviation of hue, saturation and value; circular mean hue; hue and saturation variance |
| CIELAB color | Mean L*, a* and b*; fraction of pixels with a* > 0 |
| RGB vegetation indices | Mean excess green (ExG), excess red (ExR), ExG − ExR and green leaf index (GLI); fraction with G > R and G > B |
| Measurement quality | Border contact, small/thin masks, multiple components, holes, ambiguous orientation and estimated-geometry flags |

Color measurements use observed pixels within the mask; known completion-added
pixels are excluded. RGB indices depend on lighting and camera settings and are
not direct chlorophyll or nutrient measurements. Review segmentation and QC
flags before comparing samples. See [measurement details](docs/PHENOTYPING.md).

## Train for Your Region of Interest

Define the region you want to measure, rather than always segmenting the whole
organ. In this example, leaves are segmented first and the tip regions are
reviewed and collected across many samples to build a custom training dataset.
After training, the custom model is loaded to target the annotated leaf-tip
region directly.

[![Custom model: segment leaves, collect reviewed tip examples, train and inspect the predicted tip](docs/images/custom-model-guide.png)](docs/images/custom-model-guide.png)

The tip is one example: users define their own targets through reviewed masks.
See the [training workflow](docs/TRAINING_WORKFLOW.md) for dataset review,
training and evaluation. This illustration shows the workflow and one result,
not a benchmark of accuracy across samples.

## Completing Incomplete Segments

Select a leaf region, open **Leaf completion**, choose a shape, and click
**Preview**. Compare the original and proposed outline, adjust the fit, then
click **Update Mask** when satisfied. Green highlights the added area.

This example uses shape-based completion while retaining the original mask
pixels. Added geometry is an estimate, not observed tissue.

[![Complete a leaf: choose a region, fit a shape and preview the extended outline](docs/images/leaf-completion-guide.png)](docs/images/leaf-completion-guide.png)

Explore [completion details](docs/LEAF_SHAPE_FITTING.md),
[measurements and calibration](docs/PHENOTYPING.md), or the
[full technical guide](docs/DETAILED_GUIDE.md).

## Repository layout

| Folder | Contents |
| --- | --- |
| `app/` | Maintained application and inference/training modules |
| `docs/` | Installation, workflow guides and README figures |
| `image_examples/` | Example images and historical image/mask exports |
| `SAM_bundle/` | Local SAM2 bundles; model weights are not committed |
| `examples/`, `hpc/` | Current reproducible examples and server workflows |
| `tests/`, `experiments/` | Maintained tests and OCR evaluation scripts |
| `old_files/` | Earlier scripts, notebooks, models and research assets |

Start the maintained app with `python app/plant_segmenter.py` from the repository
root. Archived scripts retain their historical paths; see the
[relocation map](old_files/MOVED_FILES.tsv) when revisiting an older workflow.
