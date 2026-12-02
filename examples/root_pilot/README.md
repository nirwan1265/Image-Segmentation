# Published Root Starter

These 48 small binary mask proposals are included so a server checkout can
create the previously missing label and job files without another transfer.
**They are unreviewed, not ready-to-train ground truth.** See [NOTICE.md](NOTICE.md)
for source attribution, licensing and modifications.

After updating the server checkout, with your original images already under
`root_images/` and the root Conda environment activated:

```bash
cd /share/maize/ntanduk/plantsegmenter
git pull --ff-only
python hpc/install_root_pilot.py
ls root_dataset/manifest.json hpc_job/root_train.json hpc_job/train_roots.slurm
```

The installer verifies original image/mask hashes and dimensions, then copies
the starter into ignored `root_dataset/` and writes the job files under ignored
`hpc_job/`. It uses the separate usrapps environment path in the job script.
No environment install, approval, model inference/training or Slurm submission
is performed. Existing workspaces/job folders are never overwritten.

Review/correct masks in **Model training > Roots / HPC** on a graphical desktop.
You can use the existing pilot on your Mac and rsync the reviewed workspace to
the server. The Slurm script and trainer refuse unreviewed-only datasets.

Keep corrections in `root_dataset/`, NOT this versioned starter directory, so
future `git pull` operations cannot replace your working labels. The source
images, live labels, job kits, weights and environments remain ignored.
