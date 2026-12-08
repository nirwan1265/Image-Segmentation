# Archived files

Earlier single-file apps, training prototypes, notebooks, manuscript/presentation
assets and exploratory results are preserved here. The maintained application
is in `../app/`; launch it from the repository root with
`python app/plant_segmenter.py`.

Archived programs and notebooks retain historical paths and are not supported
entry points; adapt their data paths if revisiting them. See
[MOVED_FILES.tsv](MOVED_FILES.tsv) for the tracked-file relocation map.
Local checkpoints and private scratch files are ignored by Git.

`FastSAM/` preserves the original external repository reference at the same
commit. Its upstream URL is recorded in `../.gitmodules`. It is optional and
not required by the maintained app. To fetch this historical dependency, run
`git submodule update --init old_files/FastSAM` from the repository root.
