# DDAN-RGAL+ | Cross-domain plant disease recognition

**Submission snapshot · 27 December 2026**  
28 of 67 planned training runs completed. [Browse the results](results/summary.csv) or inspect a [full-model training history](results/full_42/history.csv).

## What the results measure

Each row reports the epoch selected by maximum **source-validation macro F1** and accuracy at that same epoch. Both metrics use a 0–1 scale. These numbers cannot establish performance on unseen field images. Held-out test results and the remaining 39 runs are outside this snapshot.

| Run prefix | Completed seeds |
| --- | --- |
| full, resnet, source, dino, hybrid | 42, 101, 202, 303, 404 for each method |
| static | 42, 101, 202 |

Each [run directory](results) contains its configuration and epoch history in CSV and JSON. The summary records SHA-256 hashes of the selected checkpoints. Model binaries are stored separately by the authors.

## Verify the published tables

Run `python verify_snapshot.py` from the repository root. Only the Python standard library is required. The script checks eight protocol file hashes and compares each summary row with the epoch history. It does not re-evaluate models.

## Reproduce training

The original environment used Windows, Python 3.10 and an NVIDIA GPU. See the [training protocol](configs/research.yaml) and [experiment schedule](experiments/protocol.py).

1. Obtain the original image collections under their respective licenses. The [split files](datasets/splits/fixed42) list relative image paths and SHA-256 hashes. Restore images at the paths in the `path` column. The raw images are excluded from this distribution.
2. In a fresh working copy, create the environment and download pretrained backbones. The Windows diagnostics script writes local hardware metadata and regenerates environment files.

```powershell
conda env create -f environment.yml
conda activate ddan_rgal
python tools/diagnostics/environment_check.py
python scripts/weights.py
python run_complete_research.py verify
```

3. Run `python run_complete_research.py train` for the initial full-model seed 42 run. The `full` mode schedules the complete study. New training outputs go to `outputs/research`, separate from the archived tables. A fresh clone starts without local training state.


## Archived research materials

The supplied paper archive is organized into [figures](figures), [figure tables](data/figure_tables), [leaf manifests](data/leaf_manifests), [dataset metadata](data/metadata), [visualization scripts](visualization) and [archived records](results/archived). These materials were imported separately from the 28 training histories summarized above. Their relationship to individual runs has not been verified.

The [file map](docs/archive_file_map.csv) lists original and current paths. Scripts retain their original code and may refer to earlier filenames or local directories.
