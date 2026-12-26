# DDAN-RGAL+ · Cross-domain plant disease recognition

**Full release preview** · [Current release](README.md) · [Run summaries](results/summary.csv) · [Data splits](datasets/splits/fixed42) · [Training configuration](configs/research.yaml)

> [!IMPORTANT]
> This page previews the complete research release. The published snapshot covers **28 of 67 planned training runs**. Raw images, trained weights, ONNX binaries and verified held-out scores are not included. Entries marked **Pending** describe the intended release.

DDAN-RGAL+ studies whether a leaf classifier trained on labeled source images can transfer to field photographs with different backgrounds, lighting and leaf positions. It groups images into five categories **Rust**, **Blight**, **Mildew**, **Spot** and **Healthy**. The central comparison is between a source-only classifier and a classifier that also learns from target-domain images.

[Model](#model) · [Data](#data) · [Results](#results) · [Reproduction](#reproduction) · [Inference](#inference) · [Research materials](#research-materials)

## Release contents

| Resource | What it contains | Access |
| --- | --- | --- |
| Research implementation | Model, training loop, adaptation modules and evaluation | [Source](src) · [Training](training) · [Evaluation](evaluation) |
| Dataset specification | Relative paths, image hashes, split assignments and label mapping | [Fixed splits](datasets/splits/fixed42) |
| Training records | Per-epoch metrics, selected epochs and checkpoint hashes | [28 run summaries](results/summary.csv) |
| Image collections | Original images and redistribution terms for each source | [Acquisition scripts](scripts/data/download) · images obtained separately |
| PyTorch model | Selected weights, model configuration and checksum | Pending |
| CPU inference | FP32 and INT8 ONNX files, parity tests and latency report | Pending · [Export implementation](deployment/export_cpu.py) |
| Final benchmark | Held-out predictions, per-class scores and seed-level comparisons | Pending |

## Model

The full configuration uses EfficientNet-B0 to extract a shared representation. A classification head predicts the leaf category. During training, a second head tries to distinguish the two domains. Gradient reversal makes the feature extractor learn representations that are less informative about domain membership.

```mermaid
flowchart LR
    S["Labeled source images"] --> E["Shared EfficientNet-B0"]
    T["Target adaptation images"] --> E
    E --> C["Dropout and linear classifier"]
    C --> P["Five class logits"]
    E --> G["Feature gap via MMD²"]
    G --> R["Adaptive gradient reversal"]
    E --> R
    R --> D["Domain discriminator"]
    C --> U["Target uncertainty via MC dropout"]
    U --> L["Weighted domain loss"]
    D --> L
```

### How the two adaptation mechanisms work

1. **Feature gap.** The [gap controller](src/adaptation/gap_controller.py) estimates squared maximum mean discrepancy between source and target feature batches. A sigmoid maps the estimated gap to an alignment coefficient. An exponential moving average smooths updates between batches.
2. **Target uncertainty.** The [uncertainty module](src/uncertainty/ugfa.py) repeatedly applies dropout to the classifier head. It gates uncertain examples and normalizes the weights of retained target examples.
3. **Prediction.** The [inference model](src/models/research.py) uses the feature extractor and classifier. A single image can be classified without a paired source batch or a domain discriminator.

| Default setting | Value |
| --- | --- |
| Image input | 224 × 224 RGB |
| Feature dimension | 1,280 for EfficientNet-B0 |
| Classification head | Dropout 0.30 and a five-output linear layer |
| Alignment coefficient | 0.01 to 1.00, slope 10, threshold 0.05 |
| Moving-average decay | 0.90 |
| Monte Carlo passes | 30 |
| Uncertainty gate / temperature | 0.85 / 1.5 |
| Effective batch size | 64 |
| Initial / minimum learning rate | 0.0001 / 0.000001 |
| Epoch budget | Up to 100, with 5 warmup epochs and patience 15 |
| Selection rule | Highest source-validation macro F1 |

## Data

The counts below come from the released [class distribution](datasets/splits/fixed42/class_distribution.csv). Each link opens the manifest for that partition. Counts describe manifest rows.

| Partition | Rust | Blight | Mildew | Spot | Healthy | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Source training](datasets/splits/fixed42/source_train.csv) | 1,173 | 3,921 | 2,309 | 5,754 | 12,035 | 25,192 |
| [Source validation](datasets/splits/fixed42/source_validation.csv) | 147 | 490 | 289 | 719 | 1,505 | 3,150 |
| [Target adaptation](datasets/splits/fixed42/target_adaptation.csv) | 147 | 274 | 98 | 314 | 273 | 1,106 |
| [Target validation](datasets/splits/fixed42/target_validation.csv) | 37 | 64 | 25 | 44 | 244 | 414 |
| [Source test](datasets/splits/fixed42/source_test.csv) | 147 | 490 | 289 | 719 | 1,504 | 3,149 |
| [Field test](datasets/splits/fixed42/field_test.csv) | 129 | 991 | 469 | 202 | 1,421 | 3,212 |
| [PlantDoc benchmark](datasets/splits/fixed42/plantdoc_benchmark.csv) | 20 | 29 | 6 | 19 | 0 | 74 |

**Reading the splits.** Healthy leaves account for almost half the source training set. Macro F1 gives each class equal weight, while overall accuracy reflects class frequency. The PlantDoc subset contains no healthy images and only six mildew images. Report class support alongside its scores.

### Restoring image data

1. Review the [dataset and partition counts](datasets/splits/fixed42/dataset_partition_counts.csv) and [category mapping](datasets/splits/fixed42/mapping.csv). Obtain each collection from its source under the applicable terms.
2. Use the [PlantVillage](scripts/data/download/download_plantvillage.py), [PlantDoc](scripts/data/download/download_plantdoc.py) and [field dataset](scripts/data/download/download_field_datasets.py) acquisition scripts as references. Check the upstream version before downloading.
3. Restore images at the repository-relative paths listed in each manifest. Compare image bytes with the corresponding SHA-256 values before training.
4. Preserve the fixed assignments when comparing models. The [preparation](scripts/data/prepare) and [validation](scripts/data/validate) directories contain the partitioning and checking utilities.

## Results

### Published source validation

These are arithmetic means across the available seeds, computed from [summary.csv](results/summary.csv). The ± term is the sample standard deviation across seeds. All values are percentages. Accuracy comes from the same epoch as the selected macro F1.

| Configuration | Seeds completed | Macro F1 (%) | Accuracy (%) |
| --- | ---: | ---: | ---: |
| DDAN-RGAL+ | 5 | 99.71 ± 0.12 | 99.72 |
| Source-only EfficientNet-B0 | 5 | 99.88 ± 0.08 | 99.88 |
| ResNet-50 | 5 | 99.78 ± 0.04 | 99.77 |
| Frozen DINOv2 | 5 | 94.83 ± 0.14 | 94.93 |
| EfficientNet with transformer encoder | 5 | 99.84 ± 0.04 | 99.82 |
| Static alignment | 3 | 99.67 ± 0.05 | 99.66 |

The source-only model has the highest mean source-validation macro F1 in this snapshot. Whether adaptation improves field performance remains open. The static variant covers seeds 42, 101 and 202. The other rows also include 303 and 404.

### Held-out benchmarks · planned reporting format

| Evaluation set | Images | DDAN-RGAL+ macro F1 | Source-only macro F1 | Paired difference |
| --- | ---: | ---: | ---: | ---: |
| Source test | 3,149 | Pending | Pending | Pending |
| Field test | 3,212 | Pending | Pending | Pending |
| PlantDoc subset | 74 | Pending | Pending | Pending |

The field comparison should pair models by training seed and use identical test images. Report class-wise precision, recall, F1 and support with the confusion matrix. Record how absent classes are treated when computing PlantDoc macro F1.

### Experiment design

The [experiment registry](experiments/protocol.py) expands the [configuration grid](configs/research.yaml) into 67 runs.

| Study | Design | Planned runs |
| --- | --- | ---: |
| Full model and five comparisons | Six configurations × five seeds | 30 |
| Component ablations | Disable the gap controller or uncertainty weighting separately × five seeds | 10 |
| Sensitivity | Two alternatives for each of 11 parameters at seed 42 | 22 |
| Target data efficiency | 10%, 20%, 40%, 60% and 80% of the adaptation set at seed 42 | 5 |

The single-seed sweeps describe sensitivity for that seed. They do not measure variability across independent training runs.

## Reproduction

### Check the published tables without a GPU

```powershell
git clone https://github.com/atia03/DDAN-RGAL-Plus.git
cd DDAN-RGAL-Plus
python verify_snapshot.py
```

The [snapshot verifier](verify_snapshot.py) checks eight protocol file hashes and the 28 published summaries against their per-epoch CSV histories. This works without image downloads. It does not run model inference or verify the image bytes.

### Prepare the training environment

The recorded workflow uses Windows, Python 3.10, an NVIDIA GPU and the [locked dependencies](requirements-lock.txt). Restore the image data before running training checks. Use a fresh working copy because the diagnostic utility writes machine-specific environment files.

```powershell
conda env create -f environment.yml
conda activate ddan_rgal
python tools/diagnostics/environment_check.py
python scripts/weights.py
python run_complete_research.py verify
```

The weight downloader retrieves pretrained backbones for initialization. A task-specific trained checkpoint is required to reproduce predictions from a particular run.

### Train and resume

Choose one command according to the intended scope. The full workflow can require substantial GPU time and disk space.

| Command | Scope |
| --- | --- |
| `python run_complete_research.py train` | Full architecture, seed 42 only |
| `python run_complete_research.py baselines` | Comparison models and static alignment |
| `python run_complete_research.py ablations` | Full, source, static and component-removal variants |
| `python run_complete_research.py sensitivity` | Parameter sweeps, including fraction settings |
| `python run_complete_research.py efficiency` | Target fractions and the full seed 42 reference |
| `python run_complete_research.py full` | Entire registry and downstream stages |
| `python run_complete_research.py resume` | Continue the full workflow using local state |

Keep the local progress registry and matching checkpoints together. A fresh clone contains published histories, but cannot continue an interrupted optimizer state from those histories alone.

| Local path | Purpose |
| --- | --- |
| `reports/project_progress.json` | Run status, configuration hashes and completed stages |
| `checkpoints/<run>/last.pt` | Local training recovery |
| `checkpoints/<run>/best.pt` | Selected checkpoint for evaluation |
| `outputs/research/<run>/` | Generated run configuration and epoch histories |
| [results/full_42](results/full_42) | Example of the published history layout |

### Evaluation and export

The [runner](run_complete_research.py) requires a frozen protocol and a trained registry before downstream evaluation. The sequence below describes the final workflow after those prerequisites are met.

```powershell
python run_complete_research.py evaluate
python run_complete_research.py robustness
python run_complete_research.py deployment
python run_complete_research.py figures
python run_complete_research.py report
python run_complete_research.py audit
```

See the [evaluation implementation](evaluation/assess.py), [stress tests](evaluation/stress.py), [CPU exporter](deployment/export_cpu.py) and [audit script](tools/verify_research.py).

## Inference

### Model files · planned distribution

| Artifact | Intended use | Availability |
| --- | --- | --- |
| `best.pt` and matching configuration | PyTorch evaluation for the identified run | Pending |
| `model.onnx` | Floating-point inference | Pending |
| `int8.onnx` | Quantized CPU inference | Pending |

The [exporter](deployment/export_cpu.py) targets ONNX opset 18. Its input is a float32 tensor named `images` with shape `[batch, 3, 224, 224]`. Its output is `logits` with five values per image.

### Example for a locally exported model

The following example requires a local FP32 export, a compatible Python environment and a leaf photograph. Point the first two paths to your files. The repository does not bundle the example inputs.

```python
from pathlib import Path

import onnxruntime as ort
from PIL import Image
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

model_path = Path("model.onnx")
image_path = Path("leaf.jpg")
classes = ["Rust", "Blight", "Mildew", "Spot", "Healthy"]

preprocess = Compose([
    Resize((224, 224), antialias=True),
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
with Image.open(image_path) as image:
    batch = preprocess(image.convert("RGB")).unsqueeze(0).numpy()

scores = session.run(["logits"], {"images": batch})[0]
print(classes[int(scores[0].argmax())])
```

Check label order against the exported model's class indices. The classifier assigns one of five categories even for unfamiliar inputs. Its output alone cannot identify a pathogen or establish the cause of symptoms.

### Deployment measurements

The benchmark implementation discards 10 warmup passes and times 50 subsequent passes. A useful release report pairs median and 95th-percentile latency with batch size, processor, runtime version, model size and the change in accuracy after quantization. Those measurements are pending.

## Research materials

| Directory | Contents |
| --- | --- |
| [Model implementations](src/models) | Feature extractors, classifier heads and comparison models |
| [Training](training) | Training loop, recovery logic and data streams |
| [Experiments](experiments) | Registry, seed schedule and protocol checks |
| [Figures](figures) | Archived manuscript figures and segmentation masks |
| [Figure data](data/figure_tables) | Tables supplied with the figure archive |
| [Visualization](visualization) | Plotting utilities, leaf studies and converted notebook code |
| [Archived records](results/archived) | Separately supplied records organized by topic |
| [Original path index](docs/archive_file_map.csv) | Mapping between the supplied archive and current paths |

The archive materials have a separate origin from the published training summaries. Their correspondence to individual training runs has not been verified. Use the linked run histories for the validation table above.

## Citation and reuse

For reproducibility, reference the exact [submission snapshot](https://github.com/atia03/DDAN-RGAL-Plus/tree/46e6bae3a5a9629789f5fa67771093fbfb07ae9c) when citing the 28 training histories. Record the revision used for any later experiments. Dataset terms and pretrained model terms apply separately. A publication DOI and final model release identifier are pending.

