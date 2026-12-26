# DDAN-RGAL+ | Cross-Domain Plant Disease Recognition

DDAN-RGAL+ classifies leaf photographs into five categories — **Rust**, **Blight**, **Mildew**, **Spot**, and **Healthy**. The study examines how changes in lighting, background, and leaf position affect a classifier trained on labeled source images. It compares a source-only EfficientNet-B0 with a model that also learns from unlabeled field images during training.

[Results](#results) · [Architecture](#architecture) · [Datasets](#datasets) · [Experimental design](#experimental-design) · [Reproduction](#reproduction) · [CPU inference](#cpu-inference) · [Research materials](#research-materials)

## Results

On the source validation set, DDAN-RGAL+ achieved a mean macro F1 of **99.71%** and a mean accuracy of **99.72%** across five seeds. The source-only EfficientNet-B0 achieved the highest mean macro F1 at **99.88%**, a difference of 0.17 percentage points. These scores measure performance on the source domain. The separate field test measures transfer to field photographs.

| Configuration | Seeds | Macro F1 (%) | Accuracy (%) |
| --- | ---: | ---: | ---: |
| DDAN-RGAL+ | 5 | 99.71 ± 0.12 | 99.72 |
| Source-only EfficientNet-B0 | 5 | 99.88 ± 0.08 | 99.88 |
| ResNet-50 | 5 | 99.78 ± 0.04 | 99.77 |
| Frozen DINOv2 | 5 | 94.83 ± 0.14 | 94.93 |
| EfficientNet with transformer encoder | 5 | 99.84 ± 0.04 | 99.82 |
| Static alignment | 3 | 99.67 ± 0.05 | 99.66 |

For each run, the training pipeline selected the epoch with the highest source-validation macro F1 and recorded accuracy at that epoch. The table reports mean macro F1 ± sample standard deviation and mean accuracy. Static alignment uses seeds 42, 101, and 202. The other configurations also use 303 and 404.

[Results by run](results/summary.csv) · [DDAN-RGAL+ training history for seed 42](results/full_42)

## Architecture

A shared EfficientNet-B0 backbone extracts a 1,280-dimensional feature vector from each image. The classification head predicts the leaf category. During training, a domain discriminator learns to distinguish source images from target images. Gradient reversal encourages the backbone to retain features useful for classification while reducing information about image origin.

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

### Adaptive feature alignment

The [gap controller](src/adaptation/gap_controller.py) estimates the squared maximum mean discrepancy (MMD²) between source and target feature batches. A sigmoid function converts this estimate into an alignment coefficient. An exponential moving average smooths the coefficient across batches.

### Uncertainty weighting

The [uncertainty module](src/uncertainty/ugfa.py) applies Monte Carlo dropout over 30 passes through the classifier head. It filters highly uncertain target examples and normalizes the weights of the retained examples before computing the domain loss.

### Classification

The [inference model](src/models/research.py) uses only the backbone and classification head. It processes each photograph independently and returns five class scores.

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

## Datasets

The [fixed split manifests](datasets/splits/fixed42) record image paths, SHA-256 hashes, class assignments, and partition membership. The [class distribution](datasets/splits/fixed42/class_distribution.csv) counts one entry per manifest row.

| Partition | Rust | Blight | Mildew | Spot | Healthy | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Source training](datasets/splits/fixed42/source_train.csv) | 1,173 | 3,921 | 2,309 | 5,754 | 12,035 | 25,192 |
| [Source validation](datasets/splits/fixed42/source_validation.csv) | 147 | 490 | 289 | 719 | 1,505 | 3,150 |
| [Target adaptation](datasets/splits/fixed42/target_adaptation.csv) | 147 | 274 | 98 | 314 | 273 | 1,106 |
| [Target validation](datasets/splits/fixed42/target_validation.csv) | 37 | 64 | 25 | 44 | 244 | 414 |
| [Source test](datasets/splits/fixed42/source_test.csv) | 147 | 490 | 289 | 719 | 1,504 | 3,149 |
| [Field test](datasets/splits/fixed42/field_test.csv) | 129 | 991 | 469 | 202 | 1,421 | 3,212 |
| [PlantDoc benchmark](datasets/splits/fixed42/plantdoc_benchmark.csv) | 20 | 29 | 6 | 19 | 0 | 74 |

Healthy leaves account for 47.8% of the source training set. Macro F1 gives each class equal weight, while accuracy reflects the frequency of each class. The PlantDoc subset contains six mildew images and no healthy images, so it cannot measure recall for healthy leaves.

## Experimental design

The [experiment registry](experiments/protocol.py) defines 67 runs across four studies using the [research configuration](configs/research.yaml).

| Study | Design | Runs in protocol |
| --- | --- | ---: |
| Full model and five comparisons | Six configurations × five seeds | 30 |
| Component ablations | Disable the gap controller or uncertainty weighting separately × five seeds | 10 |
| Sensitivity | Two alternatives for each of 11 parameters at seed 42 | 22 |
| Target data efficiency | 10%, 20%, 40%, 60% and 80% of the adaptation set at seed 42 | 5 |

The comparison and ablation studies use matched seeds to isolate the effects of model architecture and adaptation. The sensitivity and data-efficiency studies hold the seed fixed at 42 to examine how individual settings affect performance.

The field evaluation pairs DDAN-RGAL+ and the source-only classifier by training seed and image. The comparison uses macro F1, per-class precision and recall, class support, and confusion matrices.

## Reproduction

### Verify the training records

```powershell
git clone https://github.com/atia03/DDAN-RGAL-Plus.git
cd DDAN-RGAL-Plus
python verify_snapshot.py
```

The [verification script](verify_snapshot.py) checks eight protocol file hashes and compares 28 run summaries with their epoch histories. It uses the Python standard library and runs without a GPU or image downloads.

### Restore the datasets

1. Review the [dataset and partition counts](datasets/splits/fixed42/dataset_partition_counts.csv) and [category mapping](datasets/splits/fixed42/mapping.csv). Obtain each collection from its source under the applicable terms.
2. Use the [PlantVillage](scripts/data/download/download_plantvillage.py), [PlantDoc](scripts/data/download/download_plantdoc.py) and [field dataset](scripts/data/download/download_field_datasets.py) acquisition scripts as references. Check the upstream version before downloading.
3. Restore images at the repository-relative paths listed in each manifest. Compare image bytes with the corresponding SHA-256 values before training.
4. Preserve the fixed assignments when comparing models. The [preparation](scripts/data/prepare) and [validation](scripts/data/validate) directories contain the partitioning and checking utilities.

### Configure the environment

The training environment uses Windows, Python 3.10, an NVIDIA GPU, and [pinned dependencies](requirements-lock.txt). Run the diagnostics in a fresh working copy because they write machine-specific configuration files.

```powershell
conda env create -f environment.yml
conda activate ddan_rgal
python tools/diagnostics/environment_check.py
python scripts/weights.py
python run_complete_research.py verify
```

The weight downloader retrieves pretrained backbones for initialization. To reproduce predictions from a specific run, load its selected checkpoint and matching configuration.

### Run experiments

| Command | Scope |
| --- | --- |
| `python run_complete_research.py train` | Full architecture, seed 42 only |
| `python run_complete_research.py baselines` | Comparison models and static alignment |
| `python run_complete_research.py ablations` | Full, source, static and component-removal variants |
| `python run_complete_research.py sensitivity` | Parameter sweeps, including fraction settings |
| `python run_complete_research.py efficiency` | Target fractions and the full seed 42 reference |
| `python run_complete_research.py full` | Entire registry and downstream stages |
| `python run_complete_research.py resume` | Continue the full workflow using local state |

### Training records and recovery

To resume training, preserve the progress registry and the corresponding recovery checkpoint together. Epoch histories record metrics, while the recovery checkpoint stores the training state.

| Local path | Purpose |
| --- | --- |
| `reports/project_progress.json` | Run status, configuration hashes and completed stages |
| `checkpoints/<run>/last.pt` | Local training recovery |
| `checkpoints/<run>/best.pt` | Selected checkpoint for evaluation |
| `outputs/research/<run>/` | Generated run configuration and epoch histories |
| [results/full_42](results/full_42) | Example of the published history layout |

### Evaluate and export models

The runner checks the frozen protocol and training registry before evaluation. Run the following commands in order to evaluate the models, test robustness, export CPU models, generate figures and reports, and audit the outputs.

```powershell
python run_complete_research.py evaluate
python run_complete_research.py robustness
python run_complete_research.py deployment
python run_complete_research.py figures
python run_complete_research.py report
python run_complete_research.py audit
```

See the [evaluation implementation](evaluation/assess.py), [stress tests](evaluation/stress.py), [CPU exporter](deployment/export_cpu.py) and [audit script](tools/verify_research.py).

## CPU inference

The [CPU exporter](deployment/export_cpu.py) targets ONNX opset 18 and supports FP32 and INT8 inference. The input tensor, `images`, has type `float32` and shape `[batch, 3, 224, 224]`. The output tensor, `logits`, contains five class scores per image.

| File | Purpose |
| --- | --- |
| `best.pt` | Selected PyTorch checkpoint for the corresponding run |
| `model.onnx` | FP32 inference with ONNX Runtime |
| `int8.onnx` | Quantized inference on the CPU |

### Classify a leaf photograph

Place the local FP32 export and a leaf photograph in the working directory as `model.onnx` and `leaf.jpg`. Match the class order to the indices in the export configuration.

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

The classifier assigns each image to one of the five categories, including images outside the training distribution. The prediction describes the visual category and cannot establish the underlying pathogen.

### Latency measurement

The CPU benchmark uses 10 warmup passes followed by 50 timed passes. Median latency describes typical inference time, while the 95th percentile captures slower responses. Compare FP32 and INT8 models under the same processor, batch size, and runtime settings.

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

The [training summaries](results/summary.csv) and per-epoch histories provide the numerical results reported above. The [archive index](docs/archive_file_map.csv) preserves the original paths of the separately supplied figures and supporting tables.

## Citation and reuse

Cite the [repository revision associated with the training histories](https://github.com/atia03/DDAN-RGAL-Plus/tree/46e6bae3a5a9629789f5fa67771093fbfb07ae9c) when referencing these validation results. For independent experiments, record the repository revision, configuration, training seed, and dataset manifests. Each dataset and pretrained backbone retains its own terms of use.
