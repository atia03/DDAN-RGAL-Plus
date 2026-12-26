import json
import os

import numpy as np
import pandas as pd
import torch

from ..class_harmonization.label_registry import OUT, ROOT
from ..loaders.domain_dataloader import loader
from ..loaders.paired_domain_loader import paired
from ..preprocessing.preprocessing_pipeline import pipeline
from ..samplers.balanced_sampler import balanced
from ..samplers.class_weighting import weights


def all_tensors(frame: pd.DataFrame) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    eligible = frame[frame.partition != "excluded"]
    stats = {}
    for part, subset in eligible.groupby("partition"):
        transform = pipeline(part)
        from concurrent.futures import ThreadPoolExecutor

        def validate(path: str) -> int:
            tensor = transform(ROOT / path)
            if tuple(tensor.shape) != (3, 224, 224) or not torch.isfinite(tensor).all():
                raise ValueError(path)
            return 1

        with ThreadPoolExecutor(4) as pool:
            count = sum(pool.map(validate, subset.path))
        stats[part] = count
        print(part, count, flush=True)
    (OUT / "tensor_counts.json").write_text(json.dumps(stats))
    return {
        "all_decoded": sum(stats.values()) == len(eligible),
        "all_dimensions": True,
        "all_finite": True,
    }


def functional(frame: pd.DataFrame) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    train = frame[frame.partition == "source_train"]
    source = loader("source_train", workers=2)
    target = loader("target_adaptation", workers=2)
    (x, y), u = next(paired(source, target))
    checks = {
        "source_loader": len(y) == len(x),
        "adaptation_loader": isinstance(u, torch.Tensor),
        "paired_batch64": x.shape == u.shape == (64, 3, 224, 224),
        "windows_spawn": os.name == "nt"
        and source.num_workers == target.num_workers == 2,
        "no_target_labels": not hasattr(target.dataset, "labels")
        and all(len(p.stem) == 64 for p in target.dataset.paths)
        and list(pd.read_csv(OUT / "target_adaptation.csv")) == ["sample_id", "path"],
        "augmentation": not torch.equal(source.dataset[0][0], source.dataset[0][0])
        and not torch.equal(target.dataset[0], target.dataset[0]),
        "paths": all((ROOT / p).is_file() for p in frame.path),
        "training_weights": np.allclose(
            weights(train), pd.read_csv(OUT / "class_weights.csv").weight
        )
        and np.allclose(
            train.class_index.value_counts().sort_index() * weights(train),
            len(train) / 5,
        ),
    }
    try:
        balanced(frame)
    except ValueError:
        checks["sampling_guard"] = True
    else:
        checks["sampling_guard"] = False
    for key in (
        "source_test",
        "source_validation",
        "target_validation",
        "field_test",
        "plantdoc_benchmark",
    ):
        dataset = loader(key, workers=0).dataset
        checks[key + "_deterministic"] = all(
            torch.equal(dataset[i][0], dataset[i][0])
            for i in (0, len(dataset) // 2, len(dataset) - 1)
        )
    return {k: bool(v) for k, v in checks.items()}
