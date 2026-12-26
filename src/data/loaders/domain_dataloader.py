from pathlib import Path

import pandas as pd
import torch

from ..samplers.balanced_sampler import balanced
from ..samplers.domain_sampler import shuffle_for
from .field_test_dataset import FieldTestDataset
from .source_dataset import ROOT, SourceDataset
from .target_dataset import TargetDataset


def loader(
    partition: str,
    workers: int = 2,
    batch_size: int = 64,
    weighted: bool = False,
    folder: Path = ROOT / "datasets/splits/fixed42",
) -> torch.utils.data.DataLoader:
    if weighted and partition != "source_train":
        raise ValueError("Sampling restricted to source training")
    manifest = folder / (partition + ".csv")
    if partition == "target_adaptation":
        dataset = TargetDataset(manifest)
    else:
        frame = pd.read_csv(manifest)
        if set(frame.partition) != {partition}:
            raise ValueError(partition)
        dataset = (
            SourceDataset if partition.startswith("source_") else FieldTestDataset
        )(frame)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_for(partition) and not weighted,
        sampler=balanced(frame) if weighted else None,
        num_workers=workers,
        prefetch_factor=1 if workers else None,
        generator=torch.Generator().manual_seed(42),
    )
