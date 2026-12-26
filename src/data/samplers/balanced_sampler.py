import pandas as pd
import torch

from .class_weighting import weights


def balanced(train: pd.DataFrame) -> torch.utils.data.WeightedRandomSampler:
    w = weights(train)[train.class_index.astype(int)]
    return torch.utils.data.WeightedRandomSampler(
        w, len(train), replacement=True, generator=torch.Generator().manual_seed(42)
    )
