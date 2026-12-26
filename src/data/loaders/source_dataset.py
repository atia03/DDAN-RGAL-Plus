from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from ..preprocessing.preprocessing_pipeline import pipeline

ROOT = Path(__file__).resolve().parents[3]


class SourceDataset(Dataset):
    allowed = {"source_train", "source_validation", "source_test"}

    def __init__(self, frame: pd.DataFrame):
        if (
            frame.empty
            or frame.partition.nunique() != 1
            or frame.partition.iloc[0] not in self.allowed
        ):
            raise ValueError("Invalid partition")
        self.paths = [ROOT / p for p in frame.path]
        self.labels = frame.class_index.astype(int).tolist()
        self.transform = pipeline(frame.partition.iloc[0])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple:
        return self.transform(self.paths[i]), self.labels[i]
