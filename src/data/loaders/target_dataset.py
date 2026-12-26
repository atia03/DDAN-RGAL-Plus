from pathlib import Path

from torch.utils.data import Dataset

from ..preprocessing.preprocessing_pipeline import pipeline
from .source_dataset import ROOT


class TargetDataset(Dataset):
    def __init__(self, manifest: Path):
        import csv

        with manifest.open(encoding="utf8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["sample_id", "path"]:
                raise ValueError("Use only the opaque adaptation manifest")
            self.paths = [ROOT / r["path"] for r in reader]
        if not self.paths or any(
            p.parent != ROOT / "datasets/intermediate/adaptation" for p in self.paths
        ):
            raise ValueError("Unexpected adaptation path")
        self.transform = pipeline("target_adaptation")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> object:
        return self.transform(self.paths[i])
