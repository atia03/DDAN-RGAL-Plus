from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets/splits/fixed42"
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = ROOT / "configs/datasets"
NAMES = ["Rust", "Blight", "Mildew", "Spot", "Healthy"]


def registry() -> pd.DataFrame:
    return pd.DataFrame(
        yaml.safe_load((CONFIG / "class_mapping.yaml").read_text(encoding="utf8"))[
            "decisions"
        ]
    )
