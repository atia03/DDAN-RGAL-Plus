import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pandas as pd

from src.data.class_harmonization.label_registry import OUT
from src.data.validation.duplicate_resolution import resolve


def main() -> None:
    data = pd.read_csv(OUT / "mapped.csv", keep_default_na=False, dtype={"phash": str})
    resolved = resolve(data)
    resolved.to_csv(OUT / "resolved.csv", index=False)
    print(resolved.reason_code.value_counts())


if __name__ == "__main__":
    main()
