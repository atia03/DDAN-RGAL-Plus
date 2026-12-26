import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pandas as pd

from src.data.class_harmonization.label_registry import OUT
from src.data.validation.partition_integrity import check_partitions


def main() -> None:
    checks = check_partitions(pd.read_csv(OUT / "inventory.csv", keep_default_na=False))
    (OUT / "partition_checks.json").write_text(json.dumps(checks, indent=2))
    print(checks)
    if not all(checks.values()):
        raise RuntimeError("Partition validation failed")


if __name__ == "__main__":
    main()
