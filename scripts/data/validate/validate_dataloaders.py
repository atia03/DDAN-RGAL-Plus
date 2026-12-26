import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main() -> None:
    import pandas as pd

    from src.data.class_harmonization.label_registry import OUT
    from src.data.validation.preprocessing_validation import all_tensors, functional

    frame = pd.read_csv(OUT / "inventory.csv", keep_default_na=False)
    checks = functional(frame)
    print(checks, flush=True)
    checks.update(all_tensors(frame))
    (OUT / "loader_checks.json").write_text(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise RuntimeError("Loader checks failed")


if __name__ == "__main__":
    main()
