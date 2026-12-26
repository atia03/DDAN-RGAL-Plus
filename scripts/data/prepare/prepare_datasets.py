import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    for name in [
        "prepare/harmonize_labels",
        "prepare/resolve_duplicates",
        "prepare/create_partitions",
        "validate/validate_partitions",
        "validate/validate_dataloaders",
        "prepare/report_preparation",
    ]:
        subprocess.run(
            [sys.executable, "-s", "-u", f"scripts/data/{name}.py"],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
