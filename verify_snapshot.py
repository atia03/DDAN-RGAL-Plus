"""Validate the published snapshot without training or importing torch."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for name, expected in json.loads((root / "splits.sha256.json").read_text()).items():
    path = root / "datasets/splits/fixed42" / (name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(path)
results = root / "results"
with (results / "summary.csv").open() as f:
    summary = list(csv.DictReader(f))
if len({r["run"] for r in summary}) != 28 or len(summary) != 28:
    raise ValueError("Expected 28 unique completed runs")
for row in summary:
    folder = results / row["run"]
    with (folder / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    best = history[int(row["best_epoch"]) - 1]
    if (len(history) != int(row["epochs"]) or best["epoch"] != row["best_epoch"]
            or float(best["f1"]) != max(float(h["f1"]) for h in history)
            or best["f1"] != row["source_validation_macro_f1"]
            or best["accuracy"] != row["source_validation_accuracy"]):
        raise ValueError(folder)
print("Verified 8 split files and 28 source-validation summaries.")

