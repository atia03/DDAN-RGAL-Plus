import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pandas as pd

from src.data.class_harmonization.label_registry import NAMES, OUT, ROOT
from src.data.partitioning.cross_validation import cross_validation
from src.data.partitioning.domain_partition import assign
from src.data.partitioning.leakage_validator import isolated
from src.data.samplers.class_weighting import weights
from src.utils.file_management.checksum_utils import sha256


def main() -> None:
    data = assign(
        pd.read_csv(OUT / "resolved.csv", keep_default_na=False, dtype={"phash": str})
    )
    if not isolated(data):
        raise ValueError("Partition leakage")
    data.to_csv(OUT / "inventory.csv", index=False)
    data[data.duplicate_group.duplicated(False)].to_csv(
        OUT / "duplicate_groups.csv", index=False
    )
    for reason, name in [
        ("duplicate", "duplicates"),
        ("conflicting labels", "conflicts"),
    ]:
        data[data.reason_code == reason].to_csv(OUT / (name + ".csv"), index=False)
    for part, frame in data.groupby("partition"):
        if part == "target_adaptation":
            dest = ROOT / "datasets/intermediate/adaptation"
            dest.mkdir(exist_ok=True, parents=True)
            records = []
            for r in frame.itertuples():
                code = hashlib.sha256(("public-adapt:" + r.sha256).encode()).hexdigest()
                target = dest / (code + ".img")
                if not target.exists():
                    shutil.copyfile(ROOT / r.path, target)
                if sha256(target) != r.sha256:
                    raise IOError(target)
                records.append(
                    dict(sample_id=code, path=target.relative_to(ROOT).as_posix())
                )
            frame = pd.DataFrame(records).sort_values("sample_id")
        frame.to_csv(OUT / (part + ".csv"), index=False)
    cv = cross_validation(data)
    for i in range(5):
        fold = cv.copy()
        fold["partition"] = "source_train"
        fold.loc[fold.fold == i, "partition"] = "source_validation"
        fold.to_csv(OUT / f"cv_{i + 1}.csv", index=False)
    train = data[data.partition == "source_train"]
    pd.DataFrame(dict(category=NAMES, weight=weights(train))).to_csv(
        OUT / "class_weights.csv", index=False
    )
    dist = pd.crosstab(data.partition, data.category).reindex(
        columns=NAMES, fill_value=0
    )
    dist.to_csv(OUT / "class_distribution.csv")
    print(dist)
    print(data.groupby(["dataset", "partition"]).size())


if __name__ == "__main__":
    main()
