import pandas as pd

from ..class_harmonization.label_registry import OUT
from ..partitioning.cross_validation import cross_validation
from ..partitioning.domain_partition import assign
from ..partitioning.leakage_validator import isolated


def check_partitions(frame: pd.DataFrame) -> dict:
    eligible = frame[frame.partition != "excluded"]
    source = eligible[eligible.partition.isin(["source_train", "source_validation"])]
    forbidden = eligible[
        ~eligible.partition.isin(["source_train", "source_validation"])
    ]
    cv = cross_validation(frame)
    checks = {
        "protected_groups": isolated(frame),
        "seed_42": assign(
            pd.read_csv(OUT / "resolved.csv", keep_default_na=False)
        ).partition.equals(frame.partition),
        "indices": eligible.class_index.isin(range(5)).all(),
        "no_heldout_training": not set(forbidden.group_id) & set(source.group_id)
        and not set(eligible[eligible.partition == "target_adaptation"].group_id)
        & set(
            eligible[
                eligible.partition.str.contains("test|benchmark|validation")
            ].group_id
        ),
        "label_quarantine": not eligible.reason_code.any()
        and not set(eligible.duplicate_group)
        & set(frame.loc[frame.reason_code == "conflicting labels", "duplicate_group"]),
        "cv_isolation": not set(cv.group_id) & set(forbidden.group_id)
        and cv.groupby("group_id").fold.nunique().max() == 1,
    }
    for i in range(5):
        fold = pd.read_csv(OUT / f"cv_{i + 1}.csv")
        checks[f"fold_{i + 1}"] = (
            set(fold.path) == set(source.path)
            and fold[fold.partition == "source_validation"]
            .groupby("class_index")
            .group_id.nunique()
            .min()
            >= 2
            and fold.groupby("group_id").partition.nunique().max() == 1
            and set(fold[fold.partition == "source_validation"].path)
            == set(cv[cv.fold == i].path)
        )
    return {k: bool(v) for k, v in checks.items()}
