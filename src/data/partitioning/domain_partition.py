import pandas as pd

from .stratified_split import distribute, folds


def assign(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.rename(columns={"partition": "original_split"}).copy()
    frame["partition"] = "excluded"
    use = frame.reason_code == ""
    mixed = frame[use].groupby("group_id").dataset.nunique()
    frame.loc[use & frame.group_id.isin(mixed[mixed > 1].index), "reason_code"] = (
        "cross-domain candidate"
    )
    use = frame.reason_code == ""
    source = frame[use & (frame.dataset == "plantvillage")]
    split = distribute(source, [0.1, 0.1, 0.8])
    frame.loc[source.index, "partition"] = split.map(
        {0: "source_test", 1: "source_validation"}
    ).fillna("source_train")
    frame.loc[use & (frame.dataset == "cucumber"), "partition"] = "target_validation"
    field = use & frame.dataset.isin(["corn", "pumpkin", "tomato"])
    frame.loc[field, "partition"] = "field_test"
    doc = frame.dataset == "plantdoc"
    official = doc & (frame.original_split == "test")
    frame.loc[use & official, "partition"] = "plantdoc_benchmark"
    protect = (
        use & doc & ~official & frame.group_id.isin(frame.loc[official, "group_id"])
    )
    frame.loc[protect, "reason_code"] = "linked to benchmark"
    target = frame[(frame.reason_code == "") & doc & ~official]
    block = folds(target, 5)
    frame.loc[target.index, "partition"] = block.map({0: "target_validation"}).fillna(
        "target_adaptation"
    )
    frame.loc[use & frame.dataset.isin(["potato", "nazirpur"]), "partition"] = (
        "target_adaptation"
    )
    if ((frame.partition == "excluded") != (frame.reason_code != "")).any():
        raise ValueError("Incomplete partition policy")
    return frame
