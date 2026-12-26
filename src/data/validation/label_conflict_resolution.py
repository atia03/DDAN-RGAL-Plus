import pandas as pd


def condition(row: object) -> str:
    text = row.label.lower().replace("_", " ")
    if row.category == "Healthy":
        return "healthy"
    for term in (
        "early blight",
        "late blight",
        "powdery mildew",
        "downy mildew",
        "bacterial spot",
        "septoria",
        "septora",
    ):
        if term in text:
            return term.replace("septora", "septoria")
    return row.label


def conflict_groups(frame: pd.DataFrame) -> set:
    duplicates = frame[frame.duplicate_group.duplicated(False)].copy()
    duplicates["clinical_key"] = [
        (r.crop, condition(r)) for r in duplicates.itertuples()
    ]
    counts = duplicates.groupby("duplicate_group").clinical_key.nunique()
    return set(counts[counts > 1].index)
