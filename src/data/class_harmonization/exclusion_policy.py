import pandas as pd


def exclusions(data: pd.DataFrame) -> pd.Series:
    reason = pd.Series("", index=data.index)
    reason.loc[data.decision != "include"] = data.decision
    reason.loc[data.dataset == "wheat"] = "masked wheat, auxiliary only"
    reason.loc[data.dataset == "pakistan"] = "external lineage under review"
    reason.loc[data.augmented] = "published augmentation"
    reason.loc[data.status != "valid"] = "invalid file"
    return reason
