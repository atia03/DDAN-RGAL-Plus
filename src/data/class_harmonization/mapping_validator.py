import pandas as pd

from .label_registry import NAMES


def validate(data: pd.DataFrame) -> None:
    if not data.decision.isin(["include", "exclude", "ambiguous"]).all():
        raise ValueError("Unaudited source label")
    selected = data.decision == "include"
    if not data.loc[selected, "category"].isin(NAMES).all():
        raise ValueError("Unknown class")
    if ((data.dataset == "plantdoc") & (data.category == "Healthy") & selected).any():
        raise ValueError("Undocumented health")
