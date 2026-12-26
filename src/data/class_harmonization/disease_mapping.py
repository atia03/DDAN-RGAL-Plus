import pandas as pd

from .label_registry import NAMES, registry
from .mapping_validator import validate


def harmonize(frame: pd.DataFrame) -> pd.DataFrame:
    mapped = frame.merge(
        registry(), how="left", on=["dataset", "label"], validate="many_to_one"
    )
    validate(mapped)
    mapped.loc[mapped.decision != "include", "category"] = ""
    mapped["class_index"] = (
        mapped.category.map(dict(zip(NAMES, range(5)))).fillna(-1).astype(int)
    )
    return mapped
