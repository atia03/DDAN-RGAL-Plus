import pandas as pd

from .stratified_split import folds


def cross_validation(data: pd.DataFrame) -> pd.DataFrame:
    source = data[data.partition.isin(["source_train", "source_validation"])].copy()
    source["fold"] = folds(source, 5, ensure_support=True)
    return source
