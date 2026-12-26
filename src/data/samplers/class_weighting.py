import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def weights(train: pd.DataFrame) -> np.ndarray:
    if set(train.partition) != {"source_train"}:
        raise ValueError("Only source training rows allowed")
    count = np.bincount(train.class_index.astype(int), minlength=5)
    if len(count) != 5 or not count.all():
        raise ValueError("Missing or invalid source class")
    return len(train) / (5 * count)


def macro_f1(actual: list, predicted: list) -> float:
    if set(actual) != set(range(5)):
        raise ValueError("Incomplete five-class evaluation")
    return float(
        f1_score(actual, predicted, average="macro", labels=range(5), zero_division=0)
    )
