import numpy as np
import pandas as pd


def distribute(
    data: pd.DataFrame,
    ratios: list[float],
    seed: int = 42,
    ensure_support: bool = False,
) -> pd.Series:
    if not np.isclose(sum(ratios), 1) or min(ratios) <= 0:
        raise ValueError(ratios)
    groups = pd.crosstab(data.group_id, data.class_index)
    rng = np.random.default_rng(seed)
    counts = groups.to_numpy()
    order = np.lexsort((rng.random(len(groups)), -counts.sum(axis=1)))
    goal = np.outer(ratios, counts.sum(axis=0))
    remaining = goal.copy()
    choices = np.full(len(groups), -1, dtype=int)
    if ensure_support:
        for k in range(counts.shape[1]):
            pure = [
                i
                for i in order[::-1]
                if counts[i, k] > 0 and np.count_nonzero(counts[i]) == 1
            ]
            quota = len(pure) // (2 * len(ratios))
            if quota < 2:
                raise ValueError("Insufficient independent components")
            for i, pos in enumerate(pure[: quota * len(ratios)]):
                fold = i % len(ratios)
                choices[pos] = fold
                remaining[fold] -= counts[pos]
    for pos in order:
        if choices[pos] >= 0:
            continue
        vector = counts[pos]
        reduction = ((2 * remaining - vector) * vector / goal.sum(axis=0)).sum(axis=1)
        chosen = int(np.argmax(reduction + rng.random(len(goal)) * 1e-12))
        choices[pos] = chosen
        remaining[chosen] -= vector
    if (goal - remaining < 0.5).any():
        raise ValueError("Missing stratum")
    return data.group_id.map(dict(zip(groups.index, choices)))


def folds(
    data: pd.DataFrame, n: int, seed: int = 42, ensure_support: bool = False
) -> pd.Series:
    return distribute(data, [1 / n] * n, seed, ensure_support)
