import pandas as pd


def isolated(data: pd.DataFrame) -> bool:
    eligible = data[data.partition != "excluded"]
    return (
        all(
            eligible.groupby(k).partition.nunique().max() == 1
            for k in ("group_id", "duplicate_group", "sha256")
        )
        and not eligible.augmented.any()
        and eligible.path.is_unique
    )
