def compare(a, b):
    cross = a["dataset"] != b["dataset"]
    split = {a["partition"], b["partition"]} == {"train", "test"}
    return dict(
        left=a["path"],
        right=b["path"],
        cross_dataset=cross,
        train_test=split,
        different_label=a["label"] != b["label"],
    )
