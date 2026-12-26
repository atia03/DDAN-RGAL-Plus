def shuffle_for(partition: str) -> bool:
    return partition in ("source_train", "target_adaptation")
