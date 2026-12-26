from collections.abc import Iterator

from torch.utils.data import DataLoader


def paired(source: DataLoader, target: DataLoader) -> Iterator:
    return zip(source, target)
