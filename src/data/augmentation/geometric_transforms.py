from torchvision.transforms import (
    InterpolationMode,
    RandomHorizontalFlip,
    RandomRotation,
)


def geometry() -> list:
    return [
        RandomRotation(30, interpolation=InterpolationMode.BILINEAR),
        RandomHorizontalFlip(0.5),
    ]
