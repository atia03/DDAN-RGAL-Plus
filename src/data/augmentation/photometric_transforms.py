from torchvision.transforms import ColorJitter


def jitter() -> ColorJitter:
    return ColorJitter(brightness=0.2, contrast=0.2)
