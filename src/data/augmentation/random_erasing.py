from torchvision.transforms import RandomErasing


def erase() -> RandomErasing:
    return RandomErasing(p=0.25, scale=(0.02, 0.20))
