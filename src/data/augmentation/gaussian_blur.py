from torchvision.transforms import GaussianBlur


def blur() -> GaussianBlur:
    return GaussianBlur(3, (0.1, 2.0))
