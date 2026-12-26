from torchvision.transforms import Normalize

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def normalize() -> Normalize:
    return Normalize(MEAN, STD)
