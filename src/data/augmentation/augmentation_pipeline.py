from .gaussian_blur import blur
from .geometric_transforms import geometry
from .photometric_transforms import jitter


def augment() -> list:
    return [*geometry(), jitter(), blur()]
