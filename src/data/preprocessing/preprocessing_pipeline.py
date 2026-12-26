from torchvision.transforms import Compose, ToTensor

from ..augmentation.augmentation_pipeline import augment
from ..augmentation.random_erasing import erase
from .image_decoder import decode
from .image_resize import resize
from .normalization import normalize
from .rgb_conversion import rgb


def pipeline(partition: str) -> Compose:
    train = partition in {"source_train", "target_adaptation"}
    return Compose(
        [
            decode,
            rgb,
            resize(),
            *(augment() if train else []),
            ToTensor(),
            normalize(),
            *([erase()] if train else []),
        ]
    )
