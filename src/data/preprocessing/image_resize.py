from torchvision.transforms import Resize


def resize() -> Resize:
    return Resize((224, 224), antialias=True)
