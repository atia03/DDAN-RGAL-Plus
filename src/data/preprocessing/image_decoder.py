from pathlib import Path

from PIL import Image


def decode(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.copy()
    except OSError as e:
        raise OSError(f"Cannot decode {path}") from e
