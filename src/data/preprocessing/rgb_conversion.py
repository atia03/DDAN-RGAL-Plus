from PIL import Image


def rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")
