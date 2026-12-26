from PIL import Image
import imagehash
from src.utils.file_management.checksum_utils import sha256


def inspect_image(path):
    size = path.stat().st_size
    result = dict(
        bytes=size,
        sha256=sha256(path),
        format="",
        mode="",
        channels="",
        width=None,
        height=None,
        phash="",
        status="empty",
        error="",
    )
    if not size:
        return result
    try:
        with Image.open(path) as im:
            result.update(
                format=im.format,
                mode=im.mode,
                channels=len(im.getbands()),
                width=im.width,
                height=im.height,
            )
            im.verify()
        with Image.open(path) as im:
            im.load()
            result.update(phash=str(imagehash.phash(im)), status="valid")
    except Exception as error:
        result.update(
            status="corrupt"
            if path.suffix.lower() in Image.registered_extensions()
            else "unsupported",
            error=str(error),
        )
    return result
