import hashlib
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from ...utils.file_management.checksum_utils import sha256
from ..class_harmonization.label_registry import ROOT
from .image_integrity import inspect_image

CACHE = ROOT / "datasets/metadata/field_public"


def unpack(key: str) -> None:
    if key == "nazirpur":
        from .rar_inventory import extract_rar

        return extract_rar(CACHE / (key + ".rar"), CACHE)
    archive = CACHE / (key + ".zip")
    info = json.loads(archive.with_suffix(".json").read_text())
    if sha256(archive) != info["content_details"]["sha256_hash"]:
        raise ValueError("Source checksum mismatch")
    base = ROOT / "datasets/raw/field_public" / key
    rows = []
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            original = item.filename
            target = base / original
            if not target.resolve().is_relative_to(base.resolve()) or ":" in original:
                raise ValueError(original)
            if len(str(target)) > 245:
                target = target.with_name(
                    hashlib.sha256(original.encode()).hexdigest()[:32] + target.suffix
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = z.read(item)
            if not target.exists():
                with target.open("xb") as f:
                    f.write(payload)
            if target.read_bytes() != payload:
                raise IOError(target)
            if target.suffix.lower() not in {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".webp",
                ".tif",
                ".tiff",
            }:
                continue
            parts = original.split("/")
            split = next(
                (
                    p.lower()
                    for p in parts[:-1]
                    if p.lower()
                    in {
                        "train",
                        "val",
                        "test",
                        "valid",
                        "validation",
                        "training",
                        "testing",
                    }
                ),
                "unsplit",
            )
            augmented = bool(re.search(r"augment|/aug_|_aug[0-9_]", original, re.I))
            rows.append(
                dict(
                    path=target.relative_to(ROOT).as_posix(),
                    dataset=key,
                    partition=split,
                    label=parts[-3]
                    if key == "cucumber" and parts[-2] == "images"
                    else parts[-2],
                    extension=target.suffix.lower(),
                    original_relative_path=original,
                    augmented=augmented,
                )
            )
    print(key, len(rows), flush=True)

    def check(r: dict) -> dict:
        return dict(**r, **inspect_image(ROOT / r["path"]))

    with ThreadPoolExecutor(4) as pool:
        data = pd.DataFrame(pool.map(check, rows))
    data.to_csv(CACHE / (key + ".csv"), index=False)
    print(data.groupby(["label", "augmented", "status"]).size(), flush=True)


def combined() -> pd.DataFrame:
    base = ROOT / "datasets/metadata"
    data = pd.read_csv(
        base / "image_metadata/image_inventory.csv", dtype=str, keep_default_na=False
    )
    for source in ("sha256", "perceptual"):
        record = pd.read_csv(
            base / f"image_hashes/{source}_hashes.csv", dtype=str, keep_default_na=False
        )
        if not record.equals(data[record.columns]):
            raise ValueError("Original audit changed")
    data["augmented"] = False
    for k in ["width", "height", "bytes"]:
        data[k] = pd.to_numeric(data[k])
    frames = [data] + [
        pd.read_csv(CACHE / (k + ".csv"), dtype={"phash": str}, keep_default_na=False)
        for k in (
            "nazirpur",
            "corn",
            "pumpkin",
            "tomato",
            "pakistan",
            "wheat",
            "potato",
            "cucumber",
        )
    ]
    result = pd.concat(frames, ignore_index=True)
    result.loc[(result.dataset == "cucumber") & (result.label == "images"), "label"] = (
        "Leaves with disease"
    )
    return result


if __name__ == "__main__":
    for key in sys.argv[1:]:
        unpack(key)
