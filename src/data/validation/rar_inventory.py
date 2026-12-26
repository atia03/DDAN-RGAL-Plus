from pathlib import Path
import json, subprocess, tempfile, shutil
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from ...utils.file_management.checksum_utils import sha256
from .image_integrity import inspect_image
from ..class_harmonization.label_registry import ROOT


def extract_rar(archive: Path, cache: Path) -> None:
    meta = json.loads(archive.with_suffix(".json").read_text())
    if sha256(archive) != meta["content_details"]["sha256_hash"]:
        raise ValueError("Checksum mismatch")
    destination = ROOT / "datasets/raw/field_public" / archive.stem
    names = subprocess.check_output(
        ["tar", "-tf", str(archive)], text=True
    ).splitlines()
    for name in names:
        if Path(name).is_absolute() or ".." in Path(name).parts or ":" in name:
            raise ValueError(name)
    files = []
    with tempfile.TemporaryDirectory(dir=ROOT / "datasets/cache") as temp:
        subprocess.run(["tar", "-xf", str(archive), "-C", temp], check=True)
        for source in sorted(Path(temp).rglob("*")):
            if not source.is_file():
                continue
            if source.is_symlink() or not source.resolve().is_relative_to(
                Path(temp).resolve()
            ):
                raise ValueError(source)
            rel = source.relative_to(temp)
            path = destination / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                with source.open("rb") as src, path.open("xb") as out:
                    shutil.copyfileobj(src, out)
            if sha256(path) != sha256(source):
                raise ValueError(rel)
            if path.suffix.lower() in (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".webp",
            ):
                files.append(path)

    def check(path: Path) -> dict:
        return dict(
            path=path.relative_to(ROOT).as_posix(),
            dataset=archive.stem,
            partition="unsplit",
            label=path.parent.name,
            extension=path.suffix.lower(),
            original_relative_path=path.relative_to(destination).as_posix(),
            augmented=False,
            **inspect_image(path),
        )

    with ThreadPoolExecutor(3) as pool:
        df = pd.DataFrame(pool.map(check, files))
    df.to_csv(cache / (archive.stem + ".csv"), index=False)
    print(df.groupby(["label", "status"]).size())
