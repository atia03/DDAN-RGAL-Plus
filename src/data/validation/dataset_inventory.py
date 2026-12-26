from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .image_integrity import inspect_image


def inspect_path(path):
    dataset, *parts = path.relative_to("datasets/raw").parts
    split = parts[0] if dataset == "plantdoc" else "unsplit"
    label = parts[-2] if len(parts) == (3 if dataset == "plantdoc" else 2) else ""
    return dict(
        dataset=dataset,
        partition=split,
        label=label,
        path=path.as_posix(),
        extension=path.suffix.lower(),
        **inspect_image(path),
    )


def inventory():
    files = []
    for name in ["plantdoc", "plantvillage"]:
        folder = Path("datasets/raw") / name
        for p in folder.rglob("*"):
            if p.is_file() and not (
                name == "plantdoc"
                and p.parent == folder
                and p.name in {"LICENSE.txt", "README.md", "PlantDoc_Examples.png"}
            ):
                files.append(p)
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(inspect_path, sorted(files)))
