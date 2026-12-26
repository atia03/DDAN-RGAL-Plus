import json
import hashlib
import re
import os
import time
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
from sys import path

path.insert(0, str(ROOT))
from src.utils.file_management.checksum_utils import sha256


def acquire(name, repo, prefix):
    folder = Path("datasets/metadata/source_registry")
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (name + ".zip")

    url = f"https://codeload.github.com/{repo}/zip/refs/heads/master"
    if not archive.exists():
        from git_snapshot import build

        build(name)
    dest = Path("datasets/raw") / name
    with zipfile.ZipFile(archive) as z:
        commit = z.comment.decode()
        print(commit, flush=True)
        count = 0
        original = {}
        used = set()
        for item in z.infolist():
            if item.is_dir():
                continue
            rel = item.filename.split("/", 1)[1]
            if prefix and not rel.startswith(prefix):
                continue
            source = rel[len(prefix) :]
            target = dest / source
            if (
                re.search(r'[<>:"|?*]', target.name)
                or len(str(target.resolve())) > 245
                or str(target).casefold() in used
                or target.name.endswith((" ", "."))
            ):
                key = hashlib.sha256(source.encode()).hexdigest()
                target = target.with_name("archive_" + key + target.suffix)
                original[target.as_posix()] = source
            if str(target).casefold() in used:
                raise ValueError(source)
            used.add(str(target).casefold())
            if not target.resolve().is_relative_to(dest.resolve()) or ":" in str(
                target
            ):
                raise ValueError(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(item)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(str(target))
            else:
                with target.open("xb") as out:
                    out.write(data)
            if target.read_bytes() != data:
                raise IOError(str(target))
            count += 1
        (folder / (name + "_aliases.json")).write_text(json.dumps(original, indent=2))
        info = dict(
            repository="https://github.com/" + repo,
            download=url,
            retrieval="GitHub codeload partial plus Git blob fetch. Local ZIP snapshot verified by Git object ID."
            if z.namelist()[0].startswith("snapshot/")
            else "GitHub codeload ZIP",
            revision_url="https://github.com/" + repo + "/tree/" + commit,
            archive_path=archive.as_posix(),
            commit=commit,
            subset=prefix or "classification repository",
            files=count,
            archive_sha256=sha256(archive),
            archive_bytes=archive.stat().st_size,
            acquired_utc=time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(archive.stat().st_mtime)
            ),
        )
        (folder / (name + ".json")).write_text(json.dumps(info, indent=2))
        print(info)


if __name__ == "__main__":
    acquire("plantvillage", "spMohanty/PlantVillage-Dataset", "raw/color/")
