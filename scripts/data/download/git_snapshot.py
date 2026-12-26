import hashlib
import subprocess
import sys
import time
import zipfile
import zlib
import struct
from pathlib import Path


def git(folder, *args, **kwargs):
    return subprocess.check_output(
        [
            "git",
            "-c",
            "safe.directory=" + folder.resolve().as_posix(),
            "-C",
            str(folder),
            *args,
        ],
        **kwargs,
    )


def members(folder, prefix):
    tree = git(folder, "ls-tree", "-rz", "HEAD", "--", prefix or ".")
    return {
        entry.split(b"\t", 1)[1].decode(): entry.split(b"\t", 1)[0].split()[2]
        for entry in tree.split(b"\0")
        if entry
    }


def digest(data):
    return (
        hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
        .hexdigest()
        .encode()
    )


def recover(part, expected, add):
    if not part.exists():
        return
    with part.open("rb") as stream:
        while len(header := stream.read(30)) == 30:
            magic, version, flags, method, _, _, crc, size, raw, n, m = struct.unpack(
                "<4s5H3I2H", header
            )
            if magic != b"PK\x03\x04" or flags & 8:
                break
            rel = stream.read(n).decode().split("/", 1)[-1]
            stream.seek(m, 1)
            if rel not in expected:
                stream.seek(size, 1)
                continue
            block = stream.read(size)
            if len(block) != size:
                break
            data = zlib.decompress(block, -15) if method == 8 else block
            add(rel, data)


def build(name):
    base = Path("datasets/metadata/source_registry")
    pv = name == "plantvillage"
    folder = base / ("pv_git" if pv else "pd_git")
    repo = "spMohanty/PlantVillage-Dataset" if pv else "pratikkayal/PlantDoc-Dataset"
    if not folder.exists():
        subprocess.check_call(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/" + repo + ".git",
                str(folder),
            ]
        )
    expected = members(folder, "raw/color" if pv else "")
    commit = git(folder, "rev-parse", "HEAD").strip()
    archive = base / (name + ".snapshot")
    with zipfile.ZipFile(archive, "a") as z:
        if z.comment and z.comment != commit:
            raise ValueError("Revision changed")
        z.comment = commit

        def add(rel, data):
            if digest(data) != expected[rel]:
                raise ValueError(rel)
            z.writestr("snapshot/" + rel, data)
            expected.pop(rel)

        for item in z.infolist():
            rel = item.filename.split("/", 1)[1]
            if digest(z.read(item)) != expected.pop(rel):
                raise ValueError(rel)
        recover(base / (name + ".part"), expected, add)
    print("Remaining", len(expected), flush=True)
    batch = 2500 if pv else 120
    paths = list(expected)
    for start in range(0, len(paths), batch):
        chunk = paths[start : start + batch]
        hashes = b"\n".join(expected[p] for p in chunk) + b"\n"
        for attempt in range(6):
            try:
                git(
                    folder,
                    "-c",
                    "fetch.negotiationAlgorithm=noop",
                    "fetch",
                    "--quiet",
                    "--no-tags",
                    "--no-write-fetch-head",
                    "--no-auto-maintenance",
                    "--recurse-submodules=no",
                    "--filter=blob:none",
                    "--stdin",
                    "origin",
                    input=hashes,
                    timeout=210,
                )
                break
            except subprocess.SubprocessError:
                if attempt == 5:
                    raise
                time.sleep(3)
        import io

        data = io.BytesIO(git(folder, "cat-file", "--batch", input=hashes))
        with zipfile.ZipFile(archive, "a") as z:
            for rel in chunk:
                length = int(data.readline().split()[-1])
                add(rel, data.read(length))
                assert data.read(1) == b"\n"
        print("Remaining", len(expected), flush=True)
    archive.rename(base / (name + ".zip"))


if __name__ == "__main__":
    build(sys.argv[1])
