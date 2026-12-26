import concurrent.futures
import json
import sys
import time
import zipfile
from pathlib import Path

import requests

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from src.utils.file_management.checksum_utils import sha256

cache = root / "datasets/metadata/field_public"
cache.mkdir(exist_ok=True)
sources = {
    "nazirpur": ("74zvtzx9pr", "TOMATO_LEAF"),
    "cucumber": ("mb3vnhpk8z", "Dataset"),
    "potato": ("d5b3fzpw3g", "Potato Leaf"),
    "pakistan": ("3mbnb82mxd", "Tomato_Leaf"),
    "corn": ("vy629dngm8", "Corn leaf"),
    "pumpkin": ("4xcm6y3dns", "Dataset_Pumpkin"),
    "tomato": ("swtt5wy2pr", "Resize Dataset"),
    "wheat": ("th422bg4yd", "WheatLeafRust"),
}


def fetch(key: str) -> None:
    ident, prefix = sources[key]
    version = 2 if key == "pakistan" else 1
    path = cache / (key + (".rar" if key == "nazirpur" else ".zip"))
    tmp = path.with_suffix(".part")
    meta = path.with_suffix(".json")
    if key == "cucumber" and not meta.exists():
        meta.write_text(
            json.dumps(
                dict(
                    doi="10.17632/mb3vnhpk8z.1",
                    content_details=dict(
                        download_url="https://data.mendeley.com/public-api/zip/mb3vnhpk8z/download/1",
                        size=785502054,
                        checksum_basis="Local SHA256 with ZIP CRC and release byte length",
                    ),
                )
            )
        )
    if not meta.exists():
        r = requests.get(
            f"https://data.mendeley.com/public-api/datasets/{ident}/files?folder_id=root&version={version}",
            headers={"Accept": "application/vnd.mendeley-public-dataset.1+json"},
            timeout=45,
        )
        r.raise_for_status()
        entry = next(x for x in r.json() if x["filename"].startswith(prefix))
        entry["doi"] = "10.17632/" + ident + "." + str(version)
        meta.write_text(json.dumps(entry, indent=2))
    info = json.loads(meta.read_text())["content_details"]
    if key == "corn" and not path.exists():
        url = requests.get(
            info["download_url"].replace("public-files/", "public-api/"), timeout=30
        ).json()["url"]
        size = info["size"]
        step = 33554432

        def ranged(i: int) -> None:
            end = min(size, i + step)
            mark = cache / f"corn-{i}.ok"
            if mark.exists() and tmp.exists():
                return
            for trial in range(8):
                try:
                    with requests.get(
                        url,
                        headers={"Range": f"bytes={i}-{end - 1}"},
                        timeout=95,
                        stream=True,
                    ) as r:
                        if (
                            r.status_code != 206
                            or r.headers["Content-Range"]
                            != f"bytes {i}-{end - 1}/{size}"
                        ):
                            raise ValueError(r.status_code)
                        with tmp.open("r+b") as f:
                            f.seek(i)
                            for block in r.iter_content(524288):
                                f.write(block)
                            if f.tell() != end:
                                raise IOError("Partial range")
                    mark.touch()
                    return
                except (requests.RequestException, IOError):
                    if trial == 7:
                        raise
                    time.sleep(4)

        tmp.touch()
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            list(pool.map(ranged, range(0, size, step)))
        if sha256(tmp) != info["sha256_hash"]:
            raise ValueError("corn checksum")
        tmp.rename(path)
    for attempt in range(6):
        if path.exists():
            break
        start = tmp.stat().st_size if tmp.exists() else 0
        try:
            url = (
                info["download_url"]
                if key == "cucumber"
                else requests.get(
                    info["download_url"].replace("public-files/", "public-api/"),
                    timeout=30,
                ).json()["url"]
            )
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-"} if start else {},
                stream=True,
                timeout=100,
            ) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers["Content-Range"].startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Wrong range")
                with tmp.open("ab" if r.status_code == 206 else "wb") as out:
                    for block in r.iter_content(262144):
                        out.write(block)
            if key == "cucumber" and tmp.stat().st_size == info["size"]:
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip() is not None:
                        raise ValueError("Invalid ZIP CRC")
                info["sha256_hash"] = sha256(tmp)
                meta.write_text(
                    json.dumps(
                        dict(doi="10.17632/mb3vnhpk8z.1", content_details=info),
                        indent=2,
                    )
                )
            if (
                tmp.stat().st_size == info["size"]
                and sha256(tmp) == info["sha256_hash"]
            ):
                tmp.rename(path)
        except requests.RequestException as exc:
            print(key, type(exc).__name__, str(exc)[:70], flush=True)
            time.sleep(5)
    if not path.exists() or sha256(path) != info["sha256_hash"]:
        raise RuntimeError(key)
    if key == "nazirpur":
        return
    with zipfile.ZipFile(path) as z:
        print(key, len(z.namelist()), z.namelist()[:4], flush=True)


if __name__ == "__main__":
    from src.data.validation.field_inventory import unpack

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, sys.argv[1:] or sources))
    for key in sys.argv[1:] or sources:
        if not (cache / (key + ".csv")).exists():
            unpack(key)
    leaf = cache / "leaf-map.json"
    if not leaf.exists():
        import hashlib

        content = requests.get(
            "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf-map.json",
            timeout=60,
        ).content
        if (
            hashlib.sha1(
                b"blob " + str(len(content)).encode() + bytes([0]) + content
            ).hexdigest()
            != "cb04e3723d2ce15b0411483d71a60b5d536bc7f6"
        ):
            raise ValueError("Wrong leaf map")
        leaf.write_bytes(content)
