import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from ..class_harmonization.exclusion_policy import exclusions
from ..class_harmonization.label_registry import OUT, ROOT
from ..partitioning.grouped_split import Groups
from .duplicate_detection import pairs
from .label_conflict_resolution import conflict_groups


@lru_cache(192)
def thumb(path: str) -> np.ndarray:
    im = cv2.imdecode(
        np.fromfile(ROOT / path, np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if im is None:
        from PIL import Image

        with Image.open(ROOT / path) as f:
            im = np.array(f.convert("RGB"))[:, :, ::-1]
    return cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)


def review(pair: dict) -> dict:
    if pair["kind"] == "exact":
        return dict(**pair, ssim=1.0, mae=0.0, decision="exact")
    a, b = thumb(pair["left"]), thumb(pair["right"])
    gray = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    score = structural_similarity(gray(a), gray(b), data_range=255)
    mae = float(cv2.absdiff(a, b).mean())
    decision = "confirmed" if score >= 0.97 and mae <= 5 else "candidate"
    return dict(**pair, ssim=score, mae=mae, decision=decision)


def resolve(data: pd.DataFrame) -> pd.DataFrame:
    data = data.reset_index(drop=True)
    data["reason_code"] = exclusions(data)
    lookup = dict(zip(data.path, data.index))
    if len(lookup) != len(data):
        raise ValueError("Repeated path")
    duplicate, related = Groups(len(data)), Groups(len(data))
    with ThreadPoolExecutor(4) as pool:
        results = pd.DataFrame(pool.map(review, pairs(data.to_dict("records"))))
    results.to_csv(OUT / "similarity_review.csv", index=False)
    for r in results.itertuples():
        a, b = lookup[r.left], lookup[r.right]
        if r.decision != "candidate":
            duplicate.join(a, b)
        if not data.augmented.iat[a] and not data.augmented.iat[b]:
            related.join(a, b)
    data["duplicate_group"] = duplicate.ids("D")
    leaf = json.loads(
        (ROOT / "datasets/metadata/field_public/leaf-map.json").read_text()
    )
    first = {}
    for r in data[data.dataset == "plantdoc"].itertuples():
        name = Path(r.original_relative_path).name.casefold()
        related.join(r.Index, first.setdefault(("plantdoc", name), r.Index))
    data["leaf_id"] = ""
    for r in data[data.dataset == "plantvillage"].itertuples():
        key = Path(r.path).stem.split("___")[-1].lower().strip()
        ids = [x for x in leaf.get(key, []) if x.startswith(r.label + ":::")]
        data.at[r.Index, "leaf_id"] = "|".join(ids)
        for ident in ids:
            related.join(r.Index, first.setdefault(ident, r.Index))
    data["group_id"] = related.ids("G")
    conflict = conflict_groups(data)
    data.loc[data.duplicate_group.isin(conflict), "reason_code"] = "conflicting labels"
    eligible = data[data.reason_code == ""].copy()
    eligible["priority"] = np.where(eligible.partition == "test", 0, 1)
    eligible = eligible.sort_values(["priority", "path"])
    redundant = eligible.duplicated("duplicate_group")
    data.loc[eligible.index[redundant], "reason_code"] = "duplicate"
    return data
