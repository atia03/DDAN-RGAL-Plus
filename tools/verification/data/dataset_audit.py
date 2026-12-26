import json
import zipfile
import hashlib

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.validation.dataset_inventory import inventory
from src.data.validation.duplicate_detection import pairs
from src.data.validation.class_distribution import propose
from src.utils.file_management.checksum_utils import sha256

META = Path("datasets/metadata")
REG = META / "source_registry"
AUDIT = Path("datasets/audit")
REPORT = Path("reports/dataset")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, pd.DataFrame):
        data.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=int), encoding="utf8"
        )


def sources():
    records = {}
    for name in ("plantdoc", "plantvillage"):
        record = json.loads((REG / (name + ".json")).read_text())
        record["raw_path"] = "datasets/raw/" + name
        if name == "plantdoc":
            record.update(
                license="CC BY 4.0",
                license_source=record["repository"]
                + "/blob/"
                + record["commit"]
                + "/LICENSE.txt",
                metadata={
                    p.name: sha256(p)
                    for p in Path(record["raw_path"]).iterdir()
                    if p.is_file()
                },
            )
        else:
            record.update(
                license="CC BY-SA 3.0 per author dataset card",
                license_source="https://huggingface.co/datasets/mohanty/PlantVillage",
            )
        records[name] = record
    records["field_leaf"] = json.loads((REG / "field_leaf_candidates.json").read_text())
    save(REG / "dataset_sources.json", records)
    return records


def workbook(tables):
    dest = REPORT / "statistics/dataset_statistics.xlsx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(
        dest,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as writer:
        header = writer.book.add_format(
            dict(bold=True, font_color="white", bg_color="#14534A", valign="vcenter")
        )
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            sheet.set_row(0, 24)
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for col, title in enumerate(frame.columns):
                sheet.write(0, col, title, header)
                sheet.set_column(
                    col,
                    col,
                    min(
                        68,
                        max(
                            14,
                            len(title) + 3,
                            max(map(len, frame[title].astype(str)), default=0) + 2,
                        ),
                    ),
                )


def main():
    os.chdir(ROOT)
    registry = sources()
    registry["plantdoc"]["alias_manifest"] = (REG / "plantdoc_aliases.json").as_posix()
    registry["plantdoc"]["edition"] = (
        "Cropped-PlantDoc classification. Includes README, license and example montage outside image counts."
    )
    registry["plantvillage"]["edition"] = "raw/color only"
    rows = inventory()
    aliases = json.loads((REG / "plantdoc_aliases.json").read_text())
    for row in rows:
        row["original_relative_path"] = aliases.get(
            row["path"],
            Path(row["path"])
            .relative_to(registry[row["dataset"]]["raw_path"])
            .as_posix(),
        )
    for name in ("plantdoc", "plantvillage"):
        subset = registry[name]
        actual = {
            r["original_relative_path"]: r["sha256"]
            for r in rows
            if r["dataset"] == name
        }
        actual.update(subset.get("metadata", {}))
        with zipfile.ZipFile(REG / (name + ".zip")) as archive:
            expected = {}
            for item in archive.infolist():
                if item.is_dir():
                    continue
                rel = item.filename.split("/", 1)[1]
                if name == "plantvillage" and not rel.startswith("raw/color/"):
                    continue
                expected[rel.removeprefix("raw/color/")] = hashlib.sha256(
                    archive.read(item)
                ).hexdigest()
        if expected != actual or len(expected) != subset["files"]:
            raise ValueError("Archive mismatch " + name)
        subset["verified_archive_members"] = len(actual)
        subset["windows_aliases"] = len(aliases) if name == "plantdoc" else 0
    save(REG / "dataset_sources.json", registry)
    data = pd.DataFrame(rows)
    save(META / "image_metadata/image_inventory.csv", data)
    for name, key in [("sha256", "sha256"), ("perceptual", "phash")]:
        save(META / f"image_hashes/{name}_hashes.csv", data[["path", key]])
    problems = data[data.status != "valid"]
    review = data[
        (data["mode"] != "RGB")
        | (data.label == "")
        | (data.status != "valid")
        | ((data.format != "JPEG") & data.extension.isin([".jpg", ".jpeg"]))
    ]
    save(AUDIT / "data_provenance/image_review.csv", review)
    save(AUDIT / "data_provenance/problem_files.csv", problems)
    print(data.groupby(["dataset", "status"]).size(), flush=True)
    matches = pd.DataFrame(
        pairs(rows),
        columns=[
            "kind",
            "distance",
            "left",
            "right",
            "cross_dataset",
            "train_test",
            "different_label",
        ],
    )
    cross = matches[matches.cross_dataset.astype(bool)]
    leak = matches[matches.train_test.astype(bool)]
    save(AUDIT / "duplicates/exact_duplicates.csv", matches[matches.kind == "exact"])
    save(
        AUDIT / "duplicates/near_duplicate_candidates.csv",
        matches[matches.kind == "near"],
    )
    save(AUDIT / "cross_domain_overlap/cross_dataset_overlap.csv", cross)
    save(AUDIT / "split_integrity/train_test_pairs.csv", leak)
    splits = dict(
        plantdoc=data[data.dataset == "plantdoc"].partition.value_counts().to_dict(),
        plantvillage="No split in raw/color. Separate SVM tree excluded.",
        train_test_pairs={k: int((leak.kind == k).sum()) for k in ("exact", "near")},
        cross_dataset_pairs={
            k: int((cross.kind == k).sum()) for k in ("exact", "near")
        },
        interpretation="Exact train/test matches leak identical bytes. Near pairs require visual review. Cross-domain reuse risks bias. No partitions changed.",
    )
    save(AUDIT / "split_integrity/split_integrity.json", splits)
    classes = data.groupby(["dataset", "label"]).size().rename("files").reset_index()
    for part in ("train", "test", "unsplit"):
        classes[part] = [
            int(
                (
                    (data.dataset == d) & (data.label == l) & (data.partition == part)
                ).sum()
            )
            for d, l in zip(classes.dataset, classes.label)
        ]
    mapping = classes[["dataset", "label"]].copy()
    mapping[["crop", "category", "decision", "reason"]] = [
        propose(d, l) for d, l in zip(classes.dataset, classes.label)
    ]
    save(AUDIT / "class_balance/class_distribution.csv", classes)
    save(AUDIT / "class_balance/proposed_mapping.csv", mapping)
    dims = (
        data.groupby(["dataset", "width", "height", "mode", "format"], dropna=False)
        .size()
        .rename("files")
        .reset_index()
    )
    summaries = []
    details = {}
    for name, group in data.groupby("dataset"):
        counts = group.label.value_counts()
        hashes = group[group.bytes > 0].sha256.value_counts()
        subset = mapping[mapping.dataset == name]
        crops = sorted(subset.crop.unique())
        partitions = {
            part: sorted(set(counts.index) - set(frame.label))
            for part, frame in group.groupby("partition")
        }
        crop_only = subset.reason.str.startswith("Crop only")
        details[name] = dict(
            condition_specific_labels=sorted(
                subset.loc[~crop_only & (subset.category != "Healthy"), "label"]
            ),
            crop_only_labels=sorted(subset.loc[crop_only, "label"]),
            label_variants=[
                label
                for label in counts.index
                if label.endswith("_")
                or "  " in label
                or "Soyabean" in label
                or "Haunglongbing" in label
            ],
            crops=crops,
            classes=counts.to_dict(),
            dimensions_unique=len(
                group[["width", "height"]].dropna().drop_duplicates()
            ),
            modes=group["mode"].value_counts().to_dict(),
            formats=group.format.value_counts().to_dict(),
            missing_partition_labels=partitions,
            status=group.status.value_counts().to_dict(),
            labels_by_decision=subset.decision.value_counts().to_dict(),
        )
        summaries.append(
            dict(
                dataset=name,
                files=len(group),
                valid=int((group.status == "valid").sum()),
                corrupt=int((group.status == "corrupt").sum()),
                unsupported=int((group.status == "unsupported").sum()),
                empty=int((group.status == "empty").sum()),
                bytes=int(group.bytes.sum()),
                classes=len(counts),
                crop_groups=len(crops),
                min_class=int(counts.min()),
                max_class=int(counts.max()),
                imbalance=float(counts.max() / counts.min()),
                exact_groups=int((hashes > 1).sum()),
                redundant_files=int((hashes - 1).sum()),
                missing_labels=int((group.label == "").sum()),
            )
        )
    summary = dict(
        total_image_bytes=int(data.bytes.sum()),
        total_raw_bytes=sum(
            p.stat().st_size
            for k in ("plantdoc", "plantvillage")
            for p in (Path("datasets/raw") / k).rglob("*")
            if p.is_file()
        ),
        datasets=summaries,
        manuscript_reference={
            "plantvillage": 54306,
            "plantdoc": 2598,
            "field_leaf": 12500,
        },
        all_labels_unmodified=True,
        details=details,
        pairs=matches.kind.value_counts().to_dict(),
        splits=splits,
    )
    save(META / "dataset_statistics/dataset_statistics.json", summary)
    provenance = dict(
        time=datetime.now(timezone.utc).isoformat(),
        python=sys.executable,
        sources=registry,
        inventory_sha256=sha256(META / "image_metadata/image_inventory.csv"),
        scope="Original class tree only. Root documentation and example montage excluded. No image modification or partitioning.",
    )
    save(AUDIT / "data_provenance/dataset_provenance.json", provenance)
    report = dict(
        **summary,
        provenance=provenance,
        method="Pillow verify and full load. SHA-256 nonempty file pairs. 64-bit ImageHash pHash, Hamming distance <=4 excluding byte-identical pairs. Five disjoint blocks guarantee recall within threshold. Similarity alone does not prove common origin.",
        problems=problems.to_dict("records"),
        proposal=mapping.to_dict("records"),
        label_review="Preserve source spelling. Soyabean and Soybean denote the same crop. Bell_pepper and Pepper,_bell refer to bell pepper. Review crop-only and generic disease labels. Healthy background and field provenance are unverified.",
    )
    save(REPORT / "integrity/dataset_integrity_report.json", report)
    workbook(
        {
            "Dataset summaries": pd.DataFrame(summaries),
            "Class distributions": classes,
            "Image dimensions": dims,
            "Corrupted files": problems,
            "Image review": review,
            "Duplicate candidates": matches,
            "Cross-domain overlap": cross,
            "Train-test overlap": leak,
            "Proposed mapping": mapping,
            "Source information": pd.DataFrame(
                [dict(dataset=k, **v) for k, v in registry.items()]
            ),
            "Field candidates": pd.DataFrame(registry["field_leaf"]["candidates"]),
        }
    )
    print(json.dumps([summaries, summary["pairs"], splits], indent=2))


if __name__ == "__main__":
    main()
