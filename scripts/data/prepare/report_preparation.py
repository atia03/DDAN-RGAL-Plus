import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import openpyxl
import pandas as pd
import xlsxwriter
from dataset_figures import DEST, figures
from preparation_records import records

from src.data.class_harmonization.label_registry import NAMES, OUT, ROOT
from src.utils.file_management.checksum_utils import sha256

REPORT = ROOT / "reports/dataset/preparation"


def export_tables(names: list[str]) -> int:
    dest = REPORT / "manifests.xlsx"
    (OUT / "json").mkdir(exist_ok=True)
    expected = {}
    with xlsxwriter.Workbook(
        dest,
        {
            "constant_memory": True,
            "strings_to_urls": False,
            "strings_to_formulas": False,
        },
    ) as book:
        head = book.add_format(
            {"bold": True, "bg_color": "#18485C", "font_color": "white"}
        )
        for name in names:
            df = pd.read_csv(
                OUT / (name + ".csv"),
                keep_default_na=False,
                dtype={"phash": str, "sha256": str},
            )
            df.to_json(
                OUT / "json" / (name + ".json"),
                orient="records",
                force_ascii=False,
                double_precision=15,
            )
            sheet = book.add_worksheet(name)
            sheet.write_row(0, 0, df.columns, head)
            sheet.freeze_panes(1, 1)
            for j, k in enumerate(df):
                sheet.set_column(
                    j,
                    j,
                    48
                    if k
                    in (
                        "path",
                        "label",
                        "reason",
                        "left",
                        "right",
                        "source",
                        "original_relative_path",
                    )
                    else max(15, len(k) + 2),
                )
            for i, row in enumerate(df.itertuples(index=False, name=None), 1):
                sheet.write_row(i, 0, row)
            sheet.autofilter(0, 0, len(df), len(df.columns) - 1)
            expected[name] = len(df) + 1
    book = openpyxl.load_workbook(dest, read_only=True)
    if any(book[s].max_row != count for s, count in expected.items()):
        raise ValueError("Workbook row mismatch")
    book.close()
    return len(expected)


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "inventory.csv", keep_default_na=False)
    review = pd.read_csv(OUT / "similarity_review.csv")
    sources = records(df)
    provenance = pd.DataFrame(
        [dict(dataset=k, **v) for k, v in sources.items() if k in set(df.dataset)]
    )
    provenance.to_csv(OUT / "sources.csv", index=False)
    eligible = df[df.partition != "excluded"]
    by_set = pd.crosstab([df.dataset, df.partition], df.class_index).reindex(
        columns=[-1, *range(5)], fill_value=0
    )
    by_set.columns = ["Unmapped", *NAMES]
    by_set.to_csv(OUT / "dataset_partition_counts.csv")
    original = (
        df.groupby(["dataset", "label", "decision", "augmented", "partition"])
        .size()
        .rename("files")
        .reset_index()
    )
    original.to_csv(OUT / "source_label_counts.csv", index=False)
    sizes = (
        eligible.groupby(["partition", "category"])
        .group_id.nunique()
        .unstack(fill_value=0)
        .reindex(columns=NAMES)
    )
    sizes.to_csv(OUT / "support_groups.csv")
    grouped = (
        eligible.groupby(["dataset", "category"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=NAMES)
    )
    grouped.to_csv(OUT / "eligible_counts.csv")
    datasets = df.set_index("path").dataset
    review["dataset_a"] = review.left.map(datasets)
    review["dataset_b"] = review.right.map(datasets)
    cross = review[review.dataset_a != review.dataset_b]
    cross.to_csv(OUT / "cross_dataset.csv", index=False)
    from src.data.samplers.class_weighting import weights

    folds = []
    for i in range(1, 6):
        cv = pd.read_csv(OUT / f"cv_{i}.csv")
        w = weights(cv[cv.partition == "source_train"])
        for (part, idx), subset in cv.groupby(["partition", "class_index"]):
            folds.append(
                dict(
                    fold=i,
                    partition=part,
                    category=NAMES[idx],
                    files=len(subset),
                    groups=subset.group_id.nunique(),
                    training_weight=w[idx] if part == "source_train" else "",
                )
            )
    pd.DataFrame(folds).to_csv(OUT / "cv_support.csv", index=False)
    checks = {"cv_support": len(folds) == 50}
    from concurrent.futures import ThreadPoolExecutor

    def verify(row: tuple) -> bool:
        return sha256(ROOT / row[0]) == row[1]

    with ThreadPoolExecutor(6) as workers:
        checks["raw_sha256"] = all(workers.map(verify, zip(df.path, df.sha256)))
    for name in ("partition_checks", "loader_checks"):
        checks.update(json.loads((OUT / (name + ".json")).read_text()))
    checks["source_records"] = (
        set(df.dataset) == set(provenance.dataset)
        and provenance[["source", "license", "archive_sha256"]].notna().all().all()
    )
    checks["complete_tensor_counts"] = (
        json.loads((OUT / "tensor_counts.json").read_text())
        == eligible.partition.value_counts().to_dict()
    )
    checks["fully_covered_mapping"] = set(zip(df.dataset, df.label)) == set(
        zip(*[pd.read_csv(OUT / "mapping.csv")[k] for k in ("dataset", "label")])
    )
    checks["no_field_dataset_reuse"] = set(
        eligible[eligible.partition == "field_test"].dataset
    ).isdisjoint(eligible[eligible.partition != "field_test"].dataset)
    checks["no_unresolved_split_pairs"] = not (
        (
            review.left.map(df.set_index("path").partition)
            != review.right.map(df.set_index("path").partition)
        )
        & review.left.isin(eligible.path)
        & review.right.isin(eligible.path)
    ).any()
    checks["adaptation_alignment"] = {
        sha256(ROOT / p) for p in pd.read_csv(OUT / "target_adaptation.csv").path
    } == set(eligible[eligible.partition == "target_adaptation"].sha256)
    tables = figures(df, review)
    tables["Attribution"] = provenance
    tables["Groups"] = sizes
    tables["By collection"] = by_set
    tables["Cross domain"] = (
        cross.groupby(["dataset_a", "dataset_b", "decision"])
        .size()
        .rename("pairs")
        .to_frame()
    )
    with pd.ExcelWriter(
        REPORT / "figure_data.xlsx",
        engine="xlsxwriter",
        engine_kwargs={"options": {"strings_to_urls": False}},
    ) as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            sheet.set_column(0, len(table.columns) + 3, 24)
    book = openpyxl.load_workbook(REPORT / "figure_data.xlsx", read_only=True)
    checks["figure_data"] = (
        len(book.sheetnames) == len(tables)
        and all(
            (DEST / f"{key}.{fmt}").stat().st_size > 0
            for key in [p.stem for p in DEST.glob("*.png")]
            for fmt in ["png", "pdf", "svg", "tiff"]
        )
        and len(list(DEST.glob("*.png"))) == 9
    )
    book.close()
    sheets = export_tables(
        [
            "inventory",
            "mapping",
            "sources",
            "duplicate_groups",
            "duplicates",
            "conflicts",
            "excluded",
            "similarity_review",
            "cross_dataset",
            "source_train",
            "source_validation",
            "source_test",
            "target_adaptation",
            "target_validation",
            "field_test",
            "plantdoc_benchmark",
            "class_distribution",
            "class_weights",
            "dataset_partition_counts",
            "source_label_counts",
            "eligible_counts",
            "support_groups",
            "cv_support",
        ]
        + [f"cv_{i}" for i in range(1, 6)]
    )
    checks["manifest_readback"] = sheets == 28
    checks = {k: bool(v) for k, v in checks.items()}
    pd.DataFrame(list(checks.items()), columns=["check", "passed"]).to_csv(
        OUT / "verification.csv", index=False
    )
    details = dict(
        time=datetime.now(timezone.utc).isoformat(),
        python=sys.executable,
        files=len(df),
        eligible=len(eligible),
        raw_images=df.dataset.value_counts().to_dict(),
        status=df.status.value_counts().to_dict(),
        eligible_by_dataset=eligible.dataset.value_counts().to_dict(),
        eligible_categories=eligible.category.value_counts().to_dict(),
        partitions=eligible.partition.value_counts().to_dict(),
        excluded=df[df.reason_code != ""].reason_code.value_counts().to_dict(),
        pairs=review.decision.value_counts().to_dict(),
        cross_pairs=cross.decision.value_counts().to_dict(),
        duplicate_components=int(
            df[df.duplicate_group.duplicated(False)].duplicate_group.nunique()
        ),
        conflict_components=int(
            df[df.reason_code == "conflicting labels"].duplicate_group.nunique()
        ),
        known_leaf_ids=int((df.leaf_id != "").sum()),
        largest_component=int(eligible.group_id.value_counts().max()),
        verified_tensors=json.loads((OUT / "tensor_counts.json").read_text()),
        passed=sum(checks.values()),
        failed=len(checks) - sum(checks.values()),
        checks=checks,
        limitations=[
            "Group isolation applies to detected relationships. Missing leaf and site IDs limit guarantees.",
            "Disease and crop or camera source covary across independent collections. No original self-collected Field-Leaf.",
            "Healthy target validation uses cucumber. PlantDoc benchmark has four categories.",
            "Sampling is a diagnostic draw only. No model trained.",
        ],
        inventory_sha256=sha256(OUT / "inventory.csv"),
    )
    (REPORT / "verification.json").write_text(json.dumps(details, indent=2))
    with pd.ExcelWriter(REPORT / "verification.xlsx") as writer:
        pd.read_csv(OUT / "verification.csv").to_excel(
            writer, index=False, sheet_name="Checks"
        )
        pd.Series(details["verified_tensors"]).to_excel(
            writer, sheet_name="Processed tensors"
        )
        pd.Series(details["limitations"]).to_excel(writer, sheet_name="Limitations")
    print(json.dumps(details, indent=2))
    if not all(checks.values()):
        raise RuntimeError("Review verification failures")


if __name__ == "__main__":
    main()
