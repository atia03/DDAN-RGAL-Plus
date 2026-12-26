import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

from src.data.class_harmonization.label_registry import NAMES, ROOT
from src.data.samplers.balanced_sampler import balanced

DEST = ROOT / "reports/dataset/preparation/figures"
COLORS = ["#994820", "#276589", "#697434", "#86538c", "#008476", "#d5a039", "#576171"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b6c2c1",
        "text.color": "#173945",
        "axes.labelcolor": "#173945",
        "xtick.color": "#173945",
        "ytick.color": "#173945",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def export(fig: plt.Figure, key: str, title: str, note: str) -> None:
    fig.text(0.04, 0.94, title, fontsize=17, fontweight="bold")
    fig.text(0.04, 0.885, note, fontsize=10)
    for fmt in ["png", "pdf", "svg", "tiff"]:
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}
        fig.savefig(DEST / f"{key}.{fmt}", dpi=300, facecolor="white", **options)
    plt.close(fig)


def chart(
    key: str,
    table: pd.DataFrame,
    title: str,
    note: str,
    ylabel: str = "Images",
    stack: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 6))
    fig.subplots_adjust(top=0.77, bottom=0.24, left=0.10, right=0.97)
    table.plot.bar(
        ax=ax,
        color=COLORS if len(table.columns) > 2 else ["#476780", "#009886"],
        stacked=stack,
        width=0.77,
        rot=22,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8e7")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=5, frameon=False, fontsize=9
    )
    if not stack:
        for group in ax.containers:
            ax.bar_label(group, padding=2, fontsize=8, fmt="%.0f")
        ax.margins(y=0.17)
    plt.setp(ax.get_xticklabels(), ha="right")
    export(fig, key, title, note)


def figures(data: pd.DataFrame, review: pd.DataFrame) -> dict:
    DEST.mkdir(exist_ok=True, parents=True)
    active = data[data.partition != "excluded"]
    counts = (
        pd.concat([data.dataset.value_counts(), active.dataset.value_counts()], axis=1)
        .fillna(0)
        .astype(int)
    )
    counts.columns = ["Downloaded files", "Eligible"]
    chart(
        "01_counts",
        counts,
        "Acquired and eligible files",
        "Downloaded totals include publisher augmentations and material retained for provenance review.",
    )
    classes = pd.crosstab(active.dataset, active.category).reindex(
        columns=NAMES, fill_value=0
    )
    chart(
        "02_categories",
        classes,
        "Disease categories by collection",
        "Eligible files only. A blank segment indicates no support for that category.",
        stack=True,
    )

    def domain(part: str) -> str:
        if part.startswith("source"):
            return "Source"
        if part == "field_test":
            return "Field holdout"
        if part == "plantdoc_benchmark":
            return "PlantDoc benchmark"
        return "Target development"

    domains = pd.crosstab(active.partition.map(domain), active.category).reindex(
        columns=NAMES, fill_value=0
    )
    chart(
        "03_domains",
        domains,
        "Domain composition",
        "Target development combines adaptation and validation. Held-out collections remain separate.",
        stack=True,
    )
    splits = pd.crosstab(active.partition, active.category).reindex(
        columns=NAMES, fill_value=0
    )
    chart(
        "04_partitions",
        splits,
        "Fixed partitions",
        "Seed 42. The PlantDoc benchmark has no verified Healthy class.",
        stack=True,
    )
    omitted = (
        data[data.partition == "excluded"]
        .reason_code.value_counts()
        .to_frame("Excluded files")
    )
    chart(
        "05_exclusions",
        omitted,
        "Reasons for exclusion",
        "Each omitted file is counted once. Conflict quarantine takes precedence over other reasons.",
    )
    duplicate = review.decision.value_counts().to_frame("Image pairs")
    chart(
        "05b_duplicates",
        duplicate,
        "Duplicate screening",
        "Exact uses SHA-256. Confirmed uses structural and color thresholds. Candidates remain unconfirmed.",
        ylabel="Pairs",
    )
    bins = [0, 224, 256, 512, 1024, 2048, 4096, np.inf]
    resolution = pd.crosstab(
        pd.cut(
            data[["width", "height"]].max(axis=1),
            bins,
            labels=[
                "1-224",
                "225-256",
                "257-512",
                "513-1024",
                "1025-2048",
                "2049-4096",
                ">4096",
            ],
        ),
        data.dataset,
    )
    chart(
        "06_resolution",
        resolution,
        "Stored image dimensions",
        "Longer edge in pixels, before resizing. Includes publisher augmentations.",
        stack=True,
    )
    train = active[active.partition == "source_train"].reset_index(drop=True)
    sampled = train.iloc[list(balanced(train))]
    sampling = pd.concat(
        [train.category.value_counts(), sampled.category.value_counts()], axis=1
    ).reindex(NAMES)
    sampling.columns = ["Unique training rows", "Weighted draws"]
    chart(
        "08_sampling",
        sampling,
        "Training sampler check",
        "One seeded draw sequence with replacement. No files created and no evaluation sampling.",
        ylabel="Rows or draws",
    )
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.subplots_adjust(
        top=0.78, bottom=0.07, left=0.06, right=0.98, hspace=0.35, wspace=0.06
    )
    examples = []
    for i, (name, subset) in enumerate(
        [("Source", train), ("Field", active[active.partition == "field_test"])]
    ):
        for j, c in enumerate(NAMES):
            row = subset[subset.category == c].sort_values("sha256").iloc[0]
            examples.append(
                dict(
                    domain=name,
                    category=c,
                    dataset=row.dataset,
                    path=row.path,
                    sha256=row.sha256,
                )
            )
            ax = axes[i, j]
            with Image.open(ROOT / row.path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(c + " / " + row.dataset, fontsize=9)
            if j == 0:
                ax.set_ylabel(name, fontweight="bold")
    export(
        fig,
        "07_examples",
        "Source and field photographs",
        "First eligible SHA-256 per class and domain. Original labels, licenses and attribution are recorded in the workbook.",
    )
    return dict(
        Counts=counts,
        Categories=classes,
        Domains=domains,
        Partitions=splits,
        Exclusions=omitted,
        Duplicates=duplicate,
        Resolution=resolution,
        Examples=pd.DataFrame(examples),
        Sampling=sampling,
    )
