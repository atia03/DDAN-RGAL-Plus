import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pandas as pd
import yaml

from src.data.class_harmonization.disease_mapping import harmonize
from src.data.class_harmonization.label_registry import CONFIG, NAMES, OUT, ROOT
from src.data.validation.field_inventory import combined

FIELD = {
    "nazirpur": (
        "tomato",
        {
            "Bacterial_Spot": "Spot",
            "Blight_Leaf": "ambiguous",
            "Fusarium_Wilt": "",
            "Leaf_Curl": "",
            "Mosaic_Virus": "",
            "Septoria_Leaf_Spot": "Spot",
            "Shot_Hole_Disease": "",
            "Yellow_Leaf": "",
            "Disease_Free": "Healthy",
        },
    ),
    "cucumber": (
        "cucumber",
        {"Healthy leaves": "Healthy", "Leaves with disease": "ambiguous"},
    ),
    "corn": (
        "corn",
        {
            "Common_rust": "Rust",
            "Healthy": "Healthy",
            "Gray_leaf_spot": "ambiguous",
            "Bacterial Leaf Streak": "",
            "Maize Chlorotic Mottle Virus": "",
        },
    ),
    "tomato": (
        "tomato",
        {
            "Bushy Stunt Virus": "",
            "Early Blight Leaf": "Blight",
            "Healthy Fruits": "",
            "Healthy Leaf": "Healthy",
            "Late Blight leaf": "Blight",
            "Leaf Curl Virus": "",
            "Target Spot Fruits": "",
        },
    ),
    "pumpkin": (
        "pumpkin",
        {
            "Bacterial Leaf Spot": "Spot",
            "Mosaic Virus": "",
            "Healthy Leaf": "Healthy",
            "Downy Mildew": "Mildew",
            "Powdery Mildew": "Mildew",
        },
    ),
    "pakistan": (
        "tomato",
        {
            "Tomato_Early_Blight": "Blight",
            "Tomato_Early_blight_leaf": "Blight",
            "Tomato_Healthy": "Healthy",
            "Tomato_Healthy_leaf": "Healthy",
            "Tomato_Septoria_leaf_spot": "Spot",
            "Tomato_septora_leaf_spot": "Spot",
            "Tomato_leaf_late_blight": "Blight",
            "Tomato_leaf_yellow_curl_virus": "",
            "Tomato_mold_leaf": "",
        },
    ),
    "wheat": ("wheat", {"diseased": "Rust", "control": "Healthy"}),
    "potato": (
        "potato",
        {
            "Healthy": "Healthy",
            "Fungal Late Blight": "Blight",
            "Bacterial Soft Rot": "",
            "Viral Leaf Roll": "",
            "Viral PVX": "",
            "Viral PVY": "",
        },
    ),
}


def mapping() -> None:
    records = pd.read_csv(
        ROOT / "datasets/audit/class_balance/proposed_mapping.csv",
        keep_default_na=False,
    ).to_dict("records")
    for dataset, (crop, labels) in FIELD.items():
        for label, category in labels.items():
            decision = (
                "include"
                if category in NAMES
                else ("ambiguous" if category else "exclude")
            )
            reason = {
                "include": "Explicit release label. Cohort restrictions apply separately.",
                "exclude": "Unrelated condition or fruit rather than leaf",
                "ambiguous": "Gray leaf spot outside specified subtypes",
            }[decision]
            if label == "Blight_Leaf":
                reason = "Unspecified blight. Cannot infer early or late."
            if dataset == "cucumber" and not category in NAMES:
                reason = "Abnormality or damage without named disease"
            if dataset == "wheat":
                reason = "WheatLeafRust experimental control or disease arm, masked and excluded"
            records.append(
                dict(
                    dataset=dataset,
                    crop=crop,
                    label=label,
                    decision=decision,
                    reason=reason,
                    category=category if decision == "include" else "",
                )
            )
    for row in records:
        if row["decision"] != "include":
            row["category"] = ""
    (CONFIG / "class_mapping.yaml").write_text(
        yaml.safe_dump(
            dict(indices=dict(enumerate(NAMES)), decisions=records), sort_keys=False
        )
    )
    pd.DataFrame(records).to_csv(OUT / "mapping.csv", index=False)


def main() -> None:
    mapping()
    data = harmonize(combined())
    data.to_csv(OUT / "mapped.csv", index=False)


if __name__ == "__main__":
    main()
