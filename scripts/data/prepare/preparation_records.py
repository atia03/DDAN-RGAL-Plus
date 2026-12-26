import json

import pandas as pd
import yaml

from src.data.class_harmonization.label_registry import CONFIG, OUT, ROOT
from src.data.validation.field_inventory import CACHE
from src.utils.file_management.checksum_utils import sha256

RELEASES = {
    "nazirpur": (
        "Puja Bapari, Md Zinnahtur Rahman Zitu, Mst Ummehani",
        "Nazirpur, Pirojpur, Bangladesh, natural field scenes",
        "Author-cropped tomato photographs. No augmentation reported. Adaptation only.",
    ),
    "corn": (
        "MD Hasan Ahmad",
        "Gurudaspur farms, Natore, Bangladesh, multiple seasons",
        "Original-size class counts. Publication discusses augmentation. No distinct augmented subtree in archive.",
    ),
    "tomato": (
        "Foysal Sheikh, Md Abdul Bakii, Nishat Sultana Raki, Mosa Nadia Sultana Pria, Shahnaj Parvin, Mafiul Hasan Matin",
        "Tomato field photos, exact farm identifiers unverified",
        "Authors' resized release only. Fruit and virus folders excluded. Capture independence unknown.",
    ),
    "pumpkin": (
        "Md Osman Goni Khan, Md Rifat Khan, Mr. Rahmatul Kabir Rasel Sarkar",
        "Gobindapur, Faridganj, Chandpur, Bangladesh. Mobile phones under sunlight and artificial lighting",
        "Original subtree only. No use of augmented derivatives.",
    ),
    "wheat": (
        "Sunny Arya, Biswabiplab Singh",
        "IARI field trial, 2019-20, booting stage, Sony IMX363",
        "Leaf rust subset is background-masked. Archive only.",
    ),
    "potato": (
        "Ayesha Banu, Kaushik Deb",
        "BARI, Khulshi, Chattogram, Bangladesh, natural lighting, iPhone 15",
        "Archive contains 84 orig_ files versus 804 stated. Only explicit originals considered for adaptation.",
    ),
    "pakistan": (
        "Mohammad Naeem Malik, Syed Hashir Ali, Hamid Ali",
        "Reported Pakistan smartphone field photographs. 290 of 830 raw files match PlantDoc by SHA-256. Field independence cannot be established.",
        "Raw and augmented trees audited. Entire release quarantined pending provenance review.",
    ),
    "cucumber": (
        "Batyrkhan Omarov, Sayat Ibrayev, Nurbibi Imanbayeva, Indira Belgitayeva",
        "Orchard cultivation scenes, illumination variation and occlusion",
        "Only explicitly healthy folder used. No disease inference from box labels. Video frames or related views possible.",
    ),
}


def config(name: str, data: dict) -> None:
    target = CONFIG / (name + ".yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf8")


def records(frame: pd.DataFrame) -> dict:
    base = json.loads(
        (ROOT / "datasets/metadata/source_registry/dataset_sources.json").read_text()
    )
    registry = {}
    for name, group in frame.groupby("dataset"):
        if name in RELEASES:
            m = json.loads((CACHE / (name + ".json")).read_text())
            ident, version = m["doi"].split("/")[1].split(".")
            authors, conditions, limits = RELEASES[name]
            content = m["content_details"]
            path = CACHE / (name + (".rar" if name == "nazirpur" else ".zip"))
            if sha256(path) != content["sha256_hash"]:
                raise ValueError(name)
            entry = dict(
                publication="https://doi.org/" + m["doi"],
                source=f"https://data.mendeley.com/datasets/{ident}/{version}",
                license="CC BY 4.0",
                authors=authors,
                conditions=conditions,
                limitations=limits,
                article="Original dataset publication verified. Separate journal article not established.",
                archive=path.relative_to(ROOT).as_posix(),
                archive_sha256=content["sha256_hash"],
                hash_basis=content.get("checksum_basis", "Publisher SHA256"),
                archive_bytes=path.stat().st_size,
            )
        else:
            entry = base[name].copy()
            entry["source"] = entry["revision_url"]
            entry["publication"] = (
                "https://doi.org/10.3389/fpls.2016.01419"
                if name == "plantvillage"
                else "https://arxiv.org/abs/1911.10317"
            )
            entry["authors"] = (
                "Mohanty, Hughes and Salathe"
                if name == "plantvillage"
                else "Singh et al."
            )
            entry["conditions"] = (
                "Controlled collection"
                if name == "plantvillage"
                else "Internet-sourced classification crops"
            )
        entry.update(
            files=len(group),
            augmentation_flagged=int(group.augmented.sum()),
            unflagged=int((~group.augmented).sum()),
            eligible=int((group.partition != "excluded").sum()),
            labels=sorted(group.label.unique()),
            partitions=group.partition.value_counts().to_dict(),
            crop_groups=sorted(group.crop.unique()),
        )
        registry[name] = entry
        if name in base:
            config(name + "/" + name, entry)
    config("field_public/field_public", {k: registry[k] for k in RELEASES})
    config(
        "field_leaf/field_availability",
        dict(
            available=False,
            original_images=0,
            public_replacements=False,
            description="Original self-collected Field-Leaf unavailable. Public cohorts separately identified.",
        ),
    )
    config(
        "preprocessing",
        dict(
            resize=[224, 224],
            interpolation="bilinear",
            mode="RGB",
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            normalization="fixed ImageNet",
            lazy=True,
        ),
    )
    config(
        "augmentation",
        dict(
            partitions=["source_train", "target_adaptation"],
            degrees=[-30, 30],
            horizontal_flip=0.5,
            brightness=0.2,
            contrast=0.2,
            blur_kernel=[3, 3],
            sigma=[0.1, 2.0],
            blur_probability=1.0,
            erase_probability=0.25,
            erase_scale=[0.02, 0.2],
        ),
    )
    config(
        "partitioning",
        dict(
            seed=42,
            source_ratios=[0.8, 0.1, 0.1],
            cv_folds=5,
            cv_population="source_train and source_validation only",
            field_holdouts=["tomato", "corn", "pumpkin"],
            target_validation="Cucumber healthy plus one of five PlantDoc training group folds",
            benchmark="Clean original PlantDoc test",
            grouping="Connected components of nonaugmented pHash <=4 candidates, SHA256 matches, PlantDoc basename and known class-specific PlantVillage leaf IDs",
            leaf_map="https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf-map.json",
            duplicate_rule="pHash distance <=4 plus 128px grayscale SSIM >=0.97 and color MAE <=5, or identical SHA256",
            sizes=frame.partition.value_counts().to_dict(),
        ),
    )
    config(
        "dataloader",
        dict(
            batch_size=64,
            num_workers=2,
            prefetch_factor=1,
            seed=42,
            weighted_sampling_default=False,
            sampler_allowed=["source_train"],
            adaptation_columns=["sample_id", "path"],
            pairing="stop at shorter loader",
            drop_last=False,
        ),
    )
    registry["field_leaf"] = dict(available=False)
    registry["screened_only"] = [
        dict(
            name="Plant Pathology 2020 FGVC7",
            authors="Thapa et al.",
            source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/",
            crop="apple",
            labels=["cedar apple rust", "scab", "healthy", "multiple diseases"],
            conditions="Orchard photos under varied light, angles and backgrounds",
            limitations="Competition dataset reuse terms not verified. No acquisition, overlap audit or independence claim.",
        )
    ]
    (OUT / "provenance.json").write_text(json.dumps(registry, indent=2))
    return registry
