"""SWG Camera Traps COCO metadata inspector and selective download planner."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

SWG_BASE_URL = "https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/"

# Exact SWG category names mapped to project target species.
# Note: elephant, tiger, and panthera pardus (leopard) are absent from SWG 2018-2020.
# 'leopard_cat' (Prionailurus bengalensis) and 'chevrotain' (Tragulidae) are distinct taxa.
SWG_SPECIES_CATEGORY_MAP: dict[str, set[str]] = {
    "deer": {
        "sambar",
        "large_antlered_muntjac",
        "roosevelts_muntjac_group",
        "red_muntjac",
        "unidentified_muntjac",
    },
    "elephant": set(),
    "tiger": set(),
    "leopard": set(),
    "wild_boar": {"eurasian_wild_pig"},
}

TARGET_SPECIES_ORDER = ["deer", "elephant", "tiger", "leopard", "wild_boar"]

DAY_HOURS = frozenset(range(7, 17))  # 07:00 - 16:59
NIGHT_HOURS = frozenset({19, 20, 21, 22, 23, 0, 1, 2, 3, 4})  # 19:00 - 04:59


@dataclass
class SWGInspectionSummary:
    """Structured summary of the SWG Camera Traps metadata inspection."""

    dataset_info: dict[str, Any]
    total_images: int
    total_annotations: int
    total_categories: int
    public_images: int
    private_images: int
    corrupt_images: int
    missing_datetime_images: int
    timezone_offsets: dict[str, int]
    duplicate_file_names: int
    multi_annotation_images: int
    unique_sequences: int
    day_hours_rule: str
    night_hours_rule: str
    species_availability: list[dict[str, Any]] = field(default_factory=list)
    download_plan_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def classify_swg_datetime(dt_str: str | None) -> tuple[str, str | None]:
    """Classify SWG datetime into 'day', 'night', or 'unknown', returning (domain, tz_offset).

    Twilight hours (05:00-06:59, 17:00-18:59) and missing/malformed timestamps
    return 'unknown' so unknown illumination is never assumed to be day or night.
    """
    if not dt_str or not isinstance(dt_str, str):
        return "unknown", None

    cleaned = dt_str.strip()
    if not cleaned:
        return "unknown", None

    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return "unknown", None

    tz_offset = cleaned[-6:] if len(cleaned) >= 6 and cleaned[-6] in {"+", "-"} and cleaned[-3] == ":" else "naive"
    hour = parsed.hour
    if hour in DAY_HOURS:
        return "day", tz_offset
    if hour in NIGHT_HOURS:
        return "night", tz_offset
    return "unknown", tz_offset


def build_swg_image_url(file_name: str, base_url: str = SWG_BASE_URL) -> str:
    """Convert a relative SWG file_name into a full cloud storage URL."""
    normalized_base = base_url.rstrip("/") + "/"
    normalized_path = file_name.lstrip("/")
    return f"{normalized_base}{normalized_path}"


def inspect_swg_metadata(
    json_path: Path,
    reports_dir: Path,
    per_species_per_domain_limit: int = 200,
    base_url: str = SWG_BASE_URL,
) -> SWGInspectionSummary:
    """Inspect SWG COCO Camera Traps JSON and write JSON + CSV reports."""
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    info = data.get("info", {})
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    cat_id_to_name: dict[int, str] = {int(c["id"]): str(c["name"]) for c in categories}
    cat_name_to_target: dict[str, str] = {}
    for target_sp, aliases in SWG_SPECIES_CATEGORY_MAP.items():
        for alias in aliases:
            cat_name_to_target[alias] = target_sp

    # Index images
    img_by_id: dict[str, dict[str, Any]] = {}
    file_name_counts: Counter[str] = Counter()
    tz_offsets: Counter[str] = Counter()
    seq_ids: set[str] = set()

    public_images = 0
    private_images = 0
    corrupt_images = 0
    missing_datetime = 0

    for img in images:
        img_id = str(img["id"])
        img_by_id[img_id] = img

        fname = str(img.get("file_name", ""))
        file_name_counts[fname] += 1
        if fname.startswith("public/"):
            public_images += 1
        elif fname.startswith("private/"):
            private_images += 1

        if img.get("corrupt", False):
            corrupt_images += 1

        seq_id = img.get("seq_id")
        if seq_id:
            seq_ids.add(str(seq_id))

        domain, tz = classify_swg_datetime(img.get("datetime"))
        img["_domain"] = domain
        if tz is None:
            missing_datetime += 1
            tz_offsets["missing"] += 1
        else:
            tz_offsets[tz] += 1

    duplicate_file_names = sum(1 for c in file_name_counts.values() if c > 1)

    # Index annotations per category & per image
    ann_count_by_cat: Counter[int] = Counter()
    img_ids_by_cat: dict[int, set[str]] = defaultdict(set)
    public_ok_img_ids_by_cat: dict[int, set[str]] = defaultdict(set)
    ann_count_by_img: Counter[str] = Counter()

    # Track eligible images per target species and domain
    # Structure: species -> domain -> list of (img_dict, swg_cat_name)
    eligible_candidates: dict[str, dict[str, list[tuple[dict[str, Any], str]]]] = {
        sp: {"day": [], "night": [], "unknown": []} for sp in TARGET_SPECIES_ORDER
    }
    seen_species_img: set[tuple[str, str]] = set()

    for ann in annotations:
        cat_id = int(ann["category_id"])
        img_id = str(ann["image_id"])
        ann_count_by_cat[cat_id] += 1
        ann_count_by_img[img_id] += 1
        img_ids_by_cat[cat_id].add(img_id)

        img = img_by_id.get(img_id)
        if img is None:
            continue

        fname = str(img.get("file_name", ""))
        is_public_ok = fname.startswith("public/") and not bool(img.get("corrupt", False))
        if is_public_ok:
            public_ok_img_ids_by_cat[cat_id].add(img_id)

        cat_name = cat_id_to_name.get(cat_id, "")
        target_sp = cat_name_to_target.get(cat_name)
        if target_sp and is_public_ok:
            if (target_sp, img_id) not in seen_species_img:
                seen_species_img.add((target_sp, img_id))
                domain = img["_domain"]
                eligible_candidates[target_sp][domain].append((img, cat_name))

    multi_annotation_images = sum(1 for c in ann_count_by_img.values() if c > 1)

    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write reports/swg_category_counts.csv
    cat_csv_path = reports_dir / "swg_category_counts.csv"
    with cat_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category_id",
                "category_name",
                "metadata_count",
                "annotation_count",
                "unique_image_count",
                "public_non_corrupt_image_count",
                "mapped_target_species",
            ]
        )
        for cat in sorted(categories, key=lambda c: (-ann_count_by_cat[int(c["id"])], int(c["id"]))):
            cid = int(cat["id"])
            cname = str(cat["name"])
            writer.writerow(
                [
                    cid,
                    cname,
                    cat.get("count", 0),
                    ann_count_by_cat[cid],
                    len(img_ids_by_cat[cid]),
                    len(public_ok_img_ids_by_cat[cid]),
                    cat_name_to_target.get(cname, ""),
                ]
            )

    # 2. Build species availability and sequence-deduplicated download plan
    species_availability: list[dict[str, Any]] = []
    plan_rows: list[list[Any]] = []
    download_plan_counts: dict[str, dict[str, int]] = {}

    for sp in TARGET_SPECIES_ORDER:
        day_list = eligible_candidates[sp]["day"]
        night_list = eligible_candidates[sp]["night"]
        unknown_list = eligible_candidates[sp]["unknown"]

        day_seqs = {str(img.get("seq_id") or img["id"]) for img, _ in day_list}
        night_seqs = {str(img.get("seq_id") or img["id"]) for img, _ in night_list}

        aliases = sorted(SWG_SPECIES_CATEGORY_MAP[sp])
        avail_entry = {
            "species": sp,
            "swg_categories": aliases,
            "eligible_day_images": len(day_list),
            "eligible_night_images": len(night_list),
            "ambiguous_or_missing_time_images": len(unknown_list),
            "unique_day_sequences": len(day_seqs),
            "unique_night_sequences": len(night_seqs),
            "target_per_domain": per_species_per_domain_limit,
            "can_satisfy_day_target": len(day_list) >= per_species_per_domain_limit,
            "can_satisfy_night_target": len(night_list) >= per_species_per_domain_limit,
        }
        species_availability.append(avail_entry)
        download_plan_counts[sp] = {"day": 0, "night": 0}

        for domain, cand_list in (("day", day_list), ("night", night_list)):
            # Prefer 1 representative frame per camera-trap sequence first for diversity
            sorted_cands = sorted(
                cand_list,
                key=lambda pair: (
                    str(pair[0].get("location", "")),
                    str(pair[0].get("seq_id", "")),
                    int(pair[0].get("frame_num", 0) or 0),
                    str(pair[0]["id"]),
                ),
            )
            selected: list[tuple[dict[str, Any], str]] = []
            used_seqs: set[str] = set()
            used_ids: set[str] = set()

            for img, cat_name in sorted_cands:
                if len(selected) >= per_species_per_domain_limit:
                    break
                seq_key = str(img.get("seq_id") or img["id"])
                if seq_key not in used_seqs:
                    used_seqs.add(seq_key)
                    used_ids.add(str(img["id"]))
                    selected.append((img, cat_name))

            # Fallback to additional frames from existing sequences only if unique sequences < limit
            if len(selected) < per_species_per_domain_limit:
                for img, cat_name in sorted_cands:
                    if len(selected) >= per_species_per_domain_limit:
                        break
                    img_id = str(img["id"])
                    if img_id not in used_ids:
                        used_ids.add(img_id)
                        selected.append((img, cat_name))

            download_plan_counts[sp][domain] = len(selected)
            for img, cat_name in selected:
                fname = str(img["file_name"])
                ext = Path(fname).suffix.lower() or ".jpg"
                target_local = f"datasets/raw/{domain}/{sp}/{img['id']}{ext}"
                plan_rows.append(
                    [
                        img["id"],
                        sp,
                        cat_name,
                        domain,
                        build_swg_image_url(fname, base_url=base_url),
                        fname,
                        img.get("seq_id", ""),
                        img.get("location", ""),
                        img.get("datetime", ""),
                        img.get("width", ""),
                        img.get("height", ""),
                        target_local,
                    ]
                )

    # 3. Write reports/swg_species_availability.csv
    avail_csv_path = reports_dir / "swg_species_availability.csv"
    with avail_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "species",
                "swg_categories",
                "eligible_day_images",
                "eligible_night_images",
                "ambiguous_or_missing_time_images",
                "unique_day_sequences",
                "unique_night_sequences",
                "target_per_domain",
                "can_satisfy_day_target",
                "can_satisfy_night_target",
            ]
        )
        for row in species_availability:
            writer.writerow(
                [
                    row["species"],
                    ";".join(row["swg_categories"]),
                    row["eligible_day_images"],
                    row["eligible_night_images"],
                    row["ambiguous_or_missing_time_images"],
                    row["unique_day_sequences"],
                    row["unique_night_sequences"],
                    row["target_per_domain"],
                    row["can_satisfy_day_target"],
                    row["can_satisfy_night_target"],
                ]
            )

    # 4. Write reports/swg_download_plan.csv
    plan_csv_path = reports_dir / "swg_download_plan.csv"
    with plan_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_id",
                "species",
                "swg_category",
                "domain",
                "url",
                "file_name",
                "seq_id",
                "location",
                "datetime",
                "width",
                "height",
                "target_local_path",
            ]
        )
        writer.writerows(plan_rows)

    notes = [
        "SWG 'private/' paths (e.g. private/lao/...) return HTTP 404 on public GCS and are excluded.",
        "Timestamps carry '+00:00' but diurnal (red_junglefowl) vs nocturnal (masked_palm_civet) activity confirms local wall-clock time.",
        "Twilight hours (05:00-06:59, 17:00-18:59) and missing timestamps are classified as 'unknown' and excluded.",
        "Elephant, tiger, and true leopard (Panthera pardus) are not present in SWG Camera Traps 2018-2020.",
        "SWG 'leopard_cat' (Prionailurus bengalensis) is a distinct species and is not mapped to leopard.",
    ]

    summary = SWGInspectionSummary(
        dataset_info=info,
        total_images=len(images),
        total_annotations=len(annotations),
        total_categories=len(categories),
        public_images=public_images,
        private_images=private_images,
        corrupt_images=corrupt_images,
        missing_datetime_images=missing_datetime,
        timezone_offsets=dict(tz_offsets),
        duplicate_file_names=duplicate_file_names,
        multi_annotation_images=multi_annotation_images,
        unique_sequences=len(seq_ids),
        day_hours_rule="07:00-16:59 local camera-trap time",
        night_hours_rule="19:00-04:59 local camera-trap time",
        species_availability=species_availability,
        download_plan_counts=download_plan_counts,
        notes=notes,
    )

    report_json_path = reports_dir / "swg_metadata_report.json"
    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)

    return summary
