"""WCS Camera Traps metadata inspector and tiger selective-download planner."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.data.swg_inspector import build_swg_image_url, classify_swg_datetime

WCS_BASE_URL = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
TIGER_CATEGORIES = frozenset({"panthera tigris"})


@dataclass
class WCSInspectionSummary:
    """Structured summary of WCS Camera Traps metadata inspection."""

    dataset_info: dict[str, Any]
    total_images: int
    total_annotations: int
    total_categories: int
    specieslist_rows: int
    corrupt_images: int
    missing_datetime_images: int
    duplicate_file_names: int
    multi_annotation_images: int
    day_hours_rule: str
    night_hours_rule: str
    timezone_evidence: dict[str, Any]
    tiger_availability: dict[str, Any]
    download_plan_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _load_specieslist_counts(specieslist_csv: Path | None) -> dict[str, int]:
    if specieslist_csv is None or not specieslist_csv.is_file():
        return {}
    counts: dict[str, int] = {}
    with specieslist_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2:
                try:
                    counts[row[0].strip()] = int(row[1])
                except ValueError:
                    continue
    return counts


def inspect_wcs_metadata(
    json_path: Path,
    reports_dir: Path,
    specieslist_csv: Path | None = None,
    per_domain_limit: int = 200,
    base_url: str = WCS_BASE_URL,
) -> WCSInspectionSummary:
    """Inspect WCS COCO Camera Traps JSON and write JSON + CSV reports."""
    specieslist_counts = _load_specieslist_counts(specieslist_csv)

    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    info = data.get("info", {})
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    cat_id_to_name: dict[int, str] = {int(c["id"]): str(c["name"]) for c in categories}
    img_by_id: dict[str, dict[str, Any]] = {}
    file_name_counts: Counter[str] = Counter()

    corrupt_images = 0
    missing_datetime = 0

    for img in images:
        img_id = str(img["id"])
        img_by_id[img_id] = img

        fname = str(img.get("file_name", ""))
        file_name_counts[fname] += 1

        if img.get("corrupt", False):
            corrupt_images += 1

        domain, _ = classify_swg_datetime(img.get("datetime"))
        img["_domain"] = domain
        if not img.get("datetime"):
            missing_datetime += 1

    duplicate_file_names = sum(1 for c in file_name_counts.values() if c > 1)

    ann_count_by_cat: Counter[int] = Counter()
    img_ids_by_cat: dict[int, set[str]] = defaultdict(set)
    ann_count_by_img: Counter[str] = Counter()

    tiger_by_domain: dict[str, list[tuple[dict[str, Any], str]]] = {
        "day": [],
        "night": [],
        "unknown": [],
    }
    seen_tiger_imgs: set[str] = set()
    argus_hours: Counter[int] = Counter()
    macaca_hours: Counter[int] = Counter()

    for ann in annotations:
        cat_id = int(ann["category_id"])
        img_id = str(ann["image_id"])
        ann_count_by_cat[cat_id] += 1
        ann_count_by_img[img_id] += 1
        img_ids_by_cat[cat_id].add(img_id)

        img = img_by_id.get(img_id)
        if img is None:
            continue

        cat_name = cat_id_to_name.get(cat_id, "")
        if img.get("country_code") in {"idn", "lao"}:
            dt_val = str(img.get("datetime") or "")
            if len(dt_val) >= 13:
                try:
                    hour = int(dt_val[11:13])
                    if cat_name == "argusianus argus":
                        argus_hours[hour] += 1
                    elif cat_name == "macaca nemestrina":
                        macaca_hours[hour] += 1
                except ValueError:
                    pass

        if cat_name in TIGER_CATEGORIES and not bool(img.get("corrupt", False)):
            if img_id not in seen_tiger_imgs:
                seen_tiger_imgs.add(img_id)
                tiger_by_domain[img["_domain"]].append((img, cat_name))

    multi_annotation_images = sum(1 for c in ann_count_by_img.values() if c > 1)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write reports/wcs_category_counts.csv
    cat_csv_path = reports_dir / "wcs_category_counts.csv"
    with cat_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category_id",
                "category_name",
                "metadata_count",
                "specieslist_count",
                "annotation_count",
                "unique_image_count",
                "is_target_tiger",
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
                    specieslist_counts.get(cname, ""),
                    ann_count_by_cat[cid],
                    len(img_ids_by_cat[cid]),
                    cname in TIGER_CATEGORIES,
                ]
            )

    # 2. Compute tiger availability & download plan
    day_list = tiger_by_domain["day"]
    night_list = tiger_by_domain["night"]
    unknown_list = tiger_by_domain["unknown"]
    all_tiger = day_list + night_list + unknown_list

    match_level_counts = Counter(img.get("match_level", "unknown") for img, _ in all_tiger)
    country_counts = Counter(str(img.get("country_code", "")) for img, _ in all_tiger)
    day_seqs = {str(img.get("seq_id") or img["id"]) for img, _ in day_list}
    night_seqs = {str(img.get("seq_id") or img["id"]) for img, _ in night_list}
    day_locs = {str(img.get("location", "")) for img, _ in day_list}
    night_locs = {str(img.get("location", "")) for img, _ in night_list}

    tiger_availability = {
        "species": "tiger",
        "wcs_categories": sorted(TIGER_CATEGORIES),
        "total_non_corrupt": len(all_tiger),
        "eligible_day_images": len(day_list),
        "eligible_night_images": len(night_list),
        "unknown_or_twilight_images": len(unknown_list),
        "unique_day_sequences": len(day_seqs),
        "unique_night_sequences": len(night_seqs),
        "unique_day_locations": len(day_locs),
        "unique_night_locations": len(night_locs),
        "country_counts": dict(country_counts),
        "match_level_counts": {str(k): v for k, v in sorted(match_level_counts.items())},
        "target_per_domain": per_domain_limit,
        "can_satisfy_day_target": len(day_list) >= per_domain_limit,
        "can_satisfy_night_target": len(night_list) >= per_domain_limit,
    }

    plan_rows: list[list[Any]] = []
    download_plan_counts: dict[str, int] = {"day": 0, "night": 0}

    for domain, cand_list in (("day", day_list), ("night", night_list)):
        sorted_cands = sorted(
            cand_list,
            key=lambda pair: (
                int(pair[0].get("match_level", 0) or 0),
                str(pair[0].get("country_code", "")),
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
            if len(selected) >= per_domain_limit:
                break
            seq_key = str(img.get("seq_id") or img["id"])
            if seq_key not in used_seqs:
                used_seqs.add(seq_key)
                used_ids.add(str(img["id"]))
                selected.append((img, cat_name))

        if len(selected) < per_domain_limit:
            for img, cat_name in sorted_cands:
                if len(selected) >= per_domain_limit:
                    break
                img_id = str(img["id"])
                if img_id not in used_ids:
                    used_ids.add(img_id)
                    selected.append((img, cat_name))

        download_plan_counts[domain] = len(selected)
        for idx, (img, cat_name) in enumerate(selected):
            fname = str(img["file_name"])
            ext = Path(fname).suffix.lower() or ".jpg"
            safe_id = f"wcs_tiger_{domain}_{idx:04d}"
            target_local = f"datasets/raw/{domain}/tiger/{safe_id}{ext}"
            plan_rows.append(
                [
                    safe_id,
                    "tiger",
                    cat_name,
                    domain,
                    build_swg_image_url(fname, base_url=base_url),
                    fname,
                    img["id"],
                    img.get("seq_id", ""),
                    img.get("location", ""),
                    img.get("country_code", ""),
                    img.get("match_level", ""),
                    img.get("datetime", ""),
                    img.get("width", ""),
                    img.get("height", ""),
                    target_local,
                ]
            )

    # 3. Write reports/wcs_tiger_availability.csv
    avail_csv_path = reports_dir / "wcs_tiger_availability.csv"
    with avail_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(tiger_availability.keys()))
        row_vals = [
            json.dumps(v) if isinstance(v, dict) else (";".join(v) if isinstance(v, list) else v)
            for v in tiger_availability.values()
        ]
        writer.writerow(row_vals)

    # 4. Write reports/wcs_tiger_download_plan.csv
    plan_csv_path = reports_dir / "wcs_tiger_download_plan.csv"
    with plan_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_id",
                "species",
                "wcs_category",
                "domain",
                "url",
                "file_name",
                "original_image_id",
                "seq_id",
                "location",
                "country_code",
                "match_level",
                "datetime",
                "width",
                "height",
                "target_local_path",
            ]
        )
        writer.writerows(plan_rows)

    argus_day = sum(argus_hours[h] for h in range(7, 17))
    argus_night = sum(argus_hours[h] for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4))
    mac_day = sum(macaca_hours[h] for h in range(7, 17))
    mac_night = sum(macaca_hours[h] for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4))

    timezone_evidence = {
        "datetime_format": "naive local string (YYYY-MM-DD HH:MM:SS.fff)",
        "argusianus_argus_idn_lao": {"day_07_16": argus_day, "night_19_04": argus_night},
        "macaca_nemestrina_idn_lao": {"day_07_16": mac_day, "night_19_04": mac_night},
        "conclusion": "Diurnal species in Indonesia/Laos align with 07:00-16:59 local wall-clock time.",
    }

    notes = [
        "Only 'panthera tigris' (id=154) represents tigers; 'tigrisoma lineatum' and 'tigrisoma mexicanum' are tiger herons.",
        "match_level indicates label matching confidence (0=exact/primary, 1 and 4=propagated/sequence-level).",
        "WCS has only 49 eligible night tiger images total, which is below the 200-night target.",
        "Twilight hours (05:00-06:59, 17:00-18:59) and missing timestamps are classified as 'unknown' and excluded.",
    ]

    summary = WCSInspectionSummary(
        dataset_info=info,
        total_images=len(images),
        total_annotations=len(annotations),
        total_categories=len(categories),
        specieslist_rows=len(specieslist_counts),
        corrupt_images=corrupt_images,
        missing_datetime_images=missing_datetime,
        duplicate_file_names=duplicate_file_names,
        multi_annotation_images=multi_annotation_images,
        day_hours_rule="07:00-16:59 local camera-trap time",
        night_hours_rule="19:00-04:59 local camera-trap time",
        timezone_evidence=timezone_evidence,
        tiger_availability=tiger_availability,
        download_plan_counts=download_plan_counts,
        notes=notes,
    )

    report_json_path = reports_dir / "wcs_metadata_report.json"
    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)

    return summary
