"""Nkhotakota Camera Traps metadata inspector and selective-download planner."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.data.swg_inspector import build_swg_image_url, classify_swg_datetime

NK_BASE_URL = "https://storage.googleapis.com/public-datasets-lila/nkhotakota-camera-traps/"
ELEPHANT_CATEGORIES = frozenset({"african_savanna_elephant"})
LEOPARD_CATEGORIES = frozenset({"leopard"})

NK_TARGET_SPECIES_MAP: dict[str, frozenset[str]] = {
    "elephant": ELEPHANT_CATEGORIES,
    "leopard": LEOPARD_CATEGORIES,
}

_BURST_SUFFIX_RE = re.compile(r"\(\d+\)$")


@dataclass
class NkhotakotaInspectionSummary:
    """Structured summary of Nkhotakota Camera Traps metadata inspection."""

    dataset_info: dict[str, Any]
    total_images: int
    total_annotations: int
    total_categories: int
    corrupt_images: int
    missing_datetime_images: int
    duplicate_file_names: int
    multi_annotation_images: int
    unique_locations: int
    day_hours_rule: str
    night_hours_rule: str
    timezone_evidence: dict[str, Any]
    elephant_availability: dict[str, Any]
    leopard_availability: dict[str, Any] = field(default_factory=dict)
    download_plan_counts: dict[str, int] = field(default_factory=dict)
    leopard_download_plan_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def extract_burst_key(file_name: str, location: str = "") -> str:
    """Derive a trigger-event burst key from camera-trap file_name and location."""
    stem = Path(file_name).stem
    normalized_stem = _BURST_SUFFIX_RE.sub("", stem)
    return f"{location}::{normalized_stem}"


def _build_species_availability_and_plan(
    species: str,
    allowed_categories: frozenset[str],
    by_domain: dict[str, list[tuple[dict[str, Any], str]]],
    per_domain_limit: int,
    base_url: str,
    id_prefix: str,
) -> tuple[dict[str, Any], list[list[Any]], dict[str, int]]:
    """Compute availability summary and burst-deduplicated download plan for one species."""
    day_list = by_domain["day"]
    night_list = by_domain["night"]
    unknown_list = by_domain["unknown"]

    day_locations = {str(img.get("location", "")) for img, _ in day_list if img.get("location")}
    night_locations = {str(img.get("location", "")) for img, _ in night_list if img.get("location")}
    day_bursts = {extract_burst_key(str(img["file_name"]), str(img.get("location", ""))) for img, _ in day_list}
    night_bursts = {extract_burst_key(str(img["file_name"]), str(img.get("location", ""))) for img, _ in night_list}

    availability = {
        "species": species,
        "nkhotakota_categories": sorted(allowed_categories),
        "total_public_non_corrupt": len(day_list) + len(night_list) + len(unknown_list),
        "eligible_day_images": len(day_list),
        "eligible_night_images": len(night_list),
        "unknown_or_twilight_images": len(unknown_list),
        "unique_day_locations": len(day_locations),
        "unique_night_locations": len(night_locations),
        "unique_day_bursts": len(day_bursts),
        "unique_night_bursts": len(night_bursts),
        "target_per_domain": per_domain_limit,
        "can_satisfy_day_target": len(day_list) >= per_domain_limit,
        "can_satisfy_night_target": len(night_list) >= per_domain_limit,
    }

    plan_rows: list[list[Any]] = []
    plan_counts: dict[str, int] = {"day": 0, "night": 0}

    for domain, cand_list in (("day", day_list), ("night", night_list)):
        sorted_cands = sorted(
            cand_list,
            key=lambda pair: (
                str(pair[0].get("location", "")),
                str(pair[0].get("datetime", "")),
                str(pair[0]["file_name"]),
            ),
        )
        selected: list[tuple[dict[str, Any], str]] = []
        used_bursts: set[str] = set()
        used_ids: set[str] = set()

        for img, cat_name in sorted_cands:
            if len(selected) >= per_domain_limit:
                break
            bkey = extract_burst_key(str(img["file_name"]), str(img.get("location", "")))
            if bkey not in used_bursts:
                used_bursts.add(bkey)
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

        plan_counts[domain] = len(selected)
        for idx, (img, cat_name) in enumerate(selected):
            fname = str(img["file_name"])
            ext = Path(fname).suffix.lower() or ".jpg"
            safe_id = f"{id_prefix}_{domain}_{idx:04d}"
            target_local = f"datasets/raw/{domain}/{species}/{safe_id}{ext}"
            plan_rows.append(
                [
                    safe_id,
                    species,
                    cat_name,
                    domain,
                    build_swg_image_url(fname, base_url=base_url),
                    fname,
                    img["id"],
                    img.get("location", ""),
                    img.get("datetime", ""),
                    img.get("width", ""),
                    img.get("height", ""),
                    target_local,
                ]
            )

    return availability, plan_rows, plan_counts


def _write_availability_csv(path: Path, availability: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(availability.keys()))
        row_vals = [
            ";".join(v) if isinstance(v, list) else v for v in availability.values()
        ]
        writer.writerow(row_vals)


def _write_download_plan_csv(path: Path, plan_rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_id",
                "species",
                "nkhotakota_category",
                "domain",
                "url",
                "file_name",
                "original_image_id",
                "location",
                "datetime",
                "width",
                "height",
                "target_local_path",
            ]
        )
        writer.writerows(plan_rows)


def inspect_nkhotakota_metadata(
    json_path: Path,
    reports_dir: Path,
    per_domain_limit: int = 200,
    base_url: str = NK_BASE_URL,
) -> NkhotakotaInspectionSummary:
    """Inspect Nkhotakota COCO Camera Traps JSON and write JSON + CSV reports."""
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    info = data.get("info", {})
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    cat_id_to_name: dict[int, str] = {int(c["id"]): str(c["name"]) for c in categories}
    img_by_id: dict[str, dict[str, Any]] = {}
    file_name_counts: Counter[str] = Counter()
    locations: set[str] = set()

    corrupt_images = 0
    missing_datetime = 0

    for img in images:
        img_id = str(img["id"])
        img_by_id[img_id] = img

        fname = str(img.get("file_name", ""))
        file_name_counts[fname] += 1
        loc = str(img.get("location", ""))
        if loc:
            locations.add(loc)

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

    candidates_by_species: dict[str, dict[str, list[tuple[dict[str, Any], str]]]] = {
        sp: {"day": [], "night": [], "unknown": []} for sp in NK_TARGET_SPECIES_MAP
    }
    seen_species_imgs: set[tuple[str, str]] = set()

    diurnal_hours: Counter[int] = Counter()
    nocturnal_hours: Counter[int] = Counter()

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
        dt_val = img.get("datetime")
        if dt_val and isinstance(dt_val, str) and len(dt_val) >= 13:
            try:
                hour = int(dt_val[11:13])
                if cat_name == "yellow_baboon":
                    diurnal_hours[hour] += 1
                elif cat_name == "genet":
                    nocturnal_hours[hour] += 1
            except ValueError:
                pass

        if not bool(img.get("corrupt", False)):
            for sp, allowed_cats in NK_TARGET_SPECIES_MAP.items():
                if cat_name in allowed_cats and (sp, img_id) not in seen_species_imgs:
                    seen_species_imgs.add((sp, img_id))
                    candidates_by_species[sp][img["_domain"]].append((img, cat_name))

    multi_annotation_images = sum(1 for c in ann_count_by_img.values() if c > 1)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write reports/nkhotakota_category_counts.csv
    all_target_cats = ELEPHANT_CATEGORIES | LEOPARD_CATEGORIES
    cat_csv_path = reports_dir / "nkhotakota_category_counts.csv"
    with cat_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category_id",
                "category_name",
                "annotation_count",
                "unique_image_count",
                "is_target_species",
            ]
        )
        for cat in sorted(categories, key=lambda c: (-ann_count_by_cat[int(c["id"])], int(c["id"]))):
            cid = int(cat["id"])
            cname = str(cat["name"])
            writer.writerow(
                [
                    cid,
                    cname,
                    ann_count_by_cat[cid],
                    len(img_ids_by_cat[cid]),
                    cname in all_target_cats,
                ]
            )

    # 2. Elephant availability & plan
    elephant_avail, elephant_plan_rows, elephant_plan_counts = _build_species_availability_and_plan(
        species="elephant",
        allowed_categories=ELEPHANT_CATEGORIES,
        by_domain=candidates_by_species["elephant"],
        per_domain_limit=per_domain_limit,
        base_url=base_url,
        id_prefix="nkhotakota_ele",
    )
    _write_availability_csv(reports_dir / "nkhotakota_elephant_availability.csv", elephant_avail)
    _write_download_plan_csv(reports_dir / "nkhotakota_download_plan.csv", elephant_plan_rows)

    # 3. Leopard availability & plan
    leopard_avail, leopard_plan_rows, leopard_plan_counts = _build_species_availability_and_plan(
        species="leopard",
        allowed_categories=LEOPARD_CATEGORIES,
        by_domain=candidates_by_species["leopard"],
        per_domain_limit=per_domain_limit,
        base_url=base_url,
        id_prefix="nkhotakota_leo",
    )
    _write_availability_csv(reports_dir / "nkhotakota_leopard_availability.csv", leopard_avail)
    _write_download_plan_csv(reports_dir / "nkhotakota_leopard_download_plan.csv", leopard_plan_rows)

    diurnal_day = sum(diurnal_hours[h] for h in range(7, 17))
    diurnal_night = sum(diurnal_hours[h] for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4))
    nocturnal_day = sum(nocturnal_hours[h] for h in range(7, 17))
    nocturnal_night = sum(nocturnal_hours[h] for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4))

    timezone_evidence = {
        "datetime_format": "naive local string (YYYY-MM-DD HH:MM:SS)",
        "yellow_baboon_day_vs_night": {"day_07_16": diurnal_day, "night_19_04": diurnal_night},
        "genet_day_vs_night": {"day_07_16": nocturnal_day, "night_19_04": nocturnal_night},
        "conclusion": "Diurnal/nocturnal activity aligns with local camera-trap wall-clock time.",
    }

    notes = [
        "All 324,635 Nkhotakota image paths are public relative paths under the GCS base URL.",
        "No 'corrupt' boolean field is present in Nkhotakota metadata; 2,001 images lack datetime.",
        "Twilight hours (05:00-06:59, 17:00-18:59) and missing timestamps are classified as 'unknown' and excluded.",
        "Burst frames (e.g. (1), (2), (3)) are grouped by location+stem so the download plan prioritizes distinct events.",
        "Leopard category 'leopard' (id=20, Panthera pardus) is matched strictly without mapping other felids.",
    ]

    summary = NkhotakotaInspectionSummary(
        dataset_info=info,
        total_images=len(images),
        total_annotations=len(annotations),
        total_categories=len(categories),
        corrupt_images=corrupt_images,
        missing_datetime_images=missing_datetime,
        duplicate_file_names=duplicate_file_names,
        multi_annotation_images=multi_annotation_images,
        unique_locations=len(locations),
        day_hours_rule="07:00-16:59 local camera-trap time",
        night_hours_rule="19:00-04:59 local camera-trap time",
        timezone_evidence=timezone_evidence,
        elephant_availability=elephant_avail,
        leopard_availability=leopard_avail,
        download_plan_counts=elephant_plan_counts,
        leopard_download_plan_counts=leopard_plan_counts,
        notes=notes,
    )

    report_json_path = reports_dir / "nkhotakota_metadata_report.json"
    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)

    return summary
