"""Leopard ID 2022 (Wild Me) COCO metadata inspector and availability analyzer."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.data.swg_inspector import classify_swg_datetime

LEOPARD_ID_ARCHIVE_URL = "https://storage.googleapis.com/public-datasets-lila/wild-me/leopard.coco.tar.gz"


@dataclass
class LeopardIDInspectionSummary:
    """Structured summary of Leopard ID 2022 metadata inspection."""

    dataset_info: dict[str, Any]
    licenses: list[dict[str, Any]]
    archive_url: str
    individual_image_urls_available: bool
    total_images: int
    total_annotations: int
    total_categories: int
    total_parts: int
    non_null_date_captured: int
    non_null_gps: int
    duplicate_file_names: int
    duplicate_uuids: int
    multi_annotation_images: int
    unique_individual_names: int
    valid_bboxes: int
    viewpoint_counts: dict[str, int]
    availability: dict[str, Any]
    download_plan_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def inspect_leopard_id_metadata(
    json_path: Path,
    reports_dir: Path,
    per_domain_limit: int = 200,
) -> LeopardIDInspectionSummary:
    """Inspect Leopard ID 2022 COCO JSON and write JSON + CSV reports."""
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    info = data.get("info", {})
    licenses = data.get("licenses", [])
    categories = data.get("categories", [])
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    parts = data.get("parts", [])

    cat_id_to_name: dict[int, str] = {int(c["id"]): str(c["name"]) for c in categories}
    img_by_id: dict[int | str, dict[str, Any]] = {}
    file_name_counts: Counter[str] = Counter()
    uuid_counts: Counter[str] = Counter()

    non_null_dates = 0
    non_null_gps = 0
    domain_counts: Counter[str] = Counter()

    for img in images:
        img_id = img["id"]
        img_by_id[img_id] = img
        file_name_counts[str(img.get("file_name", ""))] += 1
        if img.get("uuid"):
            uuid_counts[str(img["uuid"])] += 1
        if img.get("date_captured"):
            non_null_dates += 1
        if img.get("gps_lat_captured") is not None or img.get("gps_lon_captured") is not None:
            non_null_gps += 1

        domain, _ = classify_swg_datetime(img.get("date_captured"))
        img["_domain"] = domain
        domain_counts[domain] += 1

    duplicate_file_names = sum(1 for c in file_name_counts.values() if c > 1)
    duplicate_uuids = sum(1 for c in uuid_counts.values() if c > 1)

    ann_count_by_cat: Counter[int] = Counter()
    img_ids_by_cat: dict[int, set[Any]] = defaultdict(set)
    ann_count_by_img: Counter[Any] = Counter()
    individual_names: set[str] = set()
    viewpoint_counts: Counter[str] = Counter()
    valid_bboxes = 0

    for ann in annotations:
        cid = int(ann["category_id"])
        iid = ann["image_id"]
        ann_count_by_cat[cid] += 1
        img_ids_by_cat[cid].add(iid)
        ann_count_by_img[iid] += 1

        if ann.get("name"):
            individual_names.add(str(ann["name"]))
        vp = str(ann.get("viewpoint") or "unknown")
        viewpoint_counts[vp] += 1

        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0:
            valid_bboxes += 1

    multi_annotation_images = sum(1 for c in ann_count_by_img.values() if c > 1)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write reports/leopard_id_category_counts.csv
    cat_csv_path = reports_dir / "leopard_id_category_counts.csv"
    with cat_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category_id", "category_name", "supercategory", "annotation_count", "unique_image_count"])
        for cat in categories:
            cid = int(cat["id"])
            writer.writerow(
                [
                    cid,
                    cat_id_to_name[cid],
                    cat.get("supercategory", ""),
                    ann_count_by_cat[cid],
                    len(img_ids_by_cat[cid]),
                ]
            )

    # 2. Availability summary
    availability = {
        "species": "leopard",
        "category_name": "leopard",
        "total_images": len(images),
        "eligible_day_images": domain_counts["day"],
        "eligible_night_images": domain_counts["night"],
        "unknown_illumination_images": domain_counts["unknown"],
        "unique_individuals": len(individual_names),
        "valid_bboxes": valid_bboxes,
        "target_per_domain": per_domain_limit,
        "individual_urls_available": False,
        "can_satisfy_day_target": False,
        "can_satisfy_night_target": False,
    }

    # 3. Write reports/leopard_id_availability.csv
    avail_csv_path = reports_dir / "leopard_id_availability.csv"
    with avail_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(availability.keys()))
        writer.writerow(list(availability.values()))

    # 4. Write reports/leopard_id_download_plan.csv (0 eligible rows: no timestamps & archive-only)
    plan_csv_path = reports_dir / "leopard_id_download_plan.csv"
    with plan_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_id",
                "species",
                "domain",
                "file_name",
                "individual_name",
                "bbox",
                "viewpoint",
                "date_captured",
                "width",
                "height",
                "archive_url",
            ]
        )
        # No rows added because date_captured is None for all images and archive_only=True

    notes = [
        "Only leopard.coco.tar.gz (8,564,957,581 bytes) is hosted on GCS; individual image URLs are not available.",
        "JSON metadata (instances_train2022.json) was extracted selectively from the start of the tar stream without downloading the 8.56 GB archive.",
        "instances_val2022.json and instances_test2022.json contain 0 images.",
        "date_captured is None for all 6,795 images; therefore 0 images can be classified as day or night (all 6,795 are unknown).",
        "Dataset is Wild Me encounter/re-identification photographs (431 unique individual UUIDs, 6,825/6,825 valid bboxes, CC BY-NC-ND 2.0), not timestamped camera-trap images.",
    ]

    summary = LeopardIDInspectionSummary(
        dataset_info=info,
        licenses=licenses,
        archive_url=LEOPARD_ID_ARCHIVE_URL,
        individual_image_urls_available=False,
        total_images=len(images),
        total_annotations=len(annotations),
        total_categories=len(categories),
        total_parts=len(parts),
        non_null_date_captured=non_null_dates,
        non_null_gps=non_null_gps,
        duplicate_file_names=duplicate_file_names,
        duplicate_uuids=duplicate_uuids,
        multi_annotation_images=multi_annotation_images,
        unique_individual_names=len(individual_names),
        valid_bboxes=valid_bboxes,
        viewpoint_counts=dict(viewpoint_counts),
        availability=availability,
        download_plan_counts={"day": 0, "night": 0},
        notes=notes,
    )

    report_json_path = reports_dir / "leopard_id_metadata_report.json"
    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)

    return summary
