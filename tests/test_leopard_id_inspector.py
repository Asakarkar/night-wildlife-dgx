"""Unit tests for Leopard ID 2022 metadata inspection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data.leopard_id_inspector import inspect_leopard_id_metadata


def test_inspect_leopard_id_metadata_fixture(tmp_path: Path) -> None:
    fixture = {
        "info": {"description": "Wild Me Leopard Test", "year": 2022},
        "licenses": [{"id": 3, "name": "CC BY-NC-ND 2.0"}],
        "categories": [{"id": 0, "name": "leopard", "supercategory": "animal"}],
        "parts": [],
        "images": [
            {
                "id": 1,
                "file_name": "000000000001.jpg",
                "uuid": "u1",
                "width": 2400,
                "height": 1800,
                "date_captured": None,
                "gps_lat_captured": None,
                "gps_lon_captured": None,
            },
            {
                "id": 2,
                "file_name": "000000000002.jpg",
                "uuid": "u2",
                "width": 2400,
                "height": 1800,
                "date_captured": None,
                "gps_lat_captured": None,
                "gps_lon_captured": None,
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 0,
                "name": "ind_a",
                "bbox": [10.0, 20.0, 200.0, 150.0],
                "viewpoint": "left",
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 0,
                "name": "ind_b",
                "bbox": [15.0, 25.0, 300.0, 200.0],
                "viewpoint": "right",
            },
        ],
    }

    json_path = tmp_path / "instances_train2022.json"
    json_path.write_text(json.dumps(fixture), encoding="utf-8")
    reports_dir = tmp_path / "reports"

    summary = inspect_leopard_id_metadata(json_path, reports_dir)

    assert summary.total_images == 2
    assert summary.total_annotations == 2
    assert summary.non_null_date_captured == 0
    assert summary.unique_individual_names == 2
    assert summary.valid_bboxes == 2
    assert summary.individual_image_urls_available is False
    assert summary.availability["unknown_illumination_images"] == 2
    assert summary.download_plan_counts == {"day": 0, "night": 0}

    assert (reports_dir / "leopard_id_metadata_report.json").is_file()
    assert (reports_dir / "leopard_id_category_counts.csv").is_file()
    assert (reports_dir / "leopard_id_availability.csv").is_file()
    assert (reports_dir / "leopard_id_download_plan.csv").is_file()

    with (reports_dir / "leopard_id_download_plan.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == []
