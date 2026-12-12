"""Unit tests for Nkhotakota Camera Traps elephant metadata inspection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data.nkhotakota_inspector import extract_burst_key, inspect_nkhotakota_metadata


def test_extract_burst_key() -> None:
    k1 = extract_burst_key("T24/T24__2020-08-14__05-50-48(1).JPG", "T24")
    k2 = extract_burst_key("T24/T24__2020-08-14__05-50-48(2).JPG", "T24")
    k3 = extract_burst_key("T24/T24__2020-08-14__06-00-00(1).JPG", "T24")
    assert k1 == k2
    assert k1 != k3


def test_inspect_nkhotakota_metadata_fixture(tmp_path: Path) -> None:
    fixture = {
        "info": {"description": "nkhotakota_test", "version": "2025.06.23"},
        "categories": [
            {"id": 0, "name": "empty"},
            {"id": 3, "name": "african_savanna_elephant"},
            {"id": 5, "name": "yellow_baboon"},
            {"id": 20, "name": "leopard"},
            {"id": 24, "name": "genet"},
        ],
        "images": [
            {
                "id": "e_day_1",
                "file_name": "T24/T24__2020-08-14__10-00-00(1).JPG",
                "location": "T24",
                "datetime": "2020-08-14 10:00:00",
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "e_day_2_burst",
                "file_name": "T24/T24__2020-08-14__10-00-00(2).JPG",
                "location": "T24",
                "datetime": "2020-08-14 10:00:02",
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "e_night_1",
                "file_name": "L02/L02__2020-08-14__22-15-00(1).JPG",
                "location": "L02",
                "datetime": "2020-08-14 22:15:00",
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "e_twilight",
                "file_name": "L02/L02__2020-08-14__18-05-00(1).JPG",
                "location": "L02",
                "datetime": "2020-08-14 18:05:00",
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "e_missing_dt",
                "file_name": "L02/L02__missing.JPG",
                "location": "L02",
                "datetime": None,
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "leo_day_1",
                "file_name": "K26/K26__2020-08-14__11-00-00(1).JPG",
                "location": "K26",
                "datetime": "2020-08-14 11:00:00",
                "width": 1920,
                "height": 1440,
            },
            {
                "id": "leo_night_1",
                "file_name": "K19/K19__2020-08-14__23-00-00(1).JPG",
                "location": "K19",
                "datetime": "2020-08-14 23:00:00",
                "width": 1920,
                "height": 1440,
            },
        ],
        "annotations": [
            {"id": "a1", "image_id": "e_day_1", "category_id": 3},
            {"id": "a2", "image_id": "e_day_2_burst", "category_id": 3},
            {"id": "a3", "image_id": "e_night_1", "category_id": 3},
            {"id": "a4", "image_id": "e_twilight", "category_id": 3},
            {"id": "a5", "image_id": "e_missing_dt", "category_id": 3},
            {"id": "a6", "image_id": "leo_day_1", "category_id": 20},
            {"id": "a7", "image_id": "leo_night_1", "category_id": 20},
        ],
    }

    json_path = tmp_path / "nk_fixture.json"
    json_path.write_text(json.dumps(fixture), encoding="utf-8")
    reports_dir = tmp_path / "reports"

    summary = inspect_nkhotakota_metadata(json_path, reports_dir, per_domain_limit=1)

    assert summary.elephant_availability["eligible_day_images"] == 2
    assert summary.elephant_availability["eligible_night_images"] == 1
    assert summary.elephant_availability["unknown_or_twilight_images"] == 2
    assert summary.download_plan_counts == {"day": 1, "night": 1}
    assert summary.leopard_availability["eligible_day_images"] == 1
    assert summary.leopard_availability["eligible_night_images"] == 1
    assert summary.leopard_download_plan_counts == {"day": 1, "night": 1}

    assert (reports_dir / "nkhotakota_metadata_report.json").is_file()
    assert (reports_dir / "nkhotakota_category_counts.csv").is_file()
    assert (reports_dir / "nkhotakota_elephant_availability.csv").is_file()
    assert (reports_dir / "nkhotakota_download_plan.csv").is_file()
    assert (reports_dir / "nkhotakota_leopard_availability.csv").is_file()
    assert (reports_dir / "nkhotakota_leopard_download_plan.csv").is_file()

    with (reports_dir / "nkhotakota_download_plan.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {r["original_image_id"] for r in rows} == {"e_day_1", "e_night_1"}
