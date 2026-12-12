"""Unit tests for SWG Camera Traps metadata inspection and planning."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data.swg_inspector import build_swg_image_url, classify_swg_datetime, inspect_swg_metadata


def test_classify_swg_datetime() -> None:
    assert classify_swg_datetime("2018-05-01 10:15:00+00:00") == ("day", "+00:00")
    assert classify_swg_datetime("2018-05-01 22:45:00+00:00") == ("night", "+00:00")
    assert classify_swg_datetime("2018-05-01 02:10:00+00:00") == ("night", "+00:00")
    # Twilight and missing/malformed timestamps must be 'unknown'
    assert classify_swg_datetime("2018-05-01 06:00:00+00:00") == ("unknown", "+00:00")
    assert classify_swg_datetime("2018-05-01 18:00:00+00:00") == ("unknown", "+00:00")
    assert classify_swg_datetime(None) == ("unknown", None)
    assert classify_swg_datetime("invalid-date") == ("unknown", None)


def test_build_swg_image_url() -> None:
    url = build_swg_image_url("public/lao/loc_0000/2017/08/image_00000.jpg")
    assert url == "https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/public/lao/loc_0000/2017/08/image_00000.jpg"


def test_inspect_swg_metadata_fixture(tmp_path: Path) -> None:
    fixture = {
        "info": {"version": "1.1", "description": "SWG Test Fixture"},
        "categories": [
            {"id": 12, "name": "eurasian_wild_pig", "count": 3},
            {"id": 22, "name": "sambar", "count": 2},
            {"id": 70, "name": "leopard_cat", "count": 1},
        ],
        "images": [
            {
                "id": "img_pig_day_1",
                "datetime": "2019-01-01 11:00:00+00:00",
                "file_name": "public/lao/loc_1/pig1.jpg",
                "seq_id": "seq_1",
                "frame_num": 0,
                "location": "loc_1",
                "width": 1920,
                "height": 1080,
                "corrupt": False,
            },
            {
                "id": "img_pig_day_2_same_seq",
                "datetime": "2019-01-01 11:00:02+00:00",
                "file_name": "public/lao/loc_1/pig2.jpg",
                "seq_id": "seq_1",
                "frame_num": 1,
                "location": "loc_1",
                "width": 1920,
                "height": 1080,
                "corrupt": False,
            },
            {
                "id": "img_pig_private",
                "datetime": "2019-01-01 23:00:00+00:00",
                "file_name": "private/lao/loc_1/pig_priv.jpg",
                "seq_id": "seq_2",
                "frame_num": 0,
                "location": "loc_1",
                "width": 1920,
                "height": 1080,
                "corrupt": False,
            },
            {
                "id": "img_deer_night",
                "datetime": "2019-01-01 22:30:00+00:00",
                "file_name": "public/lao/loc_2/deer1.jpg",
                "seq_id": "seq_3",
                "frame_num": 0,
                "location": "loc_2",
                "width": 1920,
                "height": 1080,
                "corrupt": False,
            },
            {
                "id": "img_deer_corrupt",
                "datetime": "2019-01-01 22:31:00+00:00",
                "file_name": "public/lao/loc_2/deer_corrupt.jpg",
                "seq_id": "seq_4",
                "frame_num": 0,
                "location": "loc_2",
                "width": 1920,
                "height": 1080,
                "corrupt": True,
            },
            {
                "id": "img_leopard_cat",
                "datetime": "2019-01-01 21:00:00+00:00",
                "file_name": "public/lao/loc_3/lcat.jpg",
                "seq_id": "seq_5",
                "frame_num": 0,
                "location": "loc_3",
                "width": 1920,
                "height": 1080,
                "corrupt": False,
            },
        ],
        "annotations": [
            {"id": "a1", "image_id": "img_pig_day_1", "category_id": 12},
            {"id": "a2", "image_id": "img_pig_day_2_same_seq", "category_id": 12},
            {"id": "a3", "image_id": "img_pig_private", "category_id": 12},
            {"id": "a4", "image_id": "img_deer_night", "category_id": 22},
            {"id": "a5", "image_id": "img_deer_corrupt", "category_id": 22},
            {"id": "a6", "image_id": "img_leopard_cat", "category_id": 70},
        ],
    }

    json_path = tmp_path / "swg_fixture.json"
    json_path.write_text(json.dumps(fixture), encoding="utf-8")
    reports_dir = tmp_path / "reports"

    summary = inspect_swg_metadata(json_path, reports_dir, per_species_per_domain_limit=1)

    assert summary.total_images == 6
    assert summary.public_images == 5
    assert summary.private_images == 1
    assert summary.corrupt_images == 1
    assert summary.download_plan_counts["wild_boar"] == {"day": 1, "night": 0}
    assert summary.download_plan_counts["deer"] == {"day": 0, "night": 1}
    # leopard_cat is NOT mapped to leopard
    assert summary.download_plan_counts["leopard"] == {"day": 0, "night": 0}

    assert (reports_dir / "swg_metadata_report.json").is_file()
    assert (reports_dir / "swg_category_counts.csv").is_file()
    assert (reports_dir / "swg_species_availability.csv").is_file()
    assert (reports_dir / "swg_download_plan.csv").is_file()

    with (reports_dir / "swg_download_plan.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {r["image_id"] for r in rows} == {"img_pig_day_1", "img_deer_night"}
