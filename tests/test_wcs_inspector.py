"""Unit tests for WCS Camera Traps tiger metadata inspection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data.wcs_inspector import inspect_wcs_metadata


def test_inspect_wcs_metadata_fixture(tmp_path: Path) -> None:
    specieslist = tmp_path / "wcs_specieslist.csv"
    specieslist.write_text("panthera tigris,3\ntigrisoma lineatum,1\n", encoding="utf-8")

    fixture = {
        "info": {"version": "1.0", "description": "WCS Test"},
        "categories": [
            {"id": 40, "name": "tigrisoma lineatum", "count": 1},
            {"id": 154, "name": "panthera tigris", "count": 4},
        ],
        "images": [
            {
                "id": "t_day_1",
                "file_name": "animals/0036/0353.jpg",
                "seq_id": "seq_1",
                "location": "loc_1",
                "country_code": "idn",
                "match_level": 0,
                "datetime": "2019-01-01 10:00:00.000",
                "width": 800,
                "height": 600,
                "corrupt": False,
            },
            {
                "id": "t_night_1",
                "file_name": "animals/0036/0354.jpg",
                "seq_id": "seq_2",
                "location": "loc_2",
                "country_code": "lao",
                "match_level": 1,
                "datetime": "2019-01-01 22:00:00.000",
                "width": 800,
                "height": 600,
                "corrupt": False,
            },
            {
                "id": "t_twilight",
                "file_name": "animals/0036/0355.jpg",
                "seq_id": "seq_3",
                "location": "loc_2",
                "country_code": "idn",
                "match_level": 0,
                "datetime": "2019-01-01 18:10:00.000",
                "width": 800,
                "height": 600,
                "corrupt": False,
            },
            {
                "id": "heron_1",
                "file_name": "animals/0036/0356.jpg",
                "seq_id": "seq_4",
                "location": "loc_3",
                "country_code": "bol",
                "match_level": 0,
                "datetime": "2019-01-01 12:00:00.000",
                "width": 800,
                "height": 600,
                "corrupt": False,
            },
        ],
        "annotations": [
            {"id": "a1", "image_id": "t_day_1", "category_id": 154},
            {"id": "a2", "image_id": "t_night_1", "category_id": 154},
            {"id": "a3", "image_id": "t_twilight", "category_id": 154},
            {"id": "a4", "image_id": "heron_1", "category_id": 40},
        ],
    }

    json_path = tmp_path / "wcs_fixture.json"
    json_path.write_text(json.dumps(fixture), encoding="utf-8")
    reports_dir = tmp_path / "reports"

    summary = inspect_wcs_metadata(
        json_path,
        reports_dir,
        specieslist_csv=specieslist,
        per_domain_limit=5,
    )

    assert summary.tiger_availability["total_non_corrupt"] == 3
    assert summary.tiger_availability["eligible_day_images"] == 1
    assert summary.tiger_availability["eligible_night_images"] == 1
    assert summary.tiger_availability["unknown_or_twilight_images"] == 1
    # tigrisoma lineatum must NOT be mapped to tiger
    assert summary.download_plan_counts == {"day": 1, "night": 1}

    assert (reports_dir / "wcs_metadata_report.json").is_file()
    assert (reports_dir / "wcs_category_counts.csv").is_file()
    assert (reports_dir / "wcs_tiger_availability.csv").is_file()
    assert (reports_dir / "wcs_tiger_download_plan.csv").is_file()

    with (reports_dir / "wcs_tiger_download_plan.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {r["original_image_id"] for r in rows} == {"t_day_1", "t_night_1"}
