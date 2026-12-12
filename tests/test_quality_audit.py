"""Unit tests for Milestone 13: comprehensive dataset quality audit and contact sheets."""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image

from src.quality import generate_quality_contact_sheets, run_quality_audit
from src.utils.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")


def test_quality_audit_and_contact_sheets_fixture(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))

    for rel in (
        "datasets/raw/day/deer",
        "datasets/raw/night/deer",
        "datasets/manifests",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    # 1. Normal daytime color image
    _make_image(tmp_path / "datasets/raw/day/deer/day_ok.png", (60, 140, 210), size=(256, 256))
    # 2. Monochrome/IR image labeled as day (must be flagged for manual illumination review)
    _make_image(tmp_path / "datasets/raw/day/deer/day_ir.png", (120, 120, 120), size=(256, 256))
    # 3. Bright color image labeled as night (must be flagged)
    _make_image(tmp_path / "datasets/raw/night/deer/night_bright.png", (180, 200, 160), size=(256, 256))
    # 4. Small resolution (<256px) dark night image
    _make_image(tmp_path / "datasets/raw/night/deer/night_small.png", (20, 20, 20), size=(128, 128))
    # 5. Corrupted image
    (tmp_path / "datasets/raw/night/deer/corrupt.png").write_bytes(b"corrupted-bytes")

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=base.training,
    )

    reports_dir = tmp_path / "reports" / "quality"
    summary = run_quality_audit(cfg, quality_reports_dir=reports_dir)

    assert summary["total_images"] == 5
    assert summary["integrity"]["corrupted_images"] == 1
    assert summary["integrity"]["readable_images"] == 4
    assert summary["illumination_flags"]["day_label_but_monochrome_ir"] == 1
    assert summary["illumination_flags"]["night_label_but_bright_color"] == 1
    assert summary["integrity"]["below_256px_images"] == 1

    for csv_name in (
        "dataset_quality_report.json",
        "species_distribution.csv",
        "illumination_analysis.csv",
        "resolution_analysis.csv",
        "location_distribution.csv",
        "annotation_quality.csv",
        "manual_review.csv",
    ):
        assert (reports_dir / csv_name).is_file(), f"Missing {csv_name}"

    sheets = generate_quality_contact_sheets(
        summary,
        project_root=tmp_path,
        output_dir=reports_dir / "contact_sheets",
        max_items_per_sheet=4,
    )
    assert len(sheets) >= 4
    for sheet in sheets:
        assert sheet.is_file()
