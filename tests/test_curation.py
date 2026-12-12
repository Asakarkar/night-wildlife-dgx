"""Unit tests for Milestone 14: visual domain verification and dataset curation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml
from PIL import Image

from src.quality import run_visual_curation
from src.utils.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")


def test_visual_curation_outputs_and_reversibility(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))

    # Create a small synthetic dataset with:
    # 1. Normal day image + near-duplicate day image
    # 2. Washed-out IR image labeled as day -> exclude
    # 3. Normal IR night image
    # 4. Very dark day color image -> day (canopy shade)
    _make_image(tmp_path / "datasets/raw/day/deer/d1.png", (70, 150, 210))
    _make_image(tmp_path / "datasets/raw/day/deer/d2.png", (70, 150, 210))
    _make_image(tmp_path / "datasets/raw/day/deer/d_whiteout.png", (210, 210, 210))
    _make_image(tmp_path / "datasets/raw/day/deer/d_shade.png", (30, 42, 28))
    _make_image(tmp_path / "datasets/raw/night/deer/n1.png", (40, 40, 40))

    (tmp_path / "datasets/manifests").mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=base.training,
    )

    curation_dir = tmp_path / "reports" / "curation"
    summary = run_visual_curation(cfg, curation_dir=curation_dir)

    assert summary["total_images"] == 5
    assert summary["recommended_counts"]["exclude"] >= 1
    assert summary["near_duplicate_cluster_stats"]["total_clusters"] >= 1

    # Verify all 6 required files exist
    for fname in (
        "visual_domain_review.csv",
        "near_duplicate_clusters.csv",
        "curation_summary.json",
        "final_dataset_manifest.csv",
        "excluded_images.csv",
        "uncertain_images.csv",
    ):
        assert (curation_dir / fname).is_file(), f"Missing {fname}"

    # Verify original files were never deleted or moved
    assert (tmp_path / "datasets/raw/day/deer/d_whiteout.png").is_file()

    # Verify final_dataset_manifest.csv covers all 5 images
    with (curation_dir / "final_dataset_manifest.csv").open("r", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 5

    # Verify JSON summary is valid
    loaded = json.loads((curation_dir / "curation_summary.json").read_text(encoding="utf-8"))
    assert loaded["total_images"] == 5
