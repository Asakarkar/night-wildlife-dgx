"""Unit and integration tests for Milestone 15: CycleGAN preprocessing pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import yaml
from PIL import Image

from src.data import UnpairedCycleGANDataset, create_cyclegan_dataloader, preprocess_curated_dataset
from src.models import CycleGAN
from src.utils.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_rgb_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")


def test_preprocessing_and_training_loader_integration(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))
    ds_cfg["loader"]["num_workers"] = 0

    day_1 = tmp_path / "datasets/raw/day/deer/d1.png"
    day_2 = tmp_path / "datasets/raw/day/tiger/t1.png"
    night_1 = tmp_path / "datasets/raw/night/deer/n1.png"
    excl_1 = tmp_path / "datasets/raw/day/deer/excl.png"
    unc_1 = tmp_path / "datasets/raw/night/deer/unc.png"

    _make_rgb_image(day_1, (100, 160, 200))
    _make_rgb_image(day_2, (120, 170, 90))
    _make_rgb_image(night_1, (20, 25, 35))
    _make_rgb_image(excl_1, (240, 240, 240))
    _make_rgb_image(unc_1, (90, 90, 90))

    manifest_path = tmp_path / "reports/curation/final_dataset_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "relative_path",
        "species",
        "source_name",
        "original_domain",
        "recommended_domain",
        "curation_status",
        "location",
        "seq_id",
        "datetime",
        "width",
        "height",
        "sha256",
        "match_level",
        "classification_basis",
        "near_duplicate_cluster_id",
        "cluster_role",
        "curation_notes",
    ]
    rows = [
        {
            "image_id": "d1",
            "relative_path": "datasets/raw/day/deer/d1.png",
            "species": "deer",
            "source_name": "swg",
            "original_domain": "day",
            "recommended_domain": "day",
            "curation_status": "approved_day",
            "location": "loc_1",
            "seq_id": "seq_1",
            "near_duplicate_cluster_id": "cluster_0001",
            "cluster_role": "representative",
        },
        {
            "image_id": "t1",
            "relative_path": "datasets/raw/day/tiger/t1.png",
            "species": "tiger",
            "source_name": "wcs",
            "original_domain": "day",
            "recommended_domain": "day",
            "curation_status": "approved_day",
            "location": "loc_2",
            "seq_id": "seq_2",
        },
        {
            "image_id": "n1",
            "relative_path": "datasets/raw/night/deer/n1.png",
            "species": "deer",
            "source_name": "swg",
            "original_domain": "night",
            "recommended_domain": "night",
            "curation_status": "approved_night",
            "location": "loc_3",
            "seq_id": "seq_3",
        },
        {
            "image_id": "excl",
            "relative_path": "datasets/raw/day/deer/excl.png",
            "species": "deer",
            "source_name": "swg",
            "original_domain": "day",
            "recommended_domain": "exclude",
            "curation_status": "excluded",
        },
        {
            "image_id": "unc",
            "relative_path": "datasets/raw/night/deer/unc.png",
            "species": "deer",
            "source_name": "swg",
            "original_domain": "night",
            "recommended_domain": "uncertain",
            "curation_status": "uncertain",
        },
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=base.training,
    )
    cfg.training["batch_size"] = 2

    summary = preprocess_curated_dataset(cfg, load_size=286, crop_size=256)
    assert summary.included_images == 3
    assert summary.excluded_or_uncertain_skipped == 2
    assert summary.domain_counts == {"day": 2, "night": 1}
    assert summary.validation["all_inputs_readable"] is True
    assert summary.validation["all_processed_rgb"] is True
    assert summary.validation["no_excluded_or_uncertain_included"] is True

    proc_root = tmp_path / "datasets/processed/cyclegan"
    assert (proc_root / "manifest.csv").is_file()
    assert (proc_root / "preprocessing_summary.json").is_file()
    assert len(list((proc_root / "day").glob("*.png"))) == 2
    assert len(list((proc_root / "night").glob("*.png"))) == 1

    # Verify metadata preservation in manifest.csv
    with (proc_root / "manifest.csv").open("r", encoding="utf-8") as handle:
        proc_rows = list(csv.DictReader(handle))
    assert len(proc_rows) == 3
    deer_row = next(r for r in proc_rows if r["image_id"] == "d1")
    assert deer_row["near_duplicate_cluster_id"] == "cluster_0001"
    assert deer_row["cluster_role"] == "representative"
    assert deer_row["location"] == "loc_1"

    # Verify reproducible training crop (256x256) + flip + normalization
    ds1 = UnpairedCycleGANDataset.from_config(cfg, use_processed=True, is_train=True)
    ds2 = UnpairedCycleGANDataset.from_config(cfg, use_processed=True, is_train=True)
    s1 = ds1[0]
    s2 = ds2[0]
    assert s1["A"].shape == (3, 256, 256)
    assert s1["B"].shape == (3, 256, 256)
    assert torch.allclose(s1["A"], s2["A"])
    assert torch.allclose(s1["B"], s2["B"])
    assert s1["A"].min().item() >= -1.0 and s1["A"].max().item() <= 1.0

    # Verify DataLoader + CycleGAN forward pass compatibility
    loader = create_cyclegan_dataloader(cfg, use_processed=True, is_train=True, num_workers=0)
    batch = next(iter(loader))
    model = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    with torch.no_grad():
        out = model(batch["A"], batch["B"])
    assert out["fake_night"].shape == (2, 3, 256, 256)

    loaded_json = json.loads((proc_root / "preprocessing_summary.json").read_text(encoding="utf-8"))
    assert loaded_json["included_images"] == 3
