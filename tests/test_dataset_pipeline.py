"""Unit tests for Milestone 3: dataset downloader, validation, and CycleGAN loader."""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import threading
from io import BytesIO
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from src.data.cyclegan_dataset import UnpairedCycleGANDataset, create_cyclegan_dataloader
from src.data.dataset_report import generate_dataset_report
from src.data.downloader.filters import DomainFilter, QuotaTracker, SpeciesFilter
from src.data.downloader.selective_downloader import SelectiveDownloader
from src.data.downloader.sources import DatasetSourceConfig
from src.data.duplicate_detector import detect_duplicates
from src.data.image_validator import validate_image_file
from src.data.metadata_manager import MetadataManager
from src.models import CycleGAN
from src.utils.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (96, 96)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _create_isolated_config(tmp_path: Path, per_species: int = 2) -> ProjectConfig:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))
    ds_cfg["targets"]["per_species_per_domain"] = per_species
    ds_cfg["targets"]["per_domain"] = per_species * 5
    ds_cfg["targets"]["total_images"] = per_species * 10
    ds_cfg["download"]["rate_limit_delay_seconds"] = 0.0

    for rel in (
        "datasets/raw/day",
        "datasets/raw/night",
        "datasets/processed",
        "datasets/synthetic",
        "datasets/combined",
        "datasets/evaluation/night",
        "datasets/manifests",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    return ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=base.training,
    )


def test_species_filtering() -> None:
    sf = SpeciesFilter(
        target_species=["deer", "elephant", "tiger", "leopard", "wild_boar"],
        aliases={"deer": ["chital", "sambar"], "wild_boar": ["sus scrofa"]},
    )
    assert sf.match("Deer") == "deer"
    assert sf.match("Chital") == "deer"
    assert sf.match("Sus scrofa") == "wild_boar"
    assert sf.match("Bengal Tiger") is None or sf.match("tiger") == "tiger"
    assert sf.match("red fox") is None


def test_domain_filtering_strict() -> None:
    df = DomainFilter()
    assert df.classify("daytime") == "day"
    assert df.classify("nighttime infrared") == "night"
    assert df.classify("11:30:00") == "day"
    assert df.classify("23:15:00") == "night"
    # Never assume unknown or twilight illumination is day or night
    assert df.classify("unknown") is None
    assert df.classify("") is None
    assert df.classify("18:30:00") is None


def test_quota_tracker_limits() -> None:
    qt = QuotaTracker(per_species_per_domain=2, per_domain=3, total_images=5)
    assert qt.can_accept("day", "deer")
    qt.record("day", "deer")
    qt.record("day", "deer")
    assert not qt.can_accept("day", "deer")  # per-species limit reached
    assert qt.can_accept("day", "tiger")
    qt.record("day", "tiger")
    assert not qt.can_accept("day", "leopard")  # per-domain limit reached
    assert qt.can_accept("night", "deer")


def test_selective_downloader_resumption_and_dedup(tmp_path: Path) -> None:
    serve_dir = tmp_path / "server_files"
    serve_dir.mkdir()
    (serve_dir / "deer_day_1.png").write_bytes(_make_png_bytes((200, 180, 100)))
    (serve_dir / "deer_day_2.png").write_bytes(_make_png_bytes((210, 170, 90)))
    # Duplicate content of deer_day_1 under another filename
    (serve_dir / "deer_day_dup.png").write_bytes(_make_png_bytes((200, 180, 100)))
    (serve_dir / "tiger_night_1.png").write_bytes(_make_png_bytes((15, 20, 35)))

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, format, *args):
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), QuietHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        try:
            manifest_file = tmp_path / "source_manifest.json"
            manifest_entries = [
                {
                    "image_id": "img_1",
                    "url": f"http://127.0.0.1:{port}/deer_day_1.png",
                    "species": "deer",
                    "domain": "daytime",
                },
                {
                    "image_id": "img_2_dup",
                    "url": f"http://127.0.0.1:{port}/deer_day_dup.png",
                    "species": "deer",
                    "domain": "daytime",
                },
                {
                    "image_id": "img_3",
                    "url": f"http://127.0.0.1:{port}/deer_day_2.png",
                    "species": "deer",
                    "domain": "daytime",
                },
                {
                    "image_id": "img_4_unknown_domain",
                    "url": f"http://127.0.0.1:{port}/tiger_night_1.png",
                    "species": "tiger",
                    "domain": "unknown",
                },
                {
                    "image_id": "img_5_wrong_species",
                    "url": f"http://127.0.0.1:{port}/tiger_night_1.png",
                    "species": "fox",
                    "domain": "night",
                },
                {
                    "image_id": "img_6_night",
                    "url": f"http://127.0.0.1:{port}/tiger_night_1.png",
                    "species": "tiger",
                    "domain": "nighttime",
                },
            ]
            manifest_file.write_text(json.dumps(manifest_entries), encoding="utf-8")

            cfg = _create_isolated_config(tmp_path, per_species=5)
            sources = [
                DatasetSourceConfig(
                    name="local_test_manifest",
                    source_type="metadata_manifest",
                    enabled=True,
                    selective_download=True,
                    requires_full_archive=False,
                    manifest_path=str(manifest_file),
                ),
                DatasetSourceConfig(
                    name="archive_dataset",
                    source_type="archive_only",
                    enabled=True,
                    selective_download=False,
                    requires_full_archive=True,
                ),
            ]

            downloader = SelectiveDownloader(cfg)
            stats_first = downloader.run(dry_run=False, sources_override=sources)

            assert stats_first.inspected == 6
            assert stats_first.filtered_domain == 1
            assert stats_first.filtered_species == 1
            assert stats_first.skipped_duplicate == 1
            assert stats_first.downloaded == 3
            assert stats_first.archive_only_sources == ["archive_dataset"]

            # Second run tests download resumption (skips already-downloaded files)
            stats_second = downloader.run(dry_run=False, sources_override=sources)
            assert stats_second.downloaded == 0
            assert stats_second.skipped_existing == 3
        finally:
            httpd.shutdown()


def test_corrupted_images_and_duplicates_and_metadata(tmp_path: Path) -> None:
    cfg = _create_isolated_config(tmp_path)
    day_deer = tmp_path / "datasets/raw/day/deer"
    night_tiger = tmp_path / "datasets/raw/night/tiger"
    day_deer.mkdir(parents=True, exist_ok=True)
    night_tiger.mkdir(parents=True, exist_ok=True)

    valid_img = day_deer / "valid.png"
    valid_img.write_bytes(_make_png_bytes((120, 140, 160), size=(128, 128)))
    dup_img = day_deer / "dup.png"
    dup_img.write_bytes(_make_png_bytes((120, 140, 160), size=(128, 128)))
    corrupt_img = night_tiger / "corrupt.png"
    corrupt_img.write_bytes(b"not-a-valid-png-file")

    assert validate_image_file(valid_img, min_width=64, min_height=64).valid is True
    assert validate_image_file(corrupt_img, min_width=64, min_height=64).valid is False

    dup_report = detect_duplicates([valid_img, dup_img, corrupt_img])
    assert dup_report.duplicate_count == 1

    meta_res = MetadataManager.validate_records(
        records=[
            {
                "image_id": "bad_1",
                "relative_path": "datasets/raw/day/deer/valid.png",
                "species": "unicorn",
                "domain": "twilight",
                "status": "downloaded",
            }
        ],
        allowed_species={"deer", "tiger"},
        allowed_domains={"day", "night"},
        image_files=[valid_img],
        project_root=tmp_path,
        require_metadata=True,
    )
    assert meta_res.valid is False
    assert len(meta_res.invalid_species) == 1
    assert len(meta_res.invalid_domains) == 1

    audit = generate_dataset_report(cfg)
    assert audit.valid is False
    assert len(audit.corrupted_images) == 1


def test_unpaired_cyclegan_dataset_loader_and_normalization(tmp_path: Path) -> None:
    cfg = _create_isolated_config(tmp_path)
    cfg.dataset["image"]["height"] = 64
    cfg.dataset["image"]["width"] = 64
    cfg.dataset["loader"]["num_workers"] = 0
    cfg.training["batch_size"] = 2

    day_dir = tmp_path / "datasets/raw/day/deer"
    night_dir = tmp_path / "datasets/raw/night/deer"
    day_dir.mkdir(parents=True, exist_ok=True)
    night_dir.mkdir(parents=True, exist_ok=True)

    # Unequal domain sizes: 5 daytime images vs 2 nighttime images
    for i in range(5):
        (day_dir / f"day_{i}.png").write_bytes(_make_png_bytes((200, 100 + i * 10, 50), size=(80, 80)))
    for i in range(2):
        (night_dir / f"night_{i}.png").write_bytes(_make_png_bytes((10, 20 + i * 5, 40), size=(90, 90)))

    ds1 = UnpairedCycleGANDataset.from_config(cfg, random_pair=True)
    ds2 = UnpairedCycleGANDataset.from_config(cfg, random_pair=True)
    assert len(ds1) == 5

    sample1 = ds1[0]
    sample2 = ds2[0]
    assert sample1["A"].shape == (3, 64, 64)
    assert sample1["B"].shape == (3, 64, 64)
    assert sample1["B_path"] == sample2["B_path"]  # reproducible sampling with seed
    assert sample1["A"].min().item() >= -1.0 and sample1["A"].max().item() <= 1.0
    assert sample1["B"].min().item() >= -1.0 and sample1["B"].max().item() <= 1.0

    loader = create_cyclegan_dataloader(cfg, num_workers=0)
    batch = next(iter(loader))
    assert batch["A"].shape == (2, 3, 64, 64)
    assert batch["B"].shape == (2, 3, 64, 64)

    # Verify compatibility with existing CycleGAN architecture
    model = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    with torch.no_grad():
        out = model(batch["A"], batch["B"])
    assert out["fake_night"].shape == (2, 3, 64, 64)
