"""Unit tests for the night-wildlife-gan project foundation."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from main import main
from src.data.validation import validate_dataset_directories
from src.utils.config import load_config
from src.utils.device import detect_device
from src.utils.exceptions import ConfigurationError, DatasetValidationError, DeviceError
from src.utils.logging import setup_logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_directory_structure_exists() -> None:
    expected_dirs = [
        "configs",
        "datasets/processed",
        "src/data",
        "src/models",
        "src/training",
        "src/generation",
        "src/quality",
        "src/integration",
        "src/detection",
        "src/evaluation",
        "src/utils",
        "experiments",
        "tests",
    ]
    for rel_dir in expected_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


@pytest.mark.parametrize(
    "module_name",
    ["torch", "cv2", "numpy", "PIL", "yaml", "matplotlib", "pytest"],
)
def test_dependency_imports(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_load_config() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    assert cfg.model["architecture"] == "cyclegan"
    assert cfg.dataset["image"]["height"] > 0
    assert cfg.dataset["image"]["width"] > 0
    assert cfg.training["batch_size"] > 0
    assert cfg.training["epochs"]["total"] > 0
    assert cfg.training["optimizer"]["lr"] > 0
    assert "loss_weights" in cfg.training
    assert "checkpoints" in cfg.training


def test_load_config_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_config(config_dir=tmp_path / "nonexistent", project_root=PROJECT_ROOT)


def test_load_config_rejects_non_cyclegan(tmp_path: Path) -> None:
    base_cfg = load_config(project_root=PROJECT_ROOT)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()

    (cfg_dir / "dataset.yaml").write_text(yaml.safe_dump(base_cfg.dataset), encoding="utf-8")
    (cfg_dir / "training.yaml").write_text(yaml.safe_dump(base_cfg.training), encoding="utf-8")

    bad_model = dict(base_cfg.model)
    bad_model["architecture"] = "other_gan"
    (cfg_dir / "model.yaml").write_text(yaml.safe_dump(bad_model), encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_config(config_dir=cfg_dir, project_root=PROJECT_ROOT)


def test_detect_device() -> None:
    cpu_info = detect_device(preferred="cpu")
    assert cpu_info.device_type == "cpu"

    auto_info = detect_device(preferred="auto")
    assert auto_info.device_type in {"cpu", "cuda"}

    with pytest.raises(DeviceError):
        detect_device(preferred="tpu")


def test_setup_logging(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    logger = setup_logging(log_dir=log_dir, level="INFO", logger_name="test_night_wildlife_gan")
    logger.info("Foundation test log entry.")
    for handler in logger.handlers:
        handler.flush()
    log_file = log_dir / "night_wildlife_gan.log"
    assert log_file.is_file()
    assert "Foundation test log entry." in log_file.read_text(encoding="utf-8")


def test_validate_dataset_directories(tmp_path: Path) -> None:
    # Missing directories in an empty root must raise DatasetValidationError
    empty_root_cfg = load_config(config_dir=PROJECT_ROOT / "configs", project_root=tmp_path)
    with pytest.raises(DatasetValidationError):
        validate_dataset_directories(empty_root_cfg, strict=False)

    # Create expected directory structure in isolated tmp_path without fabricating data
    for rel in (
        "datasets/raw/day",
        "datasets/raw/night",
        "datasets/processed",
        "datasets/synthetic",
        "datasets/combined",
        "datasets/evaluation/night",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    report = validate_dataset_directories(empty_root_cfg, strict=False)
    assert report.valid is True
    assert "raw_day" in report.domain_counts
    assert "raw_night" in report.domain_counts

    # Existing but empty raw directories must raise DatasetValidationError when strict=True
    with pytest.raises(DatasetValidationError):
        validate_dataset_directories(empty_root_cfg, strict=True)


def test_cli_main_validate(tmp_path: Path) -> None:
    base_cfg = load_config(project_root=PROJECT_ROOT)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = yaml.safe_load(yaml.safe_dump(base_cfg.dataset))
    for key in ("raw_day", "raw_night", "processed", "synthetic", "combined", "evaluation_night"):
        target_dir = tmp_path / ds_cfg["paths"][key]
        target_dir.mkdir(parents=True, exist_ok=True)
        ds_cfg["paths"][key] = str(target_dir)

    train_cfg = yaml.safe_load(yaml.safe_dump(base_cfg.training))
    train_cfg["logging"]["dir"] = str(tmp_path / "logs")

    (cfg_dir / "dataset.yaml").write_text(yaml.safe_dump(ds_cfg), encoding="utf-8")
    (cfg_dir / "model.yaml").write_text(yaml.safe_dump(base_cfg.model), encoding="utf-8")
    (cfg_dir / "training.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")

    exit_code = main(["--config-dir", str(cfg_dir), "--mode", "validate"])
    assert exit_code == 0
