"""Dataset directory and image presence validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.utils.config import ProjectConfig
from src.utils.exceptions import DatasetValidationError


@dataclass
class DatasetValidationReport:
    """Summary of dataset directory validation."""

    valid: bool
    checked_dirs: dict[str, Path] = field(default_factory=dict)
    missing_dirs: list[str] = field(default_factory=list)
    domain_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _count_images(directory: Path, valid_extensions: set[str]) -> int:
    """Recursively count files in directory matching allowed image extensions."""
    return sum(
        1
        for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in valid_extensions
    )


def validate_dataset_directories(
    config: ProjectConfig,
    strict: bool = False,
) -> DatasetValidationReport:
    """Validate that all configured dataset directories exist and optionally contain images."""
    paths_cfg = config.dataset["paths"]
    image_cfg = config.dataset["image"]
    validation_cfg = config.dataset["validation"]

    valid_extensions = {ext.lower() for ext in image_cfg["extensions"]}
    min_images = int(validation_cfg.get("min_images_per_domain", 0))
    if strict and min_images < 1:
        min_images = 1

    checked_dirs: dict[str, Path] = {}
    missing_dirs: list[str] = []
    warnings: list[str] = []

    required_keys = ["raw_day", "raw_night", "processed", "synthetic", "combined"]
    if "evaluation_night" in paths_cfg:
        required_keys.append("evaluation_night")

    for key in required_keys:
        resolved = config.resolve_path(paths_cfg[key])
        checked_dirs[key] = resolved
        if not resolved.is_dir():
            missing_dirs.append(f"{key} ({resolved})")

    if missing_dirs:
        raise DatasetValidationError(
            "Missing required dataset directories: " + "; ".join(missing_dirs)
        )

    day_count = _count_images(checked_dirs["raw_day"], valid_extensions)
    night_count = _count_images(checked_dirs["raw_night"], valid_extensions)
    domain_counts = {"raw_day": day_count, "raw_night": night_count}

    if day_count == 0:
        warnings.append(f"No images found in raw_day directory: {checked_dirs['raw_day']}")
    if night_count == 0:
        warnings.append(f"No images found in raw_night directory: {checked_dirs['raw_night']}")

    if day_count < min_images or night_count < min_images:
        raise DatasetValidationError(
            f"Insufficient images for training/validation (min_images_per_domain={min_images}): "
            f"raw_day={day_count}, raw_night={night_count}."
        )

    return DatasetValidationReport(
        valid=True,
        checked_dirs=checked_dirs,
        missing_dirs=missing_dirs,
        domain_counts=domain_counts,
        warnings=warnings,
    )
