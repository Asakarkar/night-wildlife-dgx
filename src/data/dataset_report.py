"""Comprehensive dataset audit and reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.data.duplicate_detector import DuplicateReport, compute_file_sha256, detect_duplicates
from src.data.image_validator import ImageCheckResult, validate_image_directory
from src.data.metadata_manager import MetadataManager, MetadataValidationResult
from src.utils.config import ProjectConfig


@dataclass
class DatasetAuditReport:
    """Full audit report covering directories, images, duplicates, metadata, and split separation."""

    valid: bool
    domain_counts: dict[str, int] = field(default_factory=dict)
    species_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    evaluation_night_count: int = 0
    corrupted_images: list[str] = field(default_factory=list)
    duplicate_report: DuplicateReport | None = None
    metadata_validation: MetadataValidationResult | None = None
    train_eval_overlap: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _collect_images(directory: Path, valid_extensions: set[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        item
        for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in valid_extensions
    )


def generate_dataset_report(
    config: ProjectConfig,
    check_images: bool = True,
    check_duplicates: bool = True,
) -> DatasetAuditReport:
    """Run all dataset validation checks and return an audit report."""
    paths_cfg = config.dataset["paths"]
    image_cfg = config.dataset["image"]
    validation_cfg = config.dataset.get("validation", {})
    species_list: list[str] = [s.lower() for s in config.dataset.get("species", {}).get("targets", [])]
    valid_extensions = {ext.lower() for ext in image_cfg["extensions"]}
    min_w = int(image_cfg.get("min_width", 64))
    min_h = int(image_cfg.get("min_height", 64))
    verify_headers = bool(validation_cfg.get("verify_image_headers", True))

    raw_day_dir = config.resolve_path(paths_cfg["raw_day"])
    raw_night_dir = config.resolve_path(paths_cfg["raw_night"])
    eval_night_dir = config.resolve_path(paths_cfg.get("evaluation_night", "datasets/evaluation/night"))
    manifests_dir = config.resolve_path(paths_cfg.get("manifests", "datasets/manifests"))
    manifest_filename = config.dataset.get("download", {}).get("manifest_filename", "download_manifest.json")

    day_images = _collect_images(raw_day_dir, valid_extensions)
    night_images = _collect_images(raw_night_dir, valid_extensions)
    eval_images = _collect_images(eval_night_dir, valid_extensions)

    species_counts: dict[str, dict[str, int]] = {"day": {}, "night": {}}
    for sp in species_list:
        species_counts["day"][sp] = len(_collect_images(raw_day_dir / sp, valid_extensions))
        species_counts["night"][sp] = len(_collect_images(raw_night_dir / sp, valid_extensions))

    corrupted: list[str] = []
    if check_images:
        checks: list[ImageCheckResult] = []
        checks.extend(validate_image_directory(raw_day_dir, valid_extensions, min_w, min_h, verify_headers))
        checks.extend(validate_image_directory(raw_night_dir, valid_extensions, min_w, min_h, verify_headers))
        checks.extend(validate_image_directory(eval_night_dir, valid_extensions, min_w, min_h, verify_headers))
        corrupted = [f"{res.path}: {res.error}" for res in checks if not res.valid]

    all_train_images = day_images + night_images
    dup_report = detect_duplicates(all_train_images) if check_duplicates else None

    # Check strict separation between training (raw) and evaluation images by content hash
    train_eval_overlap: list[str] = []
    if all_train_images and eval_images:
        train_hashes = {compute_file_sha256(p) for p in all_train_images}
        for eval_path in eval_images:
            if compute_file_sha256(eval_path) in train_hashes:
                train_eval_overlap.append(str(eval_path))

    # Validate metadata manifest
    manifest_manager = MetadataManager(manifests_dir / manifest_filename)
    manifest_data = manifest_manager.load()
    records = manifest_data.get("records", [])
    require_metadata = bool(validation_cfg.get("require_metadata", False))
    meta_validation = MetadataManager.validate_records(
        records=records,
        allowed_species=set(species_list),
        allowed_domains={"day", "night"},
        image_files=all_train_images,
        project_root=config.project_root,
        require_metadata=require_metadata,
    )

    warnings: list[str] = []
    if not day_images:
        warnings.append("No daytime images found.")
    if not night_images:
        warnings.append("No nighttime images found.")
    if dup_report and dup_report.duplicate_count > 0:
        warnings.append(f"Detected {dup_report.duplicate_count} duplicate image(s) in training set.")
    if train_eval_overlap:
        warnings.append(f"Detected {len(train_eval_overlap)} overlapping image(s) between train and evaluation.")

    is_valid = (
        not corrupted
        and (dup_report is None or dup_report.duplicate_count == 0)
        and not train_eval_overlap
        and meta_validation.valid
    )

    return DatasetAuditReport(
        valid=is_valid,
        domain_counts={"day": len(day_images), "night": len(night_images)},
        species_counts=species_counts,
        evaluation_night_count=len(eval_images),
        corrupted_images=corrupted,
        duplicate_report=dup_report,
        metadata_validation=meta_validation,
        train_eval_overlap=train_eval_overlap,
        warnings=warnings,
    )


def save_dataset_report(report: DatasetAuditReport, output_path: Path) -> Path:
    """Write dataset audit report to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable: dict[str, Any] = asdict(report)
    if report.duplicate_report is not None:
        serializable["duplicate_report"]["duplicate_groups"] = {
            k: [str(p) for p in v] for k, v in report.duplicate_report.duplicate_groups.items()
        }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)
    return output_path
