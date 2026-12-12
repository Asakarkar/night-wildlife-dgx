"""Reproducible CycleGAN dataset preprocessing pipeline."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from src.utils.config import ProjectConfig
from src.utils.exceptions import DatasetValidationError

APPROVED_STATUSES = frozenset({"approved_day", "approved_night"})


@dataclass
class PreprocessingSummary:
    """Summary of CycleGAN dataset preprocessing and validation."""

    source_manifest: str
    output_dir: str
    load_size: int
    crop_size: int
    total_manifest_rows: int
    included_images: int
    excluded_or_uncertain_skipped: int
    domain_counts: dict[str, int] = field(default_factory=dict)
    species_domain_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)


def preprocess_curated_dataset(
    config: ProjectConfig,
    curated_manifest_path: Path | None = None,
    output_dir: Path | None = None,
    load_size: int = 286,
    crop_size: int = 256,
) -> PreprocessingSummary:
    """Create processed RGB copies (load_size x load_size) from approved curation manifest rows."""
    manifest_path = curated_manifest_path or (
        config.project_root / "reports" / "curation" / "final_dataset_manifest.csv"
    )
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Curated manifest not found: {manifest_path}")

    out_root = output_dir or (config.resolve_path(config.dataset["paths"]["processed"]) / "cyclegan")
    day_out = out_root / "day"
    night_out = out_root / "night"
    day_out.mkdir(parents=True, exist_ok=True)
    night_out.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    processed_rows: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    species_domain_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"day": 0, "night": 0})
    skipped_count = 0
    unreadable_errors: list[str] = []
    non_rgb_count = 0

    for row in rows:
        status = str(row.get("curation_status", "")).strip()
        if status not in APPROVED_STATUSES:
            skipped_count += 1
            continue

        approved_domain = str(row.get("recommended_domain", "")).strip().lower()
        if approved_domain not in {"day", "night"}:
            raise DatasetValidationError(
                f"Approved row {row.get('relative_path')} has invalid recommended_domain '{approved_domain}'."
            )

        src_rel = str(row["relative_path"])
        src_path = config.resolve_path(src_rel)
        if not src_path.is_file():
            unreadable_errors.append(f"Missing file: {src_path}")
            continue

        species = str(row.get("species", "unknown")).strip().lower()
        image_id = str(row.get("image_id", src_path.stem)).strip()
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in image_id)
        target_dir = day_out if approved_domain == "day" else night_out
        dest_path = target_dir / f"{species}__{safe_id}.png"

        try:
            with Image.open(src_path) as img:
                img.verify()
            with Image.open(src_path) as img:
                rgb_img = img.convert("RGB")
                resized = rgb_img.resize((load_size, load_size), resample=Image.Resampling.BICUBIC)
                if resized.mode != "RGB":
                    non_rgb_count += 1
                resized.save(dest_path, format="PNG")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            unreadable_errors.append(f"{src_rel}: {exc}")
            continue

        try:
            proc_rel = dest_path.resolve().relative_to(config.project_root.resolve()).as_posix()
        except ValueError:
            proc_rel = dest_path.as_posix()

        domain_counts[approved_domain] += 1
        species_domain_counts[species][approved_domain] += 1

        processed_rows.append(
            {
                "processed_path": proc_rel,
                "original_relative_path": src_rel,
                "image_id": image_id,
                "species": species,
                "approved_domain": approved_domain,
                "original_domain": row.get("original_domain", ""),
                "location": row.get("location", ""),
                "seq_id": row.get("seq_id", ""),
                "source_name": row.get("source_name", ""),
                "curation_status": status,
                "near_duplicate_cluster_id": row.get("near_duplicate_cluster_id", ""),
                "cluster_role": row.get("cluster_role", ""),
                "processed_width": load_size,
                "processed_height": load_size,
                "processed_mode": "RGB",
            }
        )

    if unreadable_errors:
        raise DatasetValidationError(
            f"Preprocessing failed on {len(unreadable_errors)} image(s): " + "; ".join(unreadable_errors[:5])
        )

    manifest_out = out_root / "manifest.csv"
    fieldnames = list(processed_rows[0].keys()) if processed_rows else []
    with manifest_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(processed_rows)

    validation = {
        "all_inputs_readable": len(unreadable_errors) == 0,
        "all_processed_rgb": non_rgb_count == 0,
        "no_excluded_or_uncertain_included": all(
            r["curation_status"] in APPROVED_STATUSES for r in processed_rows
        ),
        "both_domains_non_empty": domain_counts["day"] > 0 and domain_counts["night"] > 0,
        "unreadable_count": len(unreadable_errors),
        "non_rgb_count": non_rgb_count,
    }

    summary = PreprocessingSummary(
        source_manifest=str(manifest_path),
        output_dir=str(out_root),
        load_size=load_size,
        crop_size=crop_size,
        total_manifest_rows=len(rows),
        included_images=len(processed_rows),
        excluded_or_uncertain_skipped=skipped_count,
        domain_counts={"day": domain_counts["day"], "night": domain_counts["night"]},
        species_domain_counts={k: dict(v) for k, v in sorted(species_domain_counts.items())},
        validation=validation,
    )

    summary_out = out_root / "preprocessing_summary.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_manifest": summary.source_manifest,
                "output_dir": summary.output_dir,
                "load_size": summary.load_size,
                "crop_size": summary.crop_size,
                "total_manifest_rows": summary.total_manifest_rows,
                "included_images": summary.included_images,
                "excluded_or_uncertain_skipped": summary.excluded_or_uncertain_skipped,
                "domain_counts": summary.domain_counts,
                "species_domain_counts": summary.species_domain_counts,
                "validation": summary.validation,
            },
            handle,
            indent=2,
        )

    return summary
