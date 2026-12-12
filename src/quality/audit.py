"""Comprehensive dataset quality audit for night-wildlife-gan."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.data.duplicate_detector import compute_file_sha256
from src.data.metadata_manager import MetadataManager
from src.utils.config import ProjectConfig


@dataclass
class ImageQualityRecord:
    """Quality, illumination, integrity, and provenance metrics for one image."""

    relative_path: str
    filename: str
    species: str
    provisional_domain: str
    source_name: str
    readable: bool
    width: int | None
    height: int | None
    mode: str | None
    is_grayscale_mode: bool
    is_monochrome_ir: bool
    mean_brightness: float | None
    brightness_std: float | None
    mean_channel_diff: float | None
    blur_laplacian_var: float | None
    sha256: str | None
    dhash_int: int | None
    location: str
    seq_id: str
    match_level: str
    has_bbox: bool
    bbox_valid: bool | None
    illumination_flag: str
    review_reasons: list[str] = field(default_factory=list)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def _analyze_single_image(
    img_path: Path,
    project_root: Path,
    manifest_rec: dict[str, Any] | None,
    min_width: int,
    min_height: int,
) -> ImageQualityRecord:
    rel_path = img_path.resolve().relative_to(project_root.resolve()).as_posix()
    parts = img_path.parts
    # Expected layout: .../raw/{day|night}/{species}/{filename}
    species = img_path.parent.name.lower()
    provisional_domain = img_path.parent.parent.name.lower()

    meta = (manifest_rec or {}).get("metadata", {}) or {}
    source_name = str((manifest_rec or {}).get("source_name", "unknown"))
    location = str(meta.get("location", ""))
    seq_id = str(meta.get("seq_id", ""))
    match_level = str(meta.get("match_level", ""))

    bbox = meta.get("bbox")
    has_bbox = isinstance(bbox, list) and len(bbox) == 4
    bbox_valid: bool | None = None

    review_reasons: list[str] = []
    if manifest_rec is None:
        review_reasons.append("missing_manifest_record")
    if match_level and match_level not in {"0", ""}:
        review_reasons.append(f"sequence_propagated_label_match_level_{match_level}")

    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            img.load()
            width, height = img.size
            mode = img.mode
            dhash_val = compute_dhash(img)
            rgb_img = img.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.float32)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        review_reasons.append(f"corrupted_image:{exc}")
        return ImageQualityRecord(
            relative_path=rel_path,
            filename=img_path.name,
            species=species,
            provisional_domain=provisional_domain,
            source_name=source_name,
            readable=False,
            width=None,
            height=None,
            mode=None,
            is_grayscale_mode=False,
            is_monochrome_ir=False,
            mean_brightness=None,
            brightness_std=None,
            mean_channel_diff=None,
            blur_laplacian_var=None,
            sha256=None,
            dhash_int=None,
            location=location,
            seq_id=seq_id,
            match_level=match_level,
            has_bbox=has_bbox,
            bbox_valid=bbox_valid,
            illumination_flag="unreadable",
            review_reasons=review_reasons,
        )

    sha256 = compute_file_sha256(img_path)
    is_grayscale_mode = mode in {"L", "LA", "1"}

    # Luminance & channel difference (detects IR/monochrome images saved as 3-channel RGB)
    gray_arr = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
    mean_brightness = float(np.mean(gray_arr))
    brightness_std = float(np.std(gray_arr))
    ch_diff = np.maximum(
        np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 1]),
        np.abs(rgb_arr[:, :, 1] - rgb_arr[:, :, 2]),
    )
    mean_channel_diff = float(np.mean(ch_diff))
    is_monochrome_ir = is_grayscale_mode or (mean_channel_diff < 2.5)

    # Blur / sharpness metric via Laplacian variance on resized 256x256 grayscale
    gray_u8 = cv2.resize(gray_arr.astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
    blur_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())

    if width < min_width or height < min_height:
        review_reasons.append(f"small_resolution_{width}x{height}")
    if width < 256 or height < 256:
        review_reasons.append(f"below_target_256px_{width}x{height}")
    if blur_var < 25.0:
        review_reasons.append("very_low_sharpness_or_blur")

    # Validate bbox if present (do not invent bboxes when missing)
    if has_bbox:
        bx, by, bw, bh = [float(v) for v in bbox]
        bbox_valid = (
            bw > 0
            and bh > 0
            and bx >= 0
            and by >= 0
            and (bx + bw) <= width
            and (by + bh) <= height
        )
        if not bbox_valid:
            review_reasons.append("invalid_bbox_bounds")

    # Illumination consistency check (timestamp-derived labels remain provisional)
    illumination_flag = "consistent_provisional"
    if provisional_domain == "day":
        if is_monochrome_ir:
            illumination_flag = "day_label_but_monochrome_ir"
            review_reasons.append("day_label_but_monochrome_ir")
        elif mean_brightness < 45.0:
            illumination_flag = "day_label_but_very_dark"
            review_reasons.append("day_label_but_very_dark")
    elif provisional_domain == "night":
        if (not is_monochrome_ir) and mean_brightness > 130.0:
            illumination_flag = "night_label_but_bright_color"
            review_reasons.append("night_label_but_bright_color")

    return ImageQualityRecord(
        relative_path=rel_path,
        filename=img_path.name,
        species=species,
        provisional_domain=provisional_domain,
        source_name=source_name,
        readable=True,
        width=width,
        height=height,
        mode=mode,
        is_grayscale_mode=is_grayscale_mode,
        is_monochrome_ir=is_monochrome_ir,
        mean_brightness=round(mean_brightness, 2),
        brightness_std=round(brightness_std, 2),
        mean_channel_diff=round(mean_channel_diff, 2),
        blur_laplacian_var=round(blur_var, 2),
        sha256=sha256,
        dhash_int=dhash_val,
        location=location,
        seq_id=seq_id,
        match_level=match_level,
        has_bbox=has_bbox,
        bbox_valid=bbox_valid,
        illumination_flag=illumination_flag,
        review_reasons=review_reasons,
    )


def run_quality_audit(
    config: ProjectConfig,
    quality_reports_dir: Path | None = None,
    near_dup_threshold: int = 4,
) -> dict[str, Any]:
    """Run comprehensive quality audit on all raw day/night images and write reports."""
    paths_cfg = config.dataset["paths"]
    image_cfg = config.dataset["image"]
    valid_exts = {ext.lower() for ext in image_cfg["extensions"]}
    min_w = int(image_cfg.get("min_width", 64))
    min_h = int(image_cfg.get("min_height", 64))

    reports_dir = quality_reports_dir or (config.project_root / "reports" / "quality")
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifests_dir = config.resolve_path(paths_cfg.get("manifests", "datasets/manifests"))
    manifest_name = config.dataset.get("download", {}).get("manifest_filename", "download_manifest.json")
    manifest_data = MetadataManager(manifests_dir / manifest_name).load()
    manifest_by_rel: dict[str, dict[str, Any]] = {}
    for rec in manifest_data.get("records", []):
        rel = Path(str(rec.get("relative_path", ""))).as_posix()
        if rel:
            manifest_by_rel[rel] = rec

    all_paths: list[Path] = []
    for key in ("raw_day", "raw_night"):
        base = config.resolve_path(paths_cfg[key])
        if base.is_dir():
            all_paths.extend(
                sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts)
            )

    records: list[ImageQualityRecord] = []
    for p in all_paths:
        rel = p.resolve().relative_to(config.project_root.resolve()).as_posix()
        records.append(
            _analyze_single_image(
                img_path=p,
                project_root=config.project_root,
                manifest_rec=manifest_by_rel.get(rel),
                min_width=min_w,
                min_height=min_h,
            )
        )

    # Exact SHA-256 duplicates
    sha_groups: dict[str, list[ImageQualityRecord]] = defaultdict(list)
    for r in records:
        if r.sha256:
            sha_groups[r.sha256].append(r)
    exact_dup_count = 0
    for grp in sha_groups.values():
        if len(grp) > 1:
            exact_dup_count += len(grp) - 1
            for item in grp[1:]:
                item.review_reasons.append("exact_sha256_duplicate")

    # Near-duplicate detection via dHash within same (species, provisional_domain)
    near_dup_pairs: list[tuple[str, str, int]] = []
    by_bucket: dict[tuple[str, str], list[ImageQualityRecord]] = defaultdict(list)
    for r in records:
        if r.dhash_int is not None:
            by_bucket[(r.species, r.provisional_domain)].append(r)

    for bucket_recs in by_bucket.values():
        n = len(bucket_recs)
        for i in range(n):
            ri = bucket_recs[i]
            assert ri.dhash_int is not None
            for j in range(i + 1, n):
                rj = bucket_recs[j]
                assert rj.dhash_int is not None
                if ri.sha256 == rj.sha256:
                    continue
                dist = hamming_distance(ri.dhash_int, rj.dhash_int)
                if dist <= near_dup_threshold:
                    near_dup_pairs.append((ri.relative_path, rj.relative_path, dist))
                    if "near_duplicate_dhash" not in rj.review_reasons:
                        rj.review_reasons.append("near_duplicate_dhash")

    # 1. species_distribution.csv
    sp_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"day": 0, "night": 0})
    for r in records:
        sp_counts[r.species][r.provisional_domain] += 1

    with (reports_dir / "species_distribution.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["species", "day_count", "night_count", "total_count"])
        for sp in sorted(sp_counts):
            d_cnt = sp_counts[sp]["day"]
            n_cnt = sp_counts[sp]["night"]
            writer.writerow([sp, d_cnt, n_cnt, d_cnt + n_cnt])

    # 2. illumination_analysis.csv
    with (reports_dir / "illumination_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "relative_path",
                "species",
                "provisional_domain",
                "is_grayscale_mode",
                "is_monochrome_ir",
                "mean_brightness",
                "brightness_std",
                "mean_channel_diff",
                "illumination_flag",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.relative_path,
                    r.species,
                    r.provisional_domain,
                    r.is_grayscale_mode,
                    r.is_monochrome_ir,
                    r.mean_brightness,
                    r.brightness_std,
                    r.mean_channel_diff,
                    r.illumination_flag,
                ]
            )

    # 3. resolution_analysis.csv
    res_counter: Counter[tuple[int | None, int | None, str | None]] = Counter(
        (r.width, r.height, r.mode) for r in records
    )
    with (reports_dir / "resolution_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["width", "height", "mode", "image_count"])
        for (w, h, mode), cnt in sorted(res_counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            writer.writerow([w, h, mode, cnt])

    # 4. location_distribution.csv
    loc_counter: Counter[tuple[str, str, str, str]] = Counter(
        (r.species, r.provisional_domain, r.source_name, r.location or "unknown") for r in records
    )
    with (reports_dir / "location_distribution.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["species", "provisional_domain", "source_name", "location", "image_count", "share_pct"])
        for (sp, dom, src, loc), cnt in sorted(loc_counter.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
            dom_total = sp_counts[sp][dom] or 1
            writer.writerow([sp, dom, src, loc, cnt, round(100.0 * cnt / dom_total, 2)])

    # 5. annotation_quality.csv
    with (reports_dir / "annotation_quality.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "relative_path",
                "species",
                "provisional_domain",
                "source_name",
                "match_level",
                "has_bbox",
                "bbox_valid",
                "annotation_type",
            ]
        )
        for r in records:
            ann_type = "bbox_and_class" if r.has_bbox else "image_or_sequence_class_label_only"
            writer.writerow(
                [
                    r.relative_path,
                    r.species,
                    r.provisional_domain,
                    r.source_name,
                    r.match_level,
                    r.has_bbox,
                    r.bbox_valid,
                    ann_type,
                ]
            )

    # 6. manual_review.csv
    manual_review_records = [r for r in records if r.review_reasons]
    with (reports_dir / "manual_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "relative_path",
                "species",
                "provisional_domain",
                "source_name",
                "mean_brightness",
                "is_monochrome_ir",
                "blur_laplacian_var",
                "illumination_flag",
                "review_reasons",
            ]
        )
        for r in manual_review_records:
            writer.writerow(
                [
                    r.relative_path,
                    r.species,
                    r.provisional_domain,
                    r.source_name,
                    r.mean_brightness,
                    r.is_monochrome_ir,
                    r.blur_laplacian_var,
                    r.illumination_flag,
                    ";".join(r.review_reasons),
                ]
            )

    # Summary JSON
    corrupted_count = sum(1 for r in records if not r.readable)
    grayscale_mode_count = sum(1 for r in records if r.is_grayscale_mode)
    monochrome_ir_count = sum(1 for r in records if r.is_monochrome_ir)
    illum_flag_counts = Counter(r.illumination_flag for r in records)
    reason_counts = Counter(reason for r in records for reason in r.review_reasons)
    bbox_count = sum(1 for r in records if r.has_bbox)

    # High-concentration camera locations (>20% of a species/domain bucket)
    concentrated_locations: list[dict[str, Any]] = []
    for (sp, dom, src, loc), cnt in loc_counter.items():
        dom_total = sp_counts[sp][dom]
        if dom_total >= 10 and (cnt / dom_total) > 0.20:
            concentrated_locations.append(
                {
                    "species": sp,
                    "domain": dom,
                    "location": loc,
                    "count": cnt,
                    "domain_total": dom_total,
                    "share_pct": round(100.0 * cnt / dom_total, 2),
                }
            )

    summary: dict[str, Any] = {
        "total_images": len(records),
        "provisional_domain_counts": {
            "day": sum(1 for r in records if r.provisional_domain == "day"),
            "night": sum(1 for r in records if r.provisional_domain == "night"),
        },
        "species_distribution": dict(sp_counts),
        "integrity": {
            "readable_images": len(records) - corrupted_count,
            "corrupted_images": corrupted_count,
            "grayscale_mode_images": grayscale_mode_count,
            "monochrome_or_ir_images": monochrome_ir_count,
            "exact_sha256_duplicates": exact_dup_count,
            "near_duplicate_dhash_pairs": len(near_dup_pairs),
            "below_256px_images": sum(
                1 for r in records if r.readable and ((r.width or 0) < 256 or (r.height or 0) < 256)
            ),
        },
        "illumination_flags": dict(illum_flag_counts),
        "annotations": {
            "images_with_bbox": bbox_count,
            "images_without_bbox": len(records) - bbox_count,
            "sequence_propagated_labels": sum(
                1 for r in records if r.match_level and r.match_level not in {"0", ""}
            ),
        },
        "concentrated_locations_over_20pct": concentrated_locations,
        "manual_review_total": len(manual_review_records),
        "manual_review_reason_counts": dict(reason_counts),
        "records": [asdict(r) for r in records],
    }

    # Save JSON without bulky per-record list in the top-level summary? Keep top-level concise + readable.
    summary_to_save = {k: v for k, v in summary.items() if k != "records"}
    with (reports_dir / "dataset_quality_report.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_to_save, handle, indent=2)

    return summary
