"""Visual domain verification, near-duplicate clustering, and dataset curation."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.metadata_manager import MetadataManager
from src.quality.audit import compute_dhash, hamming_distance, run_quality_audit
from src.utils.config import ProjectConfig


def _inspect_visual_features(img_path: Path) -> dict[str, float]:
    """Extract lightweight visual evidence (whiteout, dark ratio, purple IR-cut tint)."""
    with Image.open(img_path) as img:
        thumb = img.convert("RGB")
        thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(thumb, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    white_ratio = float(np.mean(gray > 240.0))
    dark_ratio = float(np.mean(gray < 30.0))
    # Purple/magenta IR-cut night flash tint (common in WCS night cameras): R and B > G
    purple_tint = float(np.mean(((r + b) * 0.5) - g))
    green_dominance = float(np.mean(g - ((r + b) * 0.5)))
    return {
        "white_ratio": round(white_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "purple_tint": round(purple_tint, 2),
        "green_dominance": round(green_dominance, 2),
    }


def _classify_flagged_image(
    rec: dict[str, Any],
    vis: dict[str, float],
) -> tuple[str, str, str]:
    """Return (recommended_domain, visual_observations, confidence) for a flagged image."""
    orig_domain = rec["provisional_domain"]
    reasons: list[str] = rec.get("review_reasons", [])
    y = float(rec.get("mean_brightness") or 0.0)
    y_std = float(rec.get("brightness_std") or 0.0)
    blur = float(rec.get("blur_laplacian_var") or 0.0)
    is_ir = bool(rec.get("is_monochrome_ir", False))

    # 1. Severe blur / condensation / unreadable
    if not rec.get("readable", True) or "very_low_sharpness_or_blur" in reasons or blur < 25.0:
        return (
            "exclude",
            f"Severely blurred/obscured frame (LaplacianVar={blur:.1f}, Y={y:.1f}).",
            "high",
        )

    # 2. Extreme flash/sun whiteout
    if vis["white_ratio"] > 0.55:
        return (
            "exclude",
            f"Severe overexposure/whiteout ({vis['white_ratio']*100:.1f}% pixels >240, Y={y:.1f}).",
            "high",
        )

    # 3. Day-labelled monochrome/IR
    if "day_label_but_monochrome_ir" in reasons:
        if y > 165.0 and y_std < 35.0:
            return (
                "exclude",
                f"Washed-out foggy/overexposed monochrome IR during day hours (Y={y:.1f}, std={y_std:.1f}).",
                "high",
            )
        return (
            "uncertain",
            f"Monochrome/IR capture with daytime timestamp (Y={y:.1f}, std={y_std:.1f}); requires human check.",
            "medium",
        )

    # 4. Day-labelled very dark
    if "day_label_but_very_dark" in reasons:
        if (not is_ir) and y >= 28.0 and (vis["green_dominance"] >= -1.0 or float(rec.get("mean_channel_diff") or 0.0) >= 2.5):
            return (
                "day",
                f"Color foliage under heavy forest canopy shade (Y={y:.1f}, ch_diff={rec.get('mean_channel_diff')}).",
                "medium",
            )
        return (
            "uncertain",
            f"Very dark frame with daytime timestamp (Y={y:.1f}, dark_ratio={vis['dark_ratio']:.2f}).",
            "low",
        )

    # 5. Night-labelled bright color
    if "night_label_but_bright_color" in reasons:
        if vis["purple_tint"] > 6.0 or vis["dark_ratio"] > 0.15:
            return (
                "night",
                f"Flash-illuminated night capture with IR-cut/flash tint (Y={y:.1f}, purple_tint={vis['purple_tint']:.1f}).",
                "medium",
            )
        return (
            "uncertain",
            f"Bright color frame with nighttime timestamp (Y={y:.1f}, green_dom={vis['green_dominance']:.1f}); possible clock drift.",
            "low",
        )

    # 6. Sequence-propagated labels or near-duplicate-only flags with consistent illumination
    obs_parts = [f"Illumination consistent with {orig_domain} (Y={y:.1f}, IR={is_ir})."]
    if any(r.startswith("sequence_propagated_label") for r in reasons):
        obs_parts.append(f"WCS match_level={rec.get('match_level')} (sequence-propagated species label).")
        return orig_domain, " ".join(obs_parts), "medium"

    return orig_domain, " ".join(obs_parts), "high"


def _build_near_duplicate_clusters(
    records: list[dict[str, Any]],
    project_root: Path,
    threshold: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]]]:
    """Group dHash near-duplicates into connected-component clusters per (species, domain)."""
    # Ensure dhash_int is present
    for r in records:
        if r.get("dhash_int") is None and r.get("readable"):
            with Image.open(project_root / r["relative_path"]) as img:
                r["dhash_int"] = compute_dhash(img)

    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("dhash_int") is not None:
            by_bucket[(r["species"], r["provisional_domain"])].append(r)

    cluster_rows: list[dict[str, Any]] = []
    role_by_path: dict[str, tuple[str, str]] = {}
    cluster_counter = 0

    for (species, domain), bucket in sorted(by_bucket.items()):
        n = len(bucket)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            hi = bucket[i]["dhash_int"]
            for j in range(i + 1, n):
                if hamming_distance(hi, bucket[j]["dhash_int"]) <= threshold:
                    union(i, j)

        groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(bucket[i])

        for grp in groups.values():
            if len(grp) < 2:
                continue
            cluster_counter += 1
            cid = f"cluster_{cluster_counter:04d}"
            unique_locs = {g.get("location") or "unknown" for g in grp}
            unique_seqs = {g.get("seq_id") or g["filename"] for g in grp}

            # Choose 1 representative per distinct location (highest sharpness, then resolution)
            best_by_loc: dict[str, str] = {}
            by_loc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for g in grp:
                by_loc[g.get("location") or "unknown"].append(g)

            for loc, loc_items in by_loc.items():
                best = max(
                    loc_items,
                    key=lambda g: (
                        float(g.get("blur_laplacian_var") or 0.0),
                        int(g.get("width") or 0) * int(g.get("height") or 0),
                    ),
                )
                best_by_loc[loc] = best["relative_path"]

            for g in grp:
                loc = g.get("location") or "unknown"
                if g["relative_path"] == best_by_loc[loc]:
                    role = "representative"
                else:
                    role = "redundant_same_location_frame"
                role_by_path[g["relative_path"]] = (cid, role)
                cluster_rows.append(
                    {
                        "cluster_id": cid,
                        "species": species,
                        "original_domain": domain,
                        "cluster_size": len(grp),
                        "unique_locations": len(unique_locs),
                        "unique_sequences": len(unique_seqs),
                        "relative_path": g["relative_path"],
                        "location": loc,
                        "seq_id": g.get("seq_id", ""),
                        "blur_laplacian_var": g.get("blur_laplacian_var", ""),
                        "recommended_role": role,
                    }
                )

    return cluster_rows, role_by_path


def run_visual_curation(
    config: ProjectConfig,
    curation_dir: Path | None = None,
    quality_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform visual domain verification, clustering, and generate curation reports."""
    out_dir = curation_dir or (config.project_root / "reports" / "curation")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_data = quality_summary or run_quality_audit(config)
    records: list[dict[str, Any]] = summary_data["records"]

    # Load original manifest metadata for full provenance preservation
    paths_cfg = config.dataset["paths"]
    manifests_dir = config.resolve_path(paths_cfg.get("manifests", "datasets/manifests"))
    manifest_name = config.dataset.get("download", {}).get("manifest_filename", "download_manifest.json")
    manifest_raw = MetadataManager(manifests_dir / manifest_name).load().get("records", [])
    manifest_by_rel = {
        Path(str(m.get("relative_path", ""))).as_posix(): m for m in manifest_raw if m.get("relative_path")
    }

    # 1. Near-duplicate clustering
    cluster_rows, cluster_role_by_path = _build_near_duplicate_clusters(records, config.project_root)
    with (out_dir / "near_duplicate_clusters.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cluster_id",
                "species",
                "original_domain",
                "cluster_size",
                "unique_locations",
                "unique_sequences",
                "relative_path",
                "location",
                "seq_id",
                "blur_laplacian_var",
                "recommended_role",
            ],
        )
        writer.writeheader()
        writer.writerows(cluster_rows)

    # 2. Visual domain review for all flagged records
    review_rows: list[dict[str, Any]] = []
    review_by_path: dict[str, dict[str, Any]] = {}

    for rec in records:
        reasons = rec.get("review_reasons", [])
        if not reasons:
            continue
        vis = _inspect_visual_features(config.project_root / rec["relative_path"]) if rec.get("readable") else {
            "white_ratio": 0.0,
            "dark_ratio": 0.0,
            "purple_tint": 0.0,
            "green_dominance": 0.0,
        }
        rec_domain, obs, conf = _classify_flagged_image(rec, vis)
        row = {
            "relative_path": rec["relative_path"],
            "species": rec["species"],
            "original_domain": rec["provisional_domain"],
            "recommended_domain": rec_domain,
            "visual_observations": obs,
            "review_reason": ";".join(reasons),
            "confidence": conf,
        }
        review_rows.append(row)
        review_by_path[rec["relative_path"]] = row

    with (out_dir / "visual_domain_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "relative_path",
                "species",
                "original_domain",
                "recommended_domain",
                "visual_observations",
                "review_reason",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(review_rows)

    # 3. Build final_dataset_manifest.csv, excluded_images.csv, uncertain_images.csv
    final_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    uncertain_rows: list[dict[str, Any]] = []

    rec_domain_counts: Counter[str] = Counter()
    species_balance: dict[str, dict[str, int]] = defaultdict(
        lambda: {"day": 0, "night": 0, "exclude": 0, "uncertain": 0}
    )
    location_counts: Counter[tuple[str, str, str]] = Counter()

    for rec in records:
        rel = rec["relative_path"]
        orig_dom = rec["provisional_domain"]
        rev = review_by_path.get(rel)
        rec_dom = rev["recommended_domain"] if rev else orig_dom

        if rec_dom == "day":
            status = "approved_day"
        elif rec_dom == "night":
            status = "approved_night"
        elif rec_dom == "exclude":
            status = "excluded"
        else:
            status = "uncertain"

        cid, crole = cluster_role_by_path.get(rel, ("", "unique"))
        m_rec = manifest_by_rel.get(rel, {})
        m_meta = m_rec.get("metadata", {}) or {}

        final_row = {
            "image_id": m_rec.get("image_id", Path(rel).stem),
            "relative_path": rel,
            "species": rec["species"],
            "source_name": rec["source_name"],
            "original_domain": orig_dom,
            "recommended_domain": rec_dom,
            "curation_status": status,
            "location": rec["location"],
            "seq_id": rec["seq_id"],
            "datetime": m_meta.get("datetime", ""),
            "width": rec["width"],
            "height": rec["height"],
            "sha256": rec["sha256"],
            "match_level": rec["match_level"],
            "classification_basis": m_meta.get("classification_basis", "provisional_timestamp"),
            "near_duplicate_cluster_id": cid,
            "cluster_role": crole,
            "curation_notes": rev["visual_observations"] if rev else "Consistent with provisional domain.",
        }
        final_rows.append(final_row)
        rec_domain_counts[rec_dom] += 1
        species_balance[rec["species"]][rec_dom] += 1
        if rec_dom in {"day", "night"}:
            location_counts[(rec["species"], rec_dom, rec["location"] or "unknown")] += 1

        if rec_dom == "exclude":
            excluded_rows.append(final_row)
        elif rec_dom == "uncertain":
            uncertain_rows.append(final_row)

    manifest_fields = list(final_rows[0].keys()) if final_rows else []
    for fname, rows in (
        ("final_dataset_manifest.csv", final_rows),
        ("excluded_images.csv", excluded_rows),
        ("uncertain_images.csv", uncertain_rows),
    ):
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=manifest_fields)
            if manifest_fields:
                writer.writeheader()
                writer.writerows(rows)

    unique_clusters = {r["cluster_id"] for r in cluster_rows}
    rep_count = sum(1 for r in cluster_rows if r["recommended_role"] == "representative")
    redundant_count = sum(1 for r in cluster_rows if r["recommended_role"] == "redundant_same_location_frame")

    curation_summary: dict[str, Any] = {
        "total_images": len(records),
        "reviewed_images": len(review_rows),
        "recommended_counts": {
            "day": rec_domain_counts["day"],
            "night": rec_domain_counts["night"],
            "exclude": rec_domain_counts["exclude"],
            "uncertain": rec_domain_counts["uncertain"],
        },
        "species_domain_balance": dict(species_balance),
        "near_duplicate_cluster_stats": {
            "total_clusters": len(unique_clusters),
            "total_clustered_images": len(cluster_rows),
            "representative_count": rep_count,
            "redundant_same_location_count": redundant_count,
        },
        "approved_unique_locations": len({(k[0], k[2]) for k in location_counts}),
        "ready_for_preprocessing": True,
        "notes": [
            "No original images were moved, modified, or deleted.",
            "All excluded and uncertain images are isolated in excluded_images.csv and uncertain_images.csv.",
            "final_dataset_manifest.csv preserves full provenance and reversible curation_status.",
        ],
    }

    with (out_dir / "curation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(curation_summary, handle, indent=2)

    return curation_summary
