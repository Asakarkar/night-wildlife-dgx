"""Contact sheet generation for visual inspection of wildlife datasets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def _render_contact_sheet(
    items: list[dict[str, Any]],
    project_root: Path,
    output_path: Path,
    title: str,
    max_items: int = 16,
    cols: int = 4,
    thumb_size: tuple[int, int] = (256, 192),
) -> Path | None:
    """Render a labeled grid contact sheet of up to max_items images."""
    selected = [item for item in items if item.get("readable")][:max_items]
    if not selected:
        return None

    rows = math.ceil(len(selected) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.9), dpi=120)
    if rows == 1 and cols == 1:
        axes_list = [axes]
    elif rows == 1 or cols == 1:
        axes_list = list(axes)
    else:
        axes_list = [ax for row in axes for ax in row]

    for ax in axes_list:
        ax.axis("off")

    for ax, rec in zip(axes_list, selected):
        img_path = project_root / rec["relative_path"]
        try:
            with Image.open(img_path) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail(thumb_size, Image.Resampling.BILINEAR)
                ax.imshow(thumb)
        except Exception:
            ax.text(0.5, 0.5, "Unreadable", ha="center", va="center", fontsize=8)

        short_name = rec["filename"]
        if len(short_name) > 26:
            short_name = short_name[:12] + "..." + short_name[-11:]
        caption = (
            f"{short_name}\n"
            f"{rec['species']} | {rec['provisional_domain']} | Y={rec.get('mean_brightness')}"
        )
        ax.set_title(caption, fontsize=7, pad=3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_quality_contact_sheets(
    audit_summary: dict[str, Any],
    project_root: Path,
    output_dir: Path | None = None,
    max_items_per_sheet: int = 16,
) -> list[Path]:
    """Generate all required contact sheets from a run_quality_audit() summary."""
    sheets_dir = output_dir or (project_root / "reports" / "quality" / "contact_sheets")
    sheets_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = audit_summary.get("records", [])
    generated: list[Path] = []

    # 1. Per-species contact sheets (balanced sample of day + night)
    species_names = sorted({r["species"] for r in records})
    for sp in species_names:
        sp_day = [r for r in records if r["species"] == sp and r["provisional_domain"] == "day"]
        sp_night = [r for r in records if r["species"] == sp and r["provisional_domain"] == "night"]
        half = max_items_per_sheet // 2
        sample = sp_day[:half] + sp_night[:half]
        out = _render_contact_sheet(
            sample,
            project_root,
            sheets_dir / f"species_{sp}.png",
            title=f"Species Sample: {sp} (Day + Night)",
            max_items=max_items_per_sheet,
        )
        if out:
            generated.append(out)

    # 2. Day & Night domain sheets (spanning species)
    for dom in ("day", "night"):
        dom_sample: list[dict[str, Any]] = []
        for sp in species_names:
            dom_sample.extend(
                [r for r in records if r["species"] == sp and r["provisional_domain"] == dom][:4]
            )
        out = _render_contact_sheet(
            dom_sample,
            project_root,
            sheets_dir / f"domain_{dom}.png",
            title=f"Provisional Domain Sample: {dom.upper()}",
            max_items=max_items_per_sheet,
        )
        if out:
            generated.append(out)

    # 3. Infrared / Monochrome images
    ir_recs = [r for r in records if r.get("is_monochrome_ir")]
    out = _render_contact_sheet(
        ir_recs,
        project_root,
        sheets_dir / "infrared_monochrome.png",
        title=f"Infrared / Monochrome Images (total={len(ir_recs)})",
        max_items=max_items_per_sheet,
    )
    if out:
        generated.append(out)

    # 4. Low-quality / lowest sharpness or smallest resolution
    readable_recs = [r for r in records if r.get("readable")]
    low_q = sorted(
        readable_recs,
        key=lambda r: (
            min(r.get("width") or 9999, r.get("height") or 9999) < 256,
            -(r.get("blur_laplacian_var") or 0.0),
        ),
        reverse=True,
    )
    out = _render_contact_sheet(
        low_q,
        project_root,
        sheets_dir / "low_quality_or_small.png",
        title="Lowest Sharpness / Smallest Resolution Sample",
        max_items=max_items_per_sheet,
    )
    if out:
        generated.append(out)

    # 5. Suspicious or ambiguous illumination / review-flagged images
    suspicious = [
        r
        for r in records
        if r.get("illumination_flag") not in {"consistent_provisional", "unreadable"}
        or r.get("review_reasons")
    ]
    out = _render_contact_sheet(
        suspicious,
        project_root,
        sheets_dir / "suspicious_or_ambiguous.png",
        title=f"Flagged for Manual Review (total={len(suspicious)})",
        max_items=max_items_per_sheet,
    )
    if out:
        generated.append(out)

    return generated
