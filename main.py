"""Command-line entry point for night-wildlife-gan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data.dataset_report import generate_dataset_report, save_dataset_report
from src.data.downloader.selective_downloader import SelectiveDownloader
from src.data.validation import validate_dataset_directories
from src.utils.config import load_config
from src.utils.device import detect_device
from src.utils.exceptions import NightWildlifeGANError
from src.utils.logging import setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="night-wildlife-gan",
        description="CycleGAN framework for day-to-night wildlife image translation.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to the YAML configuration directory (defaults to ./configs).",
    )
    parser.add_argument(
        "--mode",
        choices=["validate", "info", "download", "audit-data"],
        default="validate",
        help="Execution mode: validate, info, download (selective), or audit-data.",
    )
    parser.add_argument(
        "--strict-data",
        action="store_true",
        help="Require at least one image in both raw day and raw night directories.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect metadata and report selective download plan without downloading files.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON output path when running --mode audit-data.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the night-wildlife-gan CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(config_dir=args.config_dir)
        log_cfg = config.training["logging"]
        logger = setup_logging(
            log_dir=config.resolve_path(log_cfg["dir"]),
            level=log_cfg.get("level", "INFO"),
        )

        device_cfg = config.training["device"]
        device_info = detect_device(
            preferred=device_cfg.get("preferred", "auto"),
            gpu_ids=device_cfg.get("gpu_ids", [0]),
        )

        logger.info("Initialized night-wildlife-gan foundation.")
        logger.info("Project root: %s", config.project_root)
        logger.info("Architecture: %s", config.model["architecture"])
        logger.info(
            "Device: %s (%s) | CUDA available: %s | GPUs: %d",
            device_info.device,
            device_info.device_name,
            device_info.cuda_available,
            device_info.gpu_count,
        )

        if args.mode in {"validate", "info"}:
            report = validate_dataset_directories(config, strict=args.strict_data)
            logger.info(
                "Dataset directories verified. Image counts -> day: %d, night: %d",
                report.domain_counts["raw_day"],
                report.domain_counts["raw_night"],
            )
            for warning in report.warnings:
                logger.warning(warning)
        elif args.mode == "download":
            downloader = SelectiveDownloader(config=config, logger=logger)
            stats = downloader.run(dry_run=args.dry_run)
            logger.info(
                "Selective download summary -> inspected=%d, downloaded=%d, skipped_existing=%d, "
                "skipped_duplicate=%d, filtered_species=%d, filtered_domain=%d, filtered_quota=%d, failed=%d",
                stats.inspected,
                stats.downloaded,
                stats.skipped_existing,
                stats.skipped_duplicate,
                stats.filtered_species,
                stats.filtered_domain,
                stats.filtered_quota,
                stats.failed,
            )
            if stats.archive_only_sources:
                logger.info(
                    "Archive-only sources (not auto-downloaded): %s",
                    ", ".join(stats.archive_only_sources),
                )
        elif args.mode == "audit-data":
            audit = generate_dataset_report(config)
            logger.info(
                "Dataset audit -> valid=%s, day=%d, night=%d, eval_night=%d, corrupted=%d, duplicates=%d",
                audit.valid,
                audit.domain_counts.get("day", 0),
                audit.domain_counts.get("night", 0),
                audit.evaluation_night_count,
                len(audit.corrupted_images),
                audit.duplicate_report.duplicate_count if audit.duplicate_report else 0,
            )
            if args.report_out is not None:
                save_dataset_report(audit, args.report_out)
                logger.info("Saved dataset audit report to %s", args.report_out)

        return 0

    except NightWildlifeGANError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
