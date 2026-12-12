"""Command-line entry point for night-wildlife-gan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data import UnpairedCycleGANDataset, create_cyclegan_dataloader
from src.data.dataset_report import generate_dataset_report, save_dataset_report
from src.data.downloader.selective_downloader import SelectiveDownloader
from src.data.validation import validate_dataset_directories
from src.training import CycleGANTrainer
from src.utils.config import ProjectConfig, load_config
from src.utils.device import detect_device
from src.utils.exceptions import ConfigurationError, NightWildlifeGANError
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
        choices=["validate", "info", "download", "audit-data", "train"],
        default="validate",
        help="Execution mode: validate, info, download (selective), audit-data, or train.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume CycleGAN training from (--mode train).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional total epochs override when running --mode train.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run subdirectory under checkpoints/outputs/experiments (--mode train).",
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


def _resolve_resume_checkpoint(
    config: ProjectConfig,
    checkpoint_dir: Path,
    cli_resume: Path | None,
) -> Path | None:
    if cli_resume is not None:
        return cli_resume if cli_resume.is_absolute() else (config.project_root / cli_resume).resolve()

    ckpt_cfg = config.training.get("checkpoints", {})
    if not bool(ckpt_cfg.get("resume", False)):
        return None

    resume_epoch = ckpt_cfg.get("resume_epoch")
    if resume_epoch is not None:
        return checkpoint_dir / f"cyclegan_epoch_{int(resume_epoch):04d}.pth"
    return checkpoint_dir / "cyclegan_latest.pth"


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
        elif args.mode == "train":
            if args.epochs is not None:
                if args.epochs <= 0:
                    raise ConfigurationError(f"--epochs must be positive, got {args.epochs}.")
                config.training["epochs"]["total"] = int(args.epochs)

            ckpt_base = config.resolve_path(config.training["checkpoints"]["dir"])
            out_base = config.resolve_path(log_cfg.get("outputs_dir", "outputs"))
            exp_base = config.resolve_path(log_cfg.get("experiments_dir", "experiments"))
            if args.run_name:
                ckpt_dir = ckpt_base / args.run_name
                outputs_dir = out_base / args.run_name
                experiments_dir = exp_base / args.run_name
            else:
                ckpt_dir = ckpt_base
                outputs_dir = out_base
                experiments_dir = exp_base

            resume_path = _resolve_resume_checkpoint(config, ckpt_dir, args.resume)

            dataloader = create_cyclegan_dataloader(
                config,
                random_pair=True,
                use_processed=True,
                is_train=True,
            )
            eval_dataset = UnpairedCycleGANDataset.from_config(
                config,
                random_pair=False,
                use_processed=True,
                is_train=False,
            )
            first_eval = eval_dataset[0]
            eval_sample = {
                "A": first_eval["A"].unsqueeze(0),
                "B": first_eval["B"].unsqueeze(0),
            }

            trainer = CycleGANTrainer(
                config=config,
                logger=logger,
                checkpoint_dir=ckpt_dir,
                outputs_dir=outputs_dir,
                experiments_dir=experiments_dir,
            )
            logger.info(
                "Starting CycleGAN training on processed dataset (%d samples/epoch, total_epochs=%d, resume=%s).",
                len(dataloader.dataset),
                trainer.total_epochs,
                str(resume_path) if resume_path is not None else "None",
            )
            summary = trainer.fit(
                dataloader,
                resume_path=resume_path,
                eval_sample=eval_sample,
            )
            logger.info(
                "Training finished -> epochs_completed=%d, global_step=%d, metrics_csv=%s",
                summary["epochs_completed"],
                summary["global_step"],
                summary["metrics_csv"],
            )

        return 0

    except NightWildlifeGANError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
