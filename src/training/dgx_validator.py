"""DGX / CUDA training environment and 5-batch smoke-test validator."""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.data import create_cyclegan_dataloader
from src.models import CycleGAN
from src.training.trainer import CycleGANTrainer
from src.utils.config import ProjectConfig


@dataclass
class DGXValidationReport:
    """Structured report for environment, transfer, config, GPU, and smoke-test checks."""

    environment: dict[str, Any] = field(default_factory=dict)
    transfer_validation: dict[str, Any] = field(default_factory=dict)
    config_validation: dict[str, Any] = field(default_factory=dict)
    gpu_validation: dict[str, Any] = field(default_factory=dict)
    smoke_test: dict[str, Any] = field(default_factory=dict)
    ready_for_full_training: bool = False
    blocking_issues: list[str] = field(default_factory=list)


def inspect_environment(project_root: Path) -> dict[str, Any]:
    """Collect OS, Python, PyTorch, CUDA, GPU, CPU, and disk information."""
    cuda_avail = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_avail else 0
    gpus: list[dict[str, Any]] = []
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        gpus.append(
            {
                "index": idx,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "multi_processor_count": props.multi_processor_count,
            }
        )

    disk = shutil.disk_usage(project_root)
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_avail else None,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "cpu_count": os.cpu_count(),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
    }


def validate_project_transfer(config: ProjectConfig) -> dict[str, Any]:
    """Verify dependencies, configs, processed dataset, and output directories exist."""
    deps = ["torch", "cv2", "numpy", "PIL", "yaml", "matplotlib", "pytest"]
    dep_status = {d: importlib.util.find_spec(d) is not None for d in deps}

    proc_dir = config.resolve_path(config.dataset["paths"]["processed"]) / "cyclegan"
    day_count = len(list((proc_dir / "day").glob("*.png"))) if (proc_dir / "day").is_dir() else 0
    night_count = len(list((proc_dir / "night").glob("*.png"))) if (proc_dir / "night").is_dir() else 0

    checks = {
        "dependencies_ok": all(dep_status.values()),
        "dependencies": dep_status,
        "configs_present": all(
            (config.config_dir / name).is_file()
            for name in ("dataset.yaml", "model.yaml", "training.yaml")
        ),
        "processed_day_images": day_count,
        "processed_night_images": night_count,
        "processed_manifest_present": (proc_dir / "manifest.csv").is_file(),
        "checkpoints_dir_present": config.resolve_path(config.training["checkpoints"]["dir"]).is_dir(),
        "outputs_dir_present": config.resolve_path(config.training["logging"]["outputs_dir"]).is_dir(),
    }
    checks["all_passed"] = (
        checks["dependencies_ok"]
        and checks["configs_present"]
        and day_count > 0
        and night_count > 0
        and checks["processed_manifest_present"]
    )
    return checks


def validate_training_config(config: ProjectConfig) -> dict[str, Any]:
    """Verify the 200-epoch CycleGAN training configuration parameters."""
    t = config.training
    m = config.model
    expected = {
        "architecture_cyclegan": m.get("architecture") == "cyclegan",
        "n_blocks_9": m.get("generator", {}).get("n_blocks") == 9,
        "image_size_256": t.get("image_size") == 256,
        "batch_size_1": t.get("batch_size") == 1,
        "epochs_200": t.get("epochs", {}).get("total") == 200,
        "decay_start_100": t.get("epochs", {}).get("decay_start") == 100,
        "optimizer_adam": t.get("optimizer", {}).get("type") == "adam",
        "lr_0_0002": float(t.get("optimizer", {}).get("lr", 0)) == 0.0002,
        "beta1_0_5": float(t.get("optimizer", {}).get("beta1", 0)) == 0.5,
        "beta2_0_999": float(t.get("optimizer", {}).get("beta2", 0)) == 0.999,
        "gan_mode_lsgan": t.get("gan_mode") == "lsgan",
        "cycle_a_10": float(t.get("loss_weights", {}).get("cycle_a", 0)) == 10.0,
        "cycle_b_10": float(t.get("loss_weights", {}).get("cycle_b", 0)) == 10.0,
        "identity_5": float(t.get("loss_weights", {}).get("identity", 0)) == 5.0,
    }
    return {"checks": expected, "all_passed": all(expected.values())}


def validate_cuda_execution(config: ProjectConfig) -> dict[str, Any]:
    """Verify CUDA tensor allocation, CycleGAN forward/backward, and gradients."""
    if not torch.cuda.is_available():
        return {
            "executed": False,
            "reason": "CUDA is not available in the current environment.",
            "all_passed": False,
        }

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    model = CycleGAN.from_config(config, device=device)
    x_day = torch.randn(1, 3, 256, 256, device=device)
    x_night = torch.randn(1, 3, 256, 256, device=device)

    out = model(x_day, x_night)
    g_loss = (
        out["rec_day"].abs().mean()
        + out["rec_night"].abs().mean()
        + model.discriminate_day(out["fake_day"]).pow(2).mean()
        + model.discriminate_night(out["fake_night"]).pow(2).mean()
    )
    g_loss.backward()

    d_loss = (
        model.discriminate_day(x_day).pow(2).mean()
        + model.discriminate_night(x_night).pow(2).mean()
    )
    d_loss.backward()

    grad_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for net in (model.G, model.F, model.D_A, model.D_B)
        for p in net.parameters()
        if p.requires_grad
    )
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    return {
        "executed": True,
        "device_name": torch.cuda.get_device_name(0),
        "gradients_valid_all_4_networks": grad_ok,
        "peak_vram_mb": peak_mb,
        "all_passed": grad_ok,
    }


def run_dgx_validation(
    config: ProjectConfig,
    report_path: Path | None = None,
    smoke_batches: int = 5,
    require_cuda_for_smoke: bool = True,
) -> DGXValidationReport:
    """Run full DGX environment, transfer, config, GPU, and 5-batch smoke validation."""
    env = inspect_environment(config.project_root)
    transfer = validate_project_transfer(config)
    cfg_val = validate_training_config(config)
    gpu_val = validate_cuda_execution(config)

    blocking: list[str] = []
    if not transfer["all_passed"]:
        blocking.append("Project transfer validation failed.")
    if not cfg_val["all_passed"]:
        blocking.append("Training configuration validation failed.")
    if not gpu_val["all_passed"]:
        blocking.append(gpu_val.get("reason", "CUDA GPU validation failed."))

    smoke_res: dict[str, Any] = {"executed": False}
    if transfer["all_passed"] and (not require_cuda_for_smoke or env["cuda_available"]):
        loader = create_cyclegan_dataloader(config, use_processed=True, is_train=True, num_workers=0)
        trainer = CycleGANTrainer(
            config,
            checkpoint_dir=config.project_root / "checkpoints" / "dgx_smoke_test",
            outputs_dir=config.project_root / "outputs" / "dgx_smoke_test",
            experiments_dir=config.project_root / "experiments" / "dgx_smoke_test",
        )
        t0 = time.perf_counter()
        if env["cuda_available"]:
            torch.cuda.reset_peak_memory_stats(trainer.device)
        res = trainer.fit(loader, num_epochs=1, max_batches_per_epoch=smoke_batches)
        elapsed = time.perf_counter() - t0
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(trainer.device) / (1024**2), 2)
            if env["cuda_available"]
            else 0.0
        )
        smoke_res = {
            "executed": True,
            "batches": smoke_batches,
            "elapsed_sec": round(elapsed, 3),
            "sec_per_batch": round(elapsed / max(1, smoke_batches), 3),
            "peak_vram_mb": peak_vram_mb,
            "checkpoints": res["saved_checkpoints"],
            "samples": res["saved_samples"],
            "last_epoch_metrics": res["last_epoch_metrics"],
        }
    elif require_cuda_for_smoke and not env["cuda_available"]:
        smoke_res = {
            "executed": False,
            "reason": "Skipped GPU performance smoke test because CUDA is unavailable on this host.",
        }

    report = DGXValidationReport(
        environment=env,
        transfer_validation=transfer,
        config_validation=cfg_val,
        gpu_validation=gpu_val,
        smoke_test=smoke_res,
        ready_for_full_training=len(blocking) == 0 and smoke_res.get("executed", False),
        blocking_issues=blocking,
    )

    out_path = report_path or (config.project_root / "reports" / "dgx_validation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(report), handle, indent=2)

    return report
