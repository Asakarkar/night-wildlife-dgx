"""Compute device detection supporting CPU and CUDA environments."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.utils.exceptions import DeviceError


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved compute device details."""

    device: torch.device
    device_type: str
    device_name: str
    cuda_available: bool
    gpu_count: int


def detect_device(preferred: str = "auto", gpu_ids: list[int] | None = None) -> DeviceInfo:
    """Detect and validate the compute device based on configuration."""
    normalized = preferred.strip().lower()
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    selected_gpu_ids = gpu_ids if gpu_ids else [0]

    if normalized not in {"auto", "cuda", "cpu"}:
        raise DeviceError(f"Unsupported device preference '{preferred}'. Use 'auto', 'cuda', or 'cpu'.")

    if normalized == "cpu" or (normalized == "auto" and not cuda_available):
        return DeviceInfo(
            device=torch.device("cpu"),
            device_type="cpu",
            device_name="CPU",
            cuda_available=cuda_available,
            gpu_count=gpu_count,
        )

    if not cuda_available:
        raise DeviceError("CUDA device requested, but torch.cuda.is_available() is False.")

    primary_gpu = selected_gpu_ids[0]
    if primary_gpu < 0 or primary_gpu >= gpu_count:
        raise DeviceError(
            f"Requested CUDA device index {primary_gpu} is out of range (available GPUs: {gpu_count})."
        )

    device = torch.device(f"cuda:{primary_gpu}")
    device_name = torch.cuda.get_device_name(primary_gpu)
    return DeviceInfo(
        device=device,
        device_type="cuda",
        device_name=device_name,
        cuda_available=True,
        gpu_count=gpu_count,
    )
