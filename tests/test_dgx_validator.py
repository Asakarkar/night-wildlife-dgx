"""Tests for DGX / CUDA environment, transfer, and configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.training.dgx_validator import (
    inspect_environment,
    validate_cuda_execution,
    validate_project_transfer,
    validate_training_config,
)
from src.utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_environment_and_config_validation_cpu_safe() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    env = inspect_environment(PROJECT_ROOT)
    assert "pytorch_version" in env
    assert env["cpu_count"] >= 1

    cfg_val = validate_training_config(cfg)
    assert cfg_val["all_passed"] is True

    transfer = validate_project_transfer(cfg)
    assert transfer["dependencies_ok"] is True
    assert transfer["configs_present"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (e.g. NVIDIA DGX B200)")
def test_cuda_execution_and_gradients_gpu_only() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    gpu_val = validate_cuda_execution(cfg)
    assert gpu_val["executed"] is True
    assert gpu_val["all_passed"] is True
