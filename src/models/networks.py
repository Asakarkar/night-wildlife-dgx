"""Shared normalization and weight initialization utilities for CycleGAN."""

from __future__ import annotations

import functools
from typing import Callable

import torch.nn as nn

from src.utils.exceptions import ConfigurationError

NormLayerFactory = Callable[[int], nn.Module]


def get_norm_layer(norm_type: str = "instance") -> NormLayerFactory:
    """Return a normalization layer factory for CycleGAN networks."""
    normalized = norm_type.strip().lower()
    if normalized == "batch":
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    if normalized == "instance":
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    if normalized == "none":
        return lambda _num_features: nn.Identity()
    raise ConfigurationError(
        f"Unsupported norm_layer '{norm_type}'. Expected 'instance', 'batch', or 'none'."
    )


def uses_bias(norm_layer: NormLayerFactory) -> bool:
    """Return whether convolutions preceding norm_layer should include a bias term."""
    if isinstance(norm_layer, functools.partial):
        return norm_layer.func == nn.InstanceNorm2d
    return norm_layer == nn.InstanceNorm2d


def init_weights(
    net: nn.Module,
    init_type: str = "normal",
    init_gain: float = 0.02,
) -> None:
    """Initialize network weights following standard CycleGAN conventions."""
    normalized = init_type.strip().lower()
    if normalized not in {"normal", "xavier", "kaiming", "orthogonal"}:
        raise ConfigurationError(
            f"Unsupported initialization type '{init_type}'. "
            "Expected 'normal', 'xavier', 'kaiming', or 'orthogonal'."
        )

    def _init_fn(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            if normalized == "normal":
                nn.init.normal_(module.weight.data, 0.0, init_gain)
            elif normalized == "xavier":
                nn.init.xavier_normal_(module.weight.data, gain=init_gain)
            elif normalized == "kaiming":
                nn.init.kaiming_normal_(module.weight.data, a=0, mode="fan_in")
            elif normalized == "orthogonal":
                nn.init.orthogonal_(module.weight.data, gain=init_gain)

            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0.0)
        elif isinstance(module, nn.BatchNorm2d):
            if module.weight is not None:
                nn.init.normal_(module.weight.data, 1.0, init_gain)
            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0.0)

    net.apply(_init_fn)
