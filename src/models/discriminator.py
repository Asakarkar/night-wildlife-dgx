"""Standard PatchGAN discriminator for CycleGAN."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.networks import NormLayerFactory, get_norm_layer, uses_bias
from src.utils.exceptions import ConfigurationError


class NLayerDiscriminator(nn.Module):
    """Standard 70x70 PatchGAN discriminator (when n_layers=3)."""

    def __init__(
        self,
        input_nc: int = 3,
        ndf: int = 64,
        n_layers: int = 3,
        norm_layer: NormLayerFactory | str = "instance",
    ) -> None:
        super().__init__()
        if input_nc <= 0:
            raise ConfigurationError("input_nc must be a positive integer.")
        if ndf <= 0:
            raise ConfigurationError("ndf must be a positive integer.")
        if n_layers < 1:
            raise ConfigurationError("n_layers must be at least 1.")

        resolved_norm = get_norm_layer(norm_layer) if isinstance(norm_layer, str) else norm_layer
        bias = uses_bias(resolved_norm)

        kw = 4
        padw = 1

        # First layer: no normalization
        sequence: list[nn.Module] = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence.extend(
                [
                    nn.Conv2d(
                        ndf * nf_mult_prev,
                        ndf * nf_mult,
                        kernel_size=kw,
                        stride=2,
                        padding=padw,
                        bias=bias,
                    ),
                    resolved_norm(ndf * nf_mult),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence.extend(
            [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=kw,
                    stride=1,
                    padding=padw,
                    bias=bias,
                ),
                resolved_norm(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        )

        # Final patch-level real/fake prediction map
        sequence.append(nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw))

        self.model = nn.Sequential(*sequence)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
