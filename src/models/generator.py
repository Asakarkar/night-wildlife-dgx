"""Standard ResNet-based CycleGAN generator."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.networks import NormLayerFactory, get_norm_layer, uses_bias
from src.utils.exceptions import ConfigurationError


def _get_padding_layer(padding_type: str, pad: int) -> tuple[nn.Module | None, int]:
    """Return a spatial padding module (or conv padding integer for zero padding)."""
    normalized = padding_type.strip().lower()
    if normalized == "reflect":
        return nn.ReflectionPad2d(pad), 0
    if normalized == "replicate":
        return nn.ReplicationPad2d(pad), 0
    if normalized == "zero":
        return None, pad
    raise ConfigurationError(
        f"Unsupported padding_type '{padding_type}'. Expected 'reflect', 'replicate', or 'zero'."
    )


class ResnetBlock(nn.Module):
    """Standard residual block with two 3x3 convolutions and skip connection."""

    def __init__(
        self,
        dim: int,
        padding_type: str,
        norm_layer: NormLayerFactory,
        use_dropout: bool,
        use_bias: bool,
    ) -> None:
        super().__init__()
        self.conv_block = self._build_conv_block(
            dim=dim,
            padding_type=padding_type,
            norm_layer=norm_layer,
            use_dropout=use_dropout,
            use_bias=use_bias,
        )

    @staticmethod
    def _build_conv_block(
        dim: int,
        padding_type: str,
        norm_layer: NormLayerFactory,
        use_dropout: bool,
        use_bias: bool,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []

        pad_layer, conv_pad = _get_padding_layer(padding_type, 1)
        if pad_layer is not None:
            layers.append(pad_layer)
        layers.extend(
            [
                nn.Conv2d(dim, dim, kernel_size=3, padding=conv_pad, bias=use_bias),
                norm_layer(dim),
                nn.ReLU(inplace=True),
            ]
        )

        if use_dropout:
            layers.append(nn.Dropout(0.5))

        pad_layer, conv_pad = _get_padding_layer(padding_type, 1)
        if pad_layer is not None:
            layers.append(pad_layer)
        layers.extend(
            [
                nn.Conv2d(dim, dim, kernel_size=3, padding=conv_pad, bias=use_bias),
                norm_layer(dim),
            ]
        )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class ResnetGenerator(nn.Module):
    """Standard CycleGAN ResNet generator with downsampling, ResNet blocks, and upsampling."""

    def __init__(
        self,
        input_nc: int = 3,
        output_nc: int = 3,
        ngf: int = 64,
        norm_layer: NormLayerFactory | str = "instance",
        use_dropout: bool = False,
        n_blocks: int = 9,
        padding_type: str = "reflect",
    ) -> None:
        super().__init__()
        if input_nc <= 0 or output_nc <= 0:
            raise ConfigurationError("input_nc and output_nc must be positive integers.")
        if ngf <= 0:
            raise ConfigurationError("ngf must be a positive integer.")
        if n_blocks < 0:
            raise ConfigurationError("n_blocks must be non-negative.")

        resolved_norm = get_norm_layer(norm_layer) if isinstance(norm_layer, str) else norm_layer
        bias = uses_bias(resolved_norm)

        n_downsampling = 2
        pad_layer, conv_pad = _get_padding_layer(padding_type, 3)

        model: list[nn.Module] = []
        if pad_layer is not None:
            model.append(pad_layer)
        else:
            model.append(nn.ZeroPad2d(3))
            conv_pad = 0

        # Initial 7x7 convolution
        model.extend(
            [
                nn.Conv2d(input_nc, ngf, kernel_size=7, padding=conv_pad, bias=bias),
                resolved_norm(ngf),
                nn.ReLU(inplace=True),
            ]
        )

        # Downsampling layers
        for i in range(n_downsampling):
            mult = 2**i
            model.extend(
                [
                    nn.Conv2d(
                        ngf * mult,
                        ngf * mult * 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=bias,
                    ),
                    resolved_norm(ngf * mult * 2),
                    nn.ReLU(inplace=True),
                ]
            )

        # Residual blocks
        mult = 2**n_downsampling
        for _ in range(n_blocks):
            model.append(
                ResnetBlock(
                    dim=ngf * mult,
                    padding_type=padding_type,
                    norm_layer=resolved_norm,
                    use_dropout=use_dropout,
                    use_bias=bias,
                )
            )

        # Upsampling layers
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            out_channels = int(ngf * mult / 2)
            model.extend(
                [
                    nn.ConvTranspose2d(
                        ngf * mult,
                        out_channels,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=bias,
                    ),
                    resolved_norm(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )

        # Final 7x7 convolution and Tanh
        final_pad, final_conv_pad = _get_padding_layer(padding_type, 3)
        if final_pad is not None:
            model.append(final_pad)
        else:
            model.append(nn.ZeroPad2d(3))
            final_conv_pad = 0

        model.extend(
            [
                nn.Conv2d(ngf, output_nc, kernel_size=7, padding=final_conv_pad),
                nn.Tanh(),
            ]
        )

        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
