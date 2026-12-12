"""Standard CycleGAN architecture assembling G, F, D_A, and D_B."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.discriminator import NLayerDiscriminator
from src.models.generator import ResnetGenerator
from src.models.networks import init_weights
from src.utils.config import ProjectConfig
from src.utils.exceptions import ConfigurationError


class CycleGAN(nn.Module):
    """Standard CycleGAN for unpaired Day (A) <-> Night (B) image translation."""

    def __init__(
        self,
        input_nc: int = 3,
        output_nc: int = 3,
        ngf: int = 64,
        n_blocks: int = 9,
        gen_norm_layer: str = "instance",
        use_dropout: bool = False,
        padding_type: str = "reflect",
        ndf: int = 64,
        n_layers: int = 3,
        disc_norm_layer: str = "instance",
        disc_input_nc: int | None = None,
        init_type: str = "normal",
        init_gain: float = 0.02,
    ) -> None:
        super().__init__()

        d_a_nc = input_nc if disc_input_nc is None else disc_input_nc
        d_b_nc = output_nc if disc_input_nc is None else disc_input_nc

        # G: Day -> Night
        self.G = ResnetGenerator(
            input_nc=input_nc,
            output_nc=output_nc,
            ngf=ngf,
            norm_layer=gen_norm_layer,
            use_dropout=use_dropout,
            n_blocks=n_blocks,
            padding_type=padding_type,
        )

        # F: Night -> Day
        self.F = ResnetGenerator(
            input_nc=output_nc,
            output_nc=input_nc,
            ngf=ngf,
            norm_layer=gen_norm_layer,
            use_dropout=use_dropout,
            n_blocks=n_blocks,
            padding_type=padding_type,
        )

        # D_A: Real vs generated daytime
        self.D_A = NLayerDiscriminator(
            input_nc=d_a_nc,
            ndf=ndf,
            n_layers=n_layers,
            norm_layer=disc_norm_layer,
        )

        # D_B: Real vs generated nighttime
        self.D_B = NLayerDiscriminator(
            input_nc=d_b_nc,
            ndf=ndf,
            n_layers=n_layers,
            norm_layer=disc_norm_layer,
        )

        self.init_type = init_type
        self.init_gain = init_gain
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Apply standard CycleGAN weight initialization to all sub-networks."""
        init_weights(self.G, init_type=self.init_type, init_gain=self.init_gain)
        init_weights(self.F, init_type=self.init_type, init_gain=self.init_gain)
        init_weights(self.D_A, init_type=self.init_type, init_gain=self.init_gain)
        init_weights(self.D_B, init_type=self.init_type, init_gain=self.init_gain)

    @classmethod
    def from_config(
        cls,
        config: ProjectConfig | dict[str, Any],
        device: torch.device | str | None = None,
    ) -> CycleGAN:
        """Instantiate CycleGAN from a ProjectConfig or model.yaml dictionary."""
        model_cfg = config.model if isinstance(config, ProjectConfig) else config

        architecture = model_cfg.get("architecture")
        if architecture != "cyclegan":
            raise ConfigurationError(
                f"Unsupported architecture '{architecture}'. Only 'cyclegan' is permitted."
            )

        gen_cfg = model_cfg["generator"]
        disc_cfg = model_cfg["discriminator"]
        init_cfg = model_cfg["init"]

        model = cls(
            input_nc=int(gen_cfg["input_nc"]),
            output_nc=int(gen_cfg["output_nc"]),
            ngf=int(gen_cfg["ngf"]),
            n_blocks=int(gen_cfg["n_blocks"]),
            gen_norm_layer=str(gen_cfg["norm_layer"]),
            use_dropout=bool(gen_cfg["use_dropout"]),
            padding_type=str(gen_cfg["padding_type"]),
            ndf=int(disc_cfg["ndf"]),
            n_layers=int(disc_cfg["n_layers"]),
            disc_norm_layer=str(disc_cfg["norm_layer"]),
            init_type=str(init_cfg["type"]),
            init_gain=float(init_cfg["gain"]),
        )
        if device is not None:
            model = model.to(device)
        return model

    def translate_day_to_night(self, real_day: torch.Tensor) -> torch.Tensor:
        """Forward translation G: Day -> Night."""
        return self.G(real_day)

    def translate_night_to_day(self, real_night: torch.Tensor) -> torch.Tensor:
        """Forward translation F: Night -> Day."""
        return self.F(real_night)

    def reconstruct_day(self, real_day: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cycle reconstruction A -> B -> A: returns (fake_night, rec_day)."""
        fake_night = self.G(real_day)
        rec_day = self.F(fake_night)
        return fake_night, rec_day

    def reconstruct_night(self, real_night: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cycle reconstruction B -> A -> B: returns (fake_day, rec_night)."""
        fake_day = self.F(real_night)
        rec_night = self.G(fake_day)
        return fake_day, rec_night

    def discriminate_day(self, img: torch.Tensor) -> torch.Tensor:
        """Run PatchGAN discriminator D_A on real or generated daytime images."""
        return self.D_A(img)

    def discriminate_night(self, img: torch.Tensor) -> torch.Tensor:
        """Run PatchGAN discriminator D_B on real or generated nighttime images."""
        return self.D_B(img)

    def forward(
        self,
        real_day: torch.Tensor,
        real_night: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run both forward translations and cycle reconstructions."""
        fake_night, rec_day = self.reconstruct_day(real_day)
        fake_day, rec_night = self.reconstruct_night(real_night)
        return {
            "fake_night": fake_night,
            "rec_day": rec_day,
            "fake_day": fake_day,
            "rec_night": rec_night,
        }

    def parameter_summary(self) -> dict[str, int]:
        """Return parameter counts for each sub-network and the full model."""
        counts = {
            "G": sum(p.numel() for p in self.G.parameters()),
            "F": sum(p.numel() for p in self.F.parameters()),
            "D_A": sum(p.numel() for p in self.D_A.parameters()),
            "D_B": sum(p.numel() for p in self.D_B.parameters()),
        }
        counts["total"] = sum(counts.values())
        return counts
