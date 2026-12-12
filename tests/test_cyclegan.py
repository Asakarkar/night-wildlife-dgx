"""Unit tests for the standard CycleGAN architecture."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.models import CycleGAN, NLayerDiscriminator, ResnetBlock, ResnetGenerator, init_weights
from src.utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("n_blocks", [6, 9])
@pytest.mark.parametrize("channels", [(3, 3), (1, 3)])
def test_generator_output_shape_and_range(
    n_blocks: int,
    channels: tuple[int, int],
) -> None:
    in_nc, out_nc = channels
    gen = ResnetGenerator(input_nc=in_nc, output_nc=out_nc, ngf=32, n_blocks=n_blocks)
    x = torch.randn(2, in_nc, 128, 128)
    y = gen(x)

    assert y.shape == (2, out_nc, 128, 128)
    assert y.min().item() >= -1.0
    assert y.max().item() <= 1.0

    res_blocks = [m for m in gen.model if isinstance(m, ResnetBlock)]
    assert len(res_blocks) == n_blocks


def test_discriminator_output_shape() -> None:
    disc = NLayerDiscriminator(input_nc=3, ndf=64, n_layers=3)
    x = torch.randn(2, 3, 256, 256)
    pred = disc(x)

    # Standard 70x70 PatchGAN (n_layers=3) produces 30x30 patch predictions on 256x256 input
    assert pred.shape == (2, 1, 30, 30)


def test_cyclegan_from_config_and_cpu_execution() -> None:
    cfg = load_config(project_root=PROJECT_ROOT)
    model = CycleGAN.from_config(cfg, device="cpu")

    summary = model.parameter_summary()
    assert summary["G"] > 0
    assert summary["F"] > 0
    assert summary["D_A"] > 0
    assert summary["D_B"] > 0
    assert summary["total"] == summary["G"] + summary["F"] + summary["D_A"] + summary["D_B"]

    real_day = torch.randn(1, 3, 256, 256, device="cpu")
    real_night = torch.randn(1, 3, 256, 256, device="cpu")

    # Forward translations
    fake_night = model.translate_day_to_night(real_day)
    fake_day = model.translate_night_to_day(real_night)
    assert fake_night.shape == real_day.shape
    assert fake_day.shape == real_night.shape

    # Discriminator predictions
    pred_day_real = model.discriminate_day(real_day)
    pred_day_fake = model.discriminate_day(fake_day)
    pred_night_real = model.discriminate_night(real_night)
    pred_night_fake = model.discriminate_night(fake_night)
    assert pred_day_real.shape == (1, 1, 30, 30)
    assert pred_day_fake.shape == (1, 1, 30, 30)
    assert pred_night_real.shape == (1, 1, 30, 30)
    assert pred_night_fake.shape == (1, 1, 30, 30)


def test_cycle_reconstruction_and_forward() -> None:
    model = CycleGAN(input_nc=3, output_nc=3, ngf=32, n_blocks=6, ndf=32, n_layers=3)
    real_day = torch.randn(2, 3, 128, 128)
    real_night = torch.randn(2, 3, 128, 128)

    fake_night, rec_day = model.reconstruct_day(real_day)
    fake_day, rec_night = model.reconstruct_night(real_night)
    assert fake_night.shape == real_day.shape
    assert rec_day.shape == real_day.shape
    assert fake_day.shape == real_night.shape
    assert rec_night.shape == real_night.shape

    outputs = model(real_day, real_night)
    assert set(outputs.keys()) == {"fake_night", "rec_day", "fake_day", "rec_night"}
    for tensor in outputs.values():
        assert tensor.shape == (2, 3, 128, 128)


@pytest.mark.parametrize("init_type", ["normal", "xavier", "kaiming", "orthogonal"])
def test_parameter_initialization(init_type: str) -> None:
    gen = ResnetGenerator(input_nc=3, output_nc=3, ngf=16, n_blocks=2)
    init_weights(gen, init_type=init_type, init_gain=0.02)

    for module in gen.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            assert torch.isfinite(module.weight).all()
            if module.bias is not None:
                assert torch.allclose(module.bias, torch.zeros_like(module.bias))


def test_gradient_propagation() -> None:
    model = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    real_day = torch.randn(1, 3, 64, 64)
    real_night = torch.randn(1, 3, 64, 64)

    # Generator & cycle reconstruction gradients (G and F)
    outputs = model(real_day, real_night)
    d_a_fake = model.discriminate_day(outputs["fake_day"])
    d_b_fake = model.discriminate_night(outputs["fake_night"])
    gen_loss = (
        outputs["rec_day"].abs().mean()
        + outputs["rec_night"].abs().mean()
        + d_a_fake.pow(2).mean()
        + d_b_fake.pow(2).mean()
    )
    gen_loss.backward()

    for name, param in model.G.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on G.{name}"
            assert torch.isfinite(param.grad).all()

    for name, param in model.F.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on F.{name}"
            assert torch.isfinite(param.grad).all()

    # Discriminator gradients (D_A and D_B)
    model.zero_grad()
    disc_loss = (
        model.discriminate_day(real_day).pow(2).mean()
        + model.discriminate_day(outputs["fake_day"].detach()).pow(2).mean()
        + model.discriminate_night(real_night).pow(2).mean()
        + model.discriminate_night(outputs["fake_night"].detach()).pow(2).mean()
    )
    disc_loss.backward()

    for name, param in model.D_A.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on D_A.{name}"
            assert torch.isfinite(param.grad).all()

    for name, param in model.D_B.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on D_B.{name}"
            assert torch.isfinite(param.grad).all()
