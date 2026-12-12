"""Unit and integration tests for Milestone 16: CycleGAN training and smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.data import create_cyclegan_dataloader
from src.models import CycleGAN
from src.training import CycleGANTrainer, GANLoss, ImagePool, load_checkpoint
from src.utils.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_rgb(path: Path, seed: int, size: tuple[int, int] = (286, 286)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_gan_loss_and_image_pool() -> None:
    loss_fn = GANLoss(gan_mode="lsgan")
    pred_real = torch.ones(2, 1, 8, 8)
    pred_fake = torch.zeros(2, 1, 8, 8)

    assert torch.isclose(loss_fn(pred_real, True), torch.tensor(0.0))
    assert torch.isclose(loss_fn(pred_fake, True), torch.tensor(1.0))
    assert torch.isclose(loss_fn(pred_fake, False), torch.tensor(0.0))

    pool = ImagePool(pool_size=2, seed=42)
    b1 = torch.randn(2, 3, 16, 16)
    out1 = pool.query(b1)
    assert out1.shape == b1.shape
    out2 = pool.query(torch.randn(2, 3, 16, 16))
    assert out2.shape == b1.shape


def test_trainer_step_gradients_updates_and_checkpoint_resume(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))
    ds_cfg["image"]["height"] = 64
    ds_cfg["image"]["width"] = 64
    ds_cfg["loader"]["num_workers"] = 0

    train_cfg = yaml.safe_load(yaml.safe_dump(base.training))
    train_cfg["device"]["preferred"] = "cpu"
    train_cfg["batch_size"] = 1
    train_cfg["epochs"]["total"] = 4
    train_cfg["epochs"]["decay_start"] = 2

    for i in range(2):
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/day/d_{i}.png", 100 + i, (72, 72))
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/night/n_{i}.png", 200 + i, (72, 72))

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=train_cfg,
    )

    small_model = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    trainer = CycleGANTrainer(
        cfg,
        model=small_model,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )

    # Snapshot initial weights from all 4 networks to verify optimizer updates
    g_before = next(trainer.model.G.parameters()).detach().clone()
    f_before = next(trainer.model.F.parameters()).detach().clone()
    da_before = next(trainer.model.D_A.parameters()).detach().clone()
    db_before = next(trainer.model.D_B.parameters()).detach().clone()

    loader = create_cyclegan_dataloader(cfg, use_processed=True, is_train=True, num_workers=0)
    res1 = trainer.fit(loader, num_epochs=1, max_batches_per_epoch=2)

    assert res1["epochs_completed"] == 1
    assert res1["global_step"] == 2
    assert len(res1["saved_checkpoints"]) == 1
    assert len(res1["saved_samples"]) == 1
    assert Path(res1["saved_checkpoints"][0]).is_file()
    assert Path(res1["saved_samples"][0]).is_file()
    assert Path(res1["metrics_json"]).is_file()
    assert Path(res1["metrics_csv"]).is_file()

    # All 4 networks must have updated weights
    assert not torch.allclose(g_before, next(trainer.model.G.parameters()))
    assert not torch.allclose(f_before, next(trainer.model.F.parameters()))
    assert not torch.allclose(da_before, next(trainer.model.D_A.parameters()))
    assert not torch.allclose(db_before, next(trainer.model.D_B.parameters()))

    # Resume into a fresh trainer instance
    resumed_model = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    trainer2 = CycleGANTrainer(
        cfg,
        model=resumed_model,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )
    ckpt_path = Path(res1["saved_checkpoints"][0])
    res2 = trainer2.fit(loader, num_epochs=1, max_batches_per_epoch=2, resume_path=ckpt_path)
    assert trainer2.start_epoch == 2
    assert res2["global_step"] == 4
    assert res2["last_epoch_metrics"]["epoch"] == 2
