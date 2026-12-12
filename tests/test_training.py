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


def test_resume_epoch_bounds_and_per_epoch_persistence(tmp_path: Path) -> None:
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
    train_cfg["checkpoints"]["save_freq_epochs"] = 2
    train_cfg["checkpoints"]["save_latest_freq_steps"] = 1
    train_cfg["logging"]["log_freq_steps"] = 1

    for i in range(2):
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/day/d_{i}.png", 300 + i, (72, 72))
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/night/n_{i}.png", 400 + i, (72, 72))

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=train_cfg,
    )
    loader = create_cyclegan_dataloader(cfg, use_processed=True, is_train=True, num_workers=0)

    # Train epochs 1..2
    m1 = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    t1 = CycleGANTrainer(
        cfg,
        model=m1,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )
    t1.fit(loader, num_epochs=2, max_batches_per_epoch=1)

    latest_ckpt = tmp_path / "checkpoints" / "cyclegan_latest.pth"
    epoch2_ckpt = tmp_path / "checkpoints" / "cyclegan_epoch_0002.pth"
    assert latest_ckpt.is_file()
    assert epoch2_ckpt.is_file()
    # No leftover atomic temp files
    assert not list((tmp_path / "checkpoints").glob("*.tmp.*"))
    assert (tmp_path / "experiments" / "training_metrics.json").is_file()
    assert (tmp_path / "experiments" / "training_metrics.csv").is_file()

    # Verify RNG & ImagePool states were saved
    payload = torch.load(epoch2_ckpt, map_location="cpu", weights_only=False)
    assert "rng_state" in payload
    assert "image_pools" in payload
    assert len(payload["image_pools"]["fake_day_pool"]["images"]) > 0

    # Resume with num_epochs=None: must train epochs 3..4 (not 3..6)
    m2 = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    t2 = CycleGANTrainer(
        cfg,
        model=m2,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )
    res2 = t2.fit(loader, num_epochs=None, max_batches_per_epoch=1, resume_path=epoch2_ckpt)
    assert res2["epochs_completed"] == 2
    assert res2["last_epoch_metrics"]["epoch"] == 4
    assert len(t2.metrics_tracker.history) == 4

    # Resuming from final epoch 4 with total=4 must raise ConfigurationError
    from src.utils.exceptions import ConfigurationError

    m3 = CycleGAN(input_nc=3, output_nc=3, ngf=16, n_blocks=2, ndf=16, n_layers=3)
    t3 = CycleGANTrainer(
        cfg,
        model=m3,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )
    with pytest.raises(ConfigurationError):
        t3.fit(loader, num_epochs=None, resume_path=tmp_path / "checkpoints" / "cyclegan_epoch_0004.pth")


def test_lr_schedule_200_epoch_boundaries(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    train_cfg = yaml.safe_load(yaml.safe_dump(base.training))
    train_cfg["device"]["preferred"] = "cpu"
    train_cfg["epochs"]["total"] = 200
    train_cfg["epochs"]["decay_start"] = 100
    base_lr = float(train_cfg["optimizer"]["lr"])

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=base.dataset,
        model=base.model,
        training=train_cfg,
    )
    small_model = CycleGAN(input_nc=3, output_nc=3, ngf=8, n_blocks=1, ndf=8, n_layers=2)
    trainer = CycleGANTrainer(
        cfg,
        model=small_model,
        checkpoint_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        experiments_dir=tmp_path / "experiments",
    )

    lrs: dict[int, float] = {}
    for epoch in range(1, 201):
        lrs[epoch] = trainer.optimizer_g.param_groups[0]["lr"]
        trainer.scheduler_g.step()

    # Epoch 1 and 100: constant base LR
    assert lrs[1] == pytest.approx(base_lr)
    assert lrs[100] == pytest.approx(base_lr)
    # Epoch 101: decay begins immediately
    assert lrs[101] == pytest.approx(base_lr * (100.0 / 101.0))
    # Epoch 200: final epoch still has non-zero LR
    assert lrs[200] == pytest.approx(base_lr * (1.0 / 101.0))
    assert lrs[200] > 0.0
    # After epoch 200 completes: decays to 0.0
    assert trainer.optimizer_g.param_groups[0]["lr"] == pytest.approx(0.0)


def test_amp_enabled_raises_configuration_error(tmp_path: Path) -> None:
    from src.utils.exceptions import ConfigurationError

    base = load_config(project_root=PROJECT_ROOT)
    train_cfg = yaml.safe_load(yaml.safe_dump(base.training))
    train_cfg["device"]["preferred"] = "cpu"
    train_cfg["amp"] = {"enabled": True}

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=base.dataset,
        model=base.model,
        training=train_cfg,
    )
    small_model = CycleGAN(input_nc=3, output_nc=3, ngf=8, n_blocks=1, ndf=8, n_layers=2)
    with pytest.raises(ConfigurationError):
        CycleGANTrainer(cfg, model=small_model)


def test_dataloader_worker_randomness_and_reproducibility(tmp_path: Path) -> None:
    base = load_config(project_root=PROJECT_ROOT)
    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))
    ds_cfg["image"]["height"] = 64
    ds_cfg["image"]["width"] = 64
    ds_cfg["loader"]["num_workers"] = 2
    ds_cfg["loader"]["shuffle"] = True
    ds_cfg["loader"]["drop_last"] = False

    train_cfg = yaml.safe_load(yaml.safe_dump(base.training))
    train_cfg["batch_size"] = 1

    # Use larger images (96x96) so random crop + flip produce varied tensors
    for i in range(6):
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/day/d_{i}.png", 500 + i, (96, 96))
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/night/n_{i}.png", 600 + i, (96, 96))

    cfg = ProjectConfig(
        project_root=tmp_path,
        config_dir=base.config_dir,
        dataset=ds_cfg,
        model=base.model,
        training=train_cfg,
    )

    loader1 = create_cyclegan_dataloader(cfg, random_pair=True, use_processed=True, is_train=True, num_workers=2)
    batches1 = [b for b in loader1]

    loader2 = create_cyclegan_dataloader(cfg, random_pair=True, use_processed=True, is_train=True, num_workers=2)
    batches2 = [b for b in loader2]

    assert len(batches1) == 6
    # Same seed must be reproducible across runs
    for b1, b2 in zip(batches1, batches2):
        assert torch.allclose(b1["A"], b2["A"])
        assert torch.allclose(b1["B"], b2["B"])
        assert b1["B_path"] == b2["B_path"]

    # Workers must not produce identical night pairings across all batches
    assert len({b["B_path"][0] for b in batches1}) > 1


def test_cli_train_mode_uses_processed_dataset_and_resumes(tmp_path: Path) -> None:
    from main import main

    base = load_config(project_root=PROJECT_ROOT)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = yaml.safe_load(yaml.safe_dump(base.dataset))
    ds_cfg["image"]["height"] = 64
    ds_cfg["image"]["width"] = 64
    ds_cfg["loader"]["num_workers"] = 0
    ds_cfg["paths"]["processed"] = str(tmp_path / "datasets" / "processed")

    for i in range(2):
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/day/d_{i}.png", 700 + i, (72, 72))
        _make_rgb(tmp_path / f"datasets/processed/cyclegan/night/n_{i}.png", 800 + i, (72, 72))

    model_cfg = yaml.safe_load(yaml.safe_dump(base.model))
    model_cfg["generator"]["ngf"] = 8
    model_cfg["generator"]["n_blocks"] = 1
    model_cfg["discriminator"]["ndf"] = 8
    model_cfg["discriminator"]["n_layers"] = 2

    train_cfg = yaml.safe_load(yaml.safe_dump(base.training))
    train_cfg["device"]["preferred"] = "cpu"
    train_cfg["epochs"]["total"] = 2
    train_cfg["epochs"]["decay_start"] = 1
    train_cfg["checkpoints"]["dir"] = str(tmp_path / "checkpoints")
    train_cfg["checkpoints"]["save_freq_epochs"] = 1
    train_cfg["logging"]["dir"] = str(tmp_path / "logs")
    train_cfg["logging"]["outputs_dir"] = str(tmp_path / "outputs")
    train_cfg["logging"]["experiments_dir"] = str(tmp_path / "experiments")

    (cfg_dir / "dataset.yaml").write_text(yaml.safe_dump(ds_cfg), encoding="utf-8")
    (cfg_dir / "model.yaml").write_text(yaml.safe_dump(model_cfg), encoding="utf-8")
    (cfg_dir / "training.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")

    # Run 1 epoch via CLI
    rc1 = main(["--config-dir", str(cfg_dir), "--mode", "train", "--epochs", "1", "--run-name", "cli_test"])
    assert rc1 == 0
    ckpt1 = tmp_path / "checkpoints" / "cli_test" / "cyclegan_epoch_0001.pth"
    assert ckpt1.is_file()

    # Resume through epoch 2 via CLI
    rc2 = main(
        [
            "--config-dir",
            str(cfg_dir),
            "--mode",
            "train",
            "--epochs",
            "2",
            "--run-name",
            "cli_test",
            "--resume",
            str(ckpt1),
        ]
    )
    assert rc2 == 0
    assert (tmp_path / "checkpoints" / "cli_test" / "cyclegan_epoch_0002.pth").is_file()
    assert (tmp_path / "outputs" / "cli_test" / "samples" / "epoch_0002.png").is_file()
