"""Standard CycleGAN training engine with monitoring, checkpoints, and sample saving."""

from __future__ import annotations

import itertools
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.models.cyclegan import CycleGAN
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import GANLoss, ImagePool
from src.training.metrics import EpochMetrics, TrainingMetricsTracker
from src.utils.config import ProjectConfig
from src.utils.device import DeviceInfo, detect_device
from src.utils.exceptions import ConfigurationError


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_requires_grad(nets: list[nn.Module], requires_grad: bool) -> None:
    """Enable or disable gradient computation for a list of modules."""
    for net in nets:
        for param in net.parameters():
            param.requires_grad = requires_grad


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a (C, H, W) tensor in [-1, 1] to a PIL RGB image."""
    img = tensor.detach().cpu().float().clamp(-1.0, 1.0)
    img = ((img + 1.0) * 0.5 * 255.0).round().to(torch.uint8)
    arr = img.permute(1, 2, 0).numpy()
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return Image.fromarray(arr, mode="RGB")


def save_sample_translations(
    model: CycleGAN,
    real_day: torch.Tensor,
    real_night: torch.Tensor,
    output_path: Path,
) -> Path:
    """Save a visual comparison grid: real_day | fake_night | rec_day | real_night | fake_day | rec_night."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model(real_day[:1], real_night[:1])

    panels = [
        _tensor_to_pil(real_day[0]),
        _tensor_to_pil(outputs["fake_night"][0]),
        _tensor_to_pil(outputs["rec_day"][0]),
        _tensor_to_pil(real_night[0]),
        _tensor_to_pil(outputs["fake_day"][0]),
        _tensor_to_pil(outputs["rec_night"][0]),
    ]
    w, h = panels[0].size
    canvas = Image.new("RGB", (w * len(panels), h))
    for idx, panel in enumerate(panels):
        canvas.paste(panel, (idx * w, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    if was_training:
        model.train()
    return output_path


class CycleGANTrainer:
    """Trainer implementing the standard CycleGAN optimization loop."""

    def __init__(
        self,
        config: ProjectConfig,
        model: CycleGAN | None = None,
        logger: logging.Logger | None = None,
        checkpoint_dir: Path | None = None,
        outputs_dir: Path | None = None,
        experiments_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("night_wildlife_gan")

        train_cfg = config.training
        seed = int(train_cfg.get("seed", 42))
        set_seed(seed)

        device_cfg = train_cfg["device"]
        self.device_info: DeviceInfo = detect_device(
            preferred=device_cfg.get("preferred", "auto"),
            gpu_ids=device_cfg.get("gpu_ids", [0]),
        )
        self.device = self.device_info.device

        self.model = model if model is not None else CycleGAN.from_config(config, device=self.device)
        self.model = self.model.to(self.device)
        self.model.train()

        # Optimizers (Adam with beta1=0.5, beta2=0.999)
        opt_cfg = train_cfg["optimizer"]
        lr = float(opt_cfg["lr"])
        beta1 = float(opt_cfg.get("beta1", 0.5))
        beta2 = float(opt_cfg.get("beta2", 0.999))

        self.optimizer_g = Adam(
            itertools.chain(self.model.G.parameters(), self.model.F.parameters()),
            lr=lr,
            betas=(beta1, beta2),
        )
        self.optimizer_d = Adam(
            itertools.chain(self.model.D_A.parameters(), self.model.D_B.parameters()),
            lr=lr,
            betas=(beta1, beta2),
        )

        # Linear LR decay scheduler
        epochs_cfg = train_cfg["epochs"]
        self.total_epochs = int(epochs_cfg["total"])
        self.decay_start = int(epochs_cfg.get("decay_start", self.total_epochs // 2))

        def _lr_lambda(epoch_idx: int) -> float:
            decay_span = max(1, self.total_epochs - self.decay_start + 1)
            return max(0.0, 1.0 - max(0, epoch_idx - self.decay_start + 1) / float(decay_span))

        self.scheduler_g = LambdaLR(self.optimizer_g, lr_lambda=_lr_lambda)
        self.scheduler_d = LambdaLR(self.optimizer_d, lr_lambda=_lr_lambda)

        amp_cfg = train_cfg.get("amp", {})
        if bool(amp_cfg.get("enabled", False)):
            raise ConfigurationError(
                "amp.enabled=true is unsupported in CycleGANTrainer; keep amp.enabled=false for FP32 training."
            )

        # Losses & replay pools
        gan_mode = str(train_cfg.get("gan_mode", "lsgan"))
        self.criterion_gan = GANLoss(gan_mode=gan_mode).to(self.device)
        self.criterion_cycle = nn.L1Loss().to(self.device)
        self.criterion_identity = nn.L1Loss().to(self.device)

        weights = train_cfg["loss_weights"]
        self.w_gan = float(weights.get("gan", 1.0))
        self.w_cycle_a = float(weights.get("cycle_a", 10.0))
        self.w_cycle_b = float(weights.get("cycle_b", 10.0))
        self.w_identity = float(weights.get("identity", 5.0))

        pool_size = int(train_cfg.get("pool_size", 50))
        self.fake_day_pool = ImagePool(pool_size=pool_size, seed=seed)
        self.fake_night_pool = ImagePool(pool_size=pool_size, seed=seed + 1)

        ckpt_cfg = train_cfg["checkpoints"]
        log_cfg = train_cfg["logging"]
        self.checkpoint_dir = checkpoint_dir or config.resolve_path(ckpt_cfg["dir"])
        self.outputs_dir = outputs_dir or config.resolve_path(log_cfg.get("outputs_dir", "outputs"))
        self.experiments_dir = experiments_dir or config.resolve_path(
            log_cfg.get("experiments_dir", "experiments")
        )
        self.save_freq_epochs = int(ckpt_cfg.get("save_freq_epochs", 10))
        self.save_latest_freq_steps = int(ckpt_cfg.get("save_latest_freq_steps", 0))
        self.log_freq_steps = int(log_cfg.get("log_freq_steps", 50))
        self.sample_freq_epochs = int(log_cfg.get("sample_freq_epochs", 1))

        self.metrics_tracker = TrainingMetricsTracker()
        self.start_epoch = 1
        self.global_step = 0

    def train_step(self, real_day: torch.Tensor, real_night: torch.Tensor) -> dict[str, float]:
        """Execute one CycleGAN optimization step for G/F and D_A/D_B."""
        real_day = real_day.to(self.device)
        real_night = real_night.to(self.device)

        # 1. Forward pass through G and F
        outputs = self.model(real_day, real_night)
        fake_night = outputs["fake_night"]
        rec_day = outputs["rec_day"]
        fake_day = outputs["fake_day"]
        rec_night = outputs["rec_night"]

        # 2. Update Generators G and F (freeze D_A and D_B)
        set_requires_grad([self.model.D_A, self.model.D_B], False)
        self.optimizer_g.zero_grad()

        # Identity losses: G(real_night) ~ real_night, F(real_day) ~ real_day
        if self.w_identity > 0.0:
            idt_night = self.model.translate_day_to_night(real_night)
            idt_day = self.model.translate_night_to_day(real_day)
            loss_idt_a = self.criterion_identity(idt_night, real_night) * self.w_identity
            loss_idt_b = self.criterion_identity(idt_day, real_day) * self.w_identity
        else:
            loss_idt_a = torch.tensor(0.0, device=self.device)
            loss_idt_b = torch.tensor(0.0, device=self.device)

        # Adversarial losses
        loss_g_a = self.criterion_gan(self.model.discriminate_night(fake_night), True) * self.w_gan
        loss_g_b = self.criterion_gan(self.model.discriminate_day(fake_day), True) * self.w_gan

        # Cycle consistency losses
        loss_cycle_a = self.criterion_cycle(rec_day, real_day) * self.w_cycle_a
        loss_cycle_b = self.criterion_cycle(rec_night, real_night) * self.w_cycle_b

        loss_g_total = loss_g_a + loss_g_b + loss_cycle_a + loss_cycle_b + loss_idt_a + loss_idt_b
        if not torch.isfinite(loss_g_total):
            raise RuntimeError(f"Non-finite generator loss encountered: {loss_g_total.item()}")

        loss_g_total.backward()
        self.optimizer_g.step()

        # 3. Update Discriminators D_A (day) and D_B (night)
        set_requires_grad([self.model.D_A, self.model.D_B], True)
        self.optimizer_d.zero_grad()

        fake_day_pooled = self.fake_day_pool.query(fake_day.detach())
        loss_d_a_real = self.criterion_gan(self.model.discriminate_day(real_day), True)
        loss_d_a_fake = self.criterion_gan(self.model.discriminate_day(fake_day_pooled), False)
        loss_d_a = 0.5 * (loss_d_a_real + loss_d_a_fake)

        fake_night_pooled = self.fake_night_pool.query(fake_night.detach())
        loss_d_b_real = self.criterion_gan(self.model.discriminate_night(real_night), True)
        loss_d_b_fake = self.criterion_gan(self.model.discriminate_night(fake_night_pooled), False)
        loss_d_b = 0.5 * (loss_d_b_real + loss_d_b_fake)

        if not (torch.isfinite(loss_d_a) and torch.isfinite(loss_d_b)):
            raise RuntimeError(
                f"Non-finite discriminator loss encountered: D_A={loss_d_a.item()}, D_B={loss_d_b.item()}"
            )

        loss_d_a.backward()
        loss_d_b.backward()
        self.optimizer_d.step()

        self.global_step += 1
        return {
            "loss_g_total": float(loss_g_total.item()),
            "loss_g_a": float(loss_g_a.item()),
            "loss_g_b": float(loss_g_b.item()),
            "loss_cycle_a": float(loss_cycle_a.item()),
            "loss_cycle_b": float(loss_cycle_b.item()),
            "loss_idt_a": float(loss_idt_a.item()),
            "loss_idt_b": float(loss_idt_b.item()),
            "loss_d_a": float(loss_d_a.item()),
            "loss_d_b": float(loss_d_b.item()),
        }

    def _capture_rng_state(self) -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state().cpu(),
            "torch_cuda": (
                [s.cpu() for s in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else None
            ),
        }

    def _restore_rng_state(self, rng_state: dict[str, Any]) -> None:
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(torch.as_tensor(rng_state["torch"], dtype=torch.uint8).cpu())
        if (
            rng_state.get("torch_cuda") is not None
            and torch.cuda.is_available()
        ):
            cuda_states = [
                torch.as_tensor(s, dtype=torch.uint8).cpu()
                for s in rng_state["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)

    def _capture_image_pools(self) -> dict[str, Any]:
        return {
            "fake_day_pool": {
                "images": [img.detach().cpu() for img in self.fake_day_pool.images],
                "rng_state": self.fake_day_pool._rng.getstate(),
            },
            "fake_night_pool": {
                "images": [img.detach().cpu() for img in self.fake_night_pool.images],
                "rng_state": self.fake_night_pool._rng.getstate(),
            },
        }

    def _restore_image_pools(self, image_pools: dict[str, Any]) -> None:
        if "fake_day_pool" in image_pools:
            day_state = image_pools["fake_day_pool"]
            self.fake_day_pool.images = [
                img.to(self.device) for img in day_state.get("images", [])
            ]
            if "rng_state" in day_state:
                self.fake_day_pool._rng.setstate(day_state["rng_state"])
        if "fake_night_pool" in image_pools:
            night_state = image_pools["fake_night_pool"]
            self.fake_night_pool.images = [
                img.to(self.device) for img in night_state.get("images", [])
            ]
            if "rng_state" in night_state:
                self.fake_night_pool._rng.setstate(night_state["rng_state"])

    def _save_checkpoint_state(self, path: Path, epoch: int) -> Path:
        return save_checkpoint(
            path,
            self.model,
            self.optimizer_g,
            self.optimizer_d,
            self.scheduler_g,
            self.scheduler_d,
            epoch=epoch,
            global_step=self.global_step,
            metrics_history=self.metrics_tracker.to_dicts(),
            rng_state=self._capture_rng_state(),
            image_pools=self._capture_image_pools(),
        )

    def resume_from_checkpoint(self, checkpoint_path: Path) -> int:
        """Restore training state from checkpoint and return next epoch index."""
        payload = load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            scheduler_g=self.scheduler_g,
            scheduler_d=self.scheduler_d,
            map_location=self.device,
        )
        self.global_step = int(payload.get("global_step", 0))
        self.start_epoch = int(payload.get("epoch", 0)) + 1
        self.metrics_tracker.history.clear()
        for m_dict in payload.get("metrics_history", []):
            self.metrics_tracker.add_epoch(EpochMetrics(**m_dict))
        if "rng_state" in payload:
            self._restore_rng_state(payload["rng_state"])
        if "image_pools" in payload:
            self._restore_image_pools(payload["image_pools"])
        return self.start_epoch

    def fit(
        self,
        dataloader: DataLoader[dict[str, Any]],
        num_epochs: int | None = None,
        max_batches_per_epoch: int | None = None,
        resume_path: Path | None = None,
        save_checkpoints: bool = True,
        save_samples: bool = True,
        eval_sample: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Run CycleGAN training for num_epochs or through config total_epochs."""
        if resume_path is not None:
            self.resume_from_checkpoint(resume_path)

        if num_epochs is not None:
            if num_epochs <= 0:
                raise ConfigurationError(f"num_epochs must be positive, got {num_epochs}.")
            end_epoch = self.start_epoch + num_epochs - 1
        else:
            end_epoch = self.total_epochs

        if self.start_epoch > end_epoch:
            raise ConfigurationError(
                f"Cannot start training at epoch {self.start_epoch}: "
                f"target final epoch is {end_epoch}."
            )

        saved_checkpoints: list[Path] = []
        saved_samples: list[Path] = []
        fixed_sample_batch: dict[str, Any] | None = eval_sample
        metrics_json: Path | None = None
        metrics_csv: Path | None = None
        total_batches = len(dataloader) if hasattr(dataloader, "__len__") else None

        for epoch in range(self.start_epoch, end_epoch + 1):
            t0 = time.perf_counter()
            sums: dict[str, float] = {}
            steps = 0

            for batch_idx, batch in enumerate(dataloader):
                if max_batches_per_epoch is not None and batch_idx >= max_batches_per_epoch:
                    break
                if fixed_sample_batch is None:
                    fixed_sample_batch = {
                        "A": batch["A"][:1].detach().clone(),
                        "B": batch["B"][:1].detach().clone(),
                    }
                step_losses = self.train_step(batch["A"], batch["B"])
                for k, v in step_losses.items():
                    sums[k] = sums.get(k, 0.0) + v
                steps += 1

                if self.log_freq_steps > 0 and (steps % self.log_freq_steps == 0):
                    batch_label = f"{steps}/{total_batches}" if total_batches is not None else str(steps)
                    self.logger.info(
                        "Epoch %d/%d | step %s (global=%d) | G=%.4f | D_A=%.4f | D_B=%.4f | cyc=%.4f",
                        epoch,
                        end_epoch,
                        batch_label,
                        self.global_step,
                        step_losses["loss_g_total"],
                        step_losses["loss_d_a"],
                        step_losses["loss_d_b"],
                        step_losses["loss_cycle_a"] + step_losses["loss_cycle_b"],
                    )

                if (
                    save_checkpoints
                    and self.save_latest_freq_steps > 0
                    and (self.global_step % self.save_latest_freq_steps == 0)
                ):
                    latest_path = self.checkpoint_dir / "cyclegan_latest.pth"
                    self._save_checkpoint_state(latest_path, epoch=epoch - 1)

            if steps == 0:
                raise RuntimeError("Dataloader yielded 0 batches during training epoch.")

            self.scheduler_g.step()
            self.scheduler_d.step()
            duration = time.perf_counter() - t0

            epoch_metrics = EpochMetrics(
                epoch=epoch,
                steps=steps,
                loss_g_total=round(sums["loss_g_total"] / steps, 6),
                loss_g_a=round(sums["loss_g_a"] / steps, 6),
                loss_g_b=round(sums["loss_g_b"] / steps, 6),
                loss_cycle_a=round(sums["loss_cycle_a"] / steps, 6),
                loss_cycle_b=round(sums["loss_cycle_b"] / steps, 6),
                loss_idt_a=round(sums["loss_idt_a"] / steps, 6),
                loss_idt_b=round(sums["loss_idt_b"] / steps, 6),
                loss_d_a=round(sums["loss_d_a"] / steps, 6),
                loss_d_b=round(sums["loss_d_b"] / steps, 6),
                lr_g=float(self.optimizer_g.param_groups[0]["lr"]),
                lr_d=float(self.optimizer_d.param_groups[0]["lr"]),
                epoch_duration_sec=round(duration, 3),
            )
            self.metrics_tracker.add_epoch(epoch_metrics)
            metrics_json, metrics_csv = self.metrics_tracker.save(self.experiments_dir)

            self.logger.info(
                "Epoch %d/%d | steps=%d | G=%.4f | D_A=%.4f | D_B=%.4f | cyc=%.4f | lr=%.6f | %.2fs",
                epoch,
                end_epoch,
                steps,
                epoch_metrics.loss_g_total,
                epoch_metrics.loss_d_a,
                epoch_metrics.loss_d_b,
                epoch_metrics.loss_cycle_a + epoch_metrics.loss_cycle_b,
                epoch_metrics.lr_g,
                duration,
            )

            if save_samples and fixed_sample_batch is not None and (epoch % self.sample_freq_epochs == 0):
                sample_path = self.outputs_dir / "samples" / f"epoch_{epoch:04d}.png"
                save_sample_translations(
                    self.model,
                    fixed_sample_batch["A"].to(self.device),
                    fixed_sample_batch["B"].to(self.device),
                    sample_path,
                )
                saved_samples.append(sample_path)

            if save_checkpoints:
                latest_path = self.checkpoint_dir / "cyclegan_latest.pth"
                self._save_checkpoint_state(latest_path, epoch=epoch)
                if epoch % self.save_freq_epochs == 0 or epoch == end_epoch:
                    ckpt_path = self.checkpoint_dir / f"cyclegan_epoch_{epoch:04d}.pth"
                    self._save_checkpoint_state(ckpt_path, epoch=epoch)
                    saved_checkpoints.append(ckpt_path)

        return {
            "device": str(self.device),
            "device_name": self.device_info.device_name,
            "epochs_completed": end_epoch - self.start_epoch + 1,
            "global_step": self.global_step,
            "saved_checkpoints": [str(p) for p in saved_checkpoints],
            "saved_samples": [str(p) for p in saved_samples],
            "metrics_json": str(metrics_json) if metrics_json else "",
            "metrics_csv": str(metrics_csv) if metrics_csv else "",
            "last_epoch_metrics": self.metrics_tracker.to_dicts()[-1],
        }
