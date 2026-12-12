"""Standard CycleGAN losses (LSGAN, cycle consistency, identity) and replay pool."""

from __future__ import annotations

import random

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Adversarial loss supporting least-squares GAN (LSGAN) and vanilla BCE."""

    def __init__(
        self,
        gan_mode: str = "lsgan",
        target_real_label: float = 1.0,
        target_fake_label: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))
        normalized = gan_mode.strip().lower()
        self.gan_mode = normalized
        if normalized == "lsgan":
            self.loss = nn.MSELoss()
        elif normalized == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported gan_mode '{gan_mode}'. Expected 'lsgan' or 'vanilla'.")

    def get_target_tensor(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target_tensor = self.real_label if target_is_real else self.fake_label
        return target_tensor.expand_as(prediction)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)


class ImagePool:
    """Replay buffer storing previously generated images for discriminator stabilization."""

    def __init__(self, pool_size: int = 50, seed: int = 42) -> None:
        self.pool_size = pool_size
        self._rng = random.Random(seed)
        self.images: list[torch.Tensor] = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        """Return a batch of images mixed with historical generated samples."""
        if self.pool_size <= 0:
            return images

        return_images: list[torch.Tensor] = []
        for image in images:
            single = torch.unsqueeze(image.data, 0)
            if len(self.images) < self.pool_size:
                self.images.append(single)
                return_images.append(single)
            else:
                if self._rng.random() > 0.5:
                    idx = self._rng.randrange(self.pool_size)
                    tmp = self.images[idx].clone()
                    self.images[idx] = single
                    return_images.append(tmp)
                else:
                    return_images.append(single)
        return torch.cat(return_images, dim=0)
