"""Unpaired CycleGAN dataset loader for Day <-> Night wildlife images."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.utils.config import ProjectConfig
from src.utils.exceptions import DatasetValidationError


def _collect_domain_images(directory: Path, valid_extensions: set[str]) -> list[Path]:
    if not directory.is_dir():
        raise DatasetValidationError(f"Domain directory does not exist: {directory}")
    return sorted(
        item
        for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in valid_extensions
    )


def preprocess_image(
    path: Path,
    width: int,
    height: int,
    channels: int = 3,
    is_train: bool = False,
    rng: random.Random | None = None,
    horizontal_flip_prob: float = 0.5,
) -> torch.Tensor:
    """Load, apply optional training crop/flip, and normalize an image tensor to [-1, 1]."""
    with Image.open(path) as img:
        if channels == 1:
            converted = img.convert("L")
        else:
            converted = img.convert("RGB")

        cur_w, cur_h = converted.size
        if is_train and cur_w >= width and cur_h >= height and (cur_w > width or cur_h > height):
            local_rng = rng or random
            left = local_rng.randint(0, cur_w - width)
            top = local_rng.randint(0, cur_h - height)
            cropped = converted.crop((left, top, left + width, top + height))
        elif cur_w != width or cur_h != height:
            cropped = converted.resize((width, height), resample=Image.Resampling.BICUBIC)
        else:
            cropped = converted

        if is_train and horizontal_flip_prob > 0.0:
            local_rng = rng or random
            if local_rng.random() < horizontal_flip_prob:
                cropped = cropped.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        arr = np.asarray(cropped, dtype=np.float32)

    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]

    # Normalize [0, 255] -> [-1.0, 1.0]
    arr = (arr / 127.5) - 1.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())
    return tensor


class UnpairedCycleGANDataset(Dataset[dict[str, Any]]):
    """Unpaired dataset loading daytime (A) and nighttime (B) domains independently."""

    def __init__(
        self,
        day_dir: Path,
        night_dir: Path,
        image_height: int = 256,
        image_width: int = 256,
        channels: int = 3,
        valid_extensions: set[str] | None = None,
        seed: int = 42,
        random_pair: bool = True,
        is_train: bool = False,
        horizontal_flip_prob: float = 0.5,
    ) -> None:
        exts = {e.lower() for e in (valid_extensions or {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})}
        self.day_paths = _collect_domain_images(day_dir, exts)
        self.night_paths = _collect_domain_images(night_dir, exts)

        if not self.day_paths:
            raise DatasetValidationError(f"No valid images found in daytime directory: {day_dir}")
        if not self.night_paths:
            raise DatasetValidationError(f"No valid images found in nighttime directory: {night_dir}")

        self.image_height = image_height
        self.image_width = image_width
        self.channels = channels
        self.random_pair = random_pair
        self.is_train = is_train
        self.horizontal_flip_prob = horizontal_flip_prob
        self.seed = seed
        self._rng = random.Random(seed)

    def reseed(self, seed: int) -> None:
        """Reset the dataset RNG for independent DataLoader workers."""
        self._rng = random.Random(seed)

    @classmethod
    def from_config(
        cls,
        config: ProjectConfig,
        random_pair: bool = True,
        use_processed: bool = False,
        is_train: bool = False,
        horizontal_flip_prob: float = 0.5,
    ) -> UnpairedCycleGANDataset:
        """Instantiate dataset from ProjectConfig (raw or processed/cyclegan directories)."""
        paths_cfg = config.dataset["paths"]
        image_cfg = config.dataset["image"]
        loader_cfg = config.dataset.get("loader", {})

        if use_processed:
            proc_root = config.resolve_path(paths_cfg["processed"]) / "cyclegan"
            day_dir = proc_root / "day"
            night_dir = proc_root / "night"
        else:
            day_dir = config.resolve_path(paths_cfg["raw_day"])
            night_dir = config.resolve_path(paths_cfg["raw_night"])

        return cls(
            day_dir=day_dir,
            night_dir=night_dir,
            image_height=int(image_cfg["height"]),
            image_width=int(image_cfg["width"]),
            channels=int(image_cfg["channels"]),
            valid_extensions={ext.lower() for ext in image_cfg["extensions"]},
            seed=int(loader_cfg.get("seed", config.training.get("seed", 42))),
            random_pair=random_pair,
            is_train=is_train,
            horizontal_flip_prob=horizontal_flip_prob,
        )

    def __len__(self) -> int:
        return max(len(self.day_paths), len(self.night_paths))

    def __getitem__(self, index: int) -> dict[str, Any]:
        day_path = self.day_paths[index % len(self.day_paths)]
        if self.random_pair:
            night_idx = self._rng.randrange(len(self.night_paths))
        else:
            night_idx = index % len(self.night_paths)
        night_path = self.night_paths[night_idx]

        day_tensor = preprocess_image(
            day_path,
            width=self.image_width,
            height=self.image_height,
            channels=self.channels,
            is_train=self.is_train,
            rng=self._rng,
            horizontal_flip_prob=self.horizontal_flip_prob,
        )
        night_tensor = preprocess_image(
            night_path,
            width=self.image_width,
            height=self.image_height,
            channels=self.channels,
            is_train=self.is_train,
            rng=self._rng,
            horizontal_flip_prob=self.horizontal_flip_prob,
        )

        return {
            "A": day_tensor,
            "B": night_tensor,
            "A_path": str(day_path),
            "B_path": str(night_path),
        }


def _seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python, NumPy, and dataset RNG independently per DataLoader worker."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    base_seed = worker_info.seed % (2**32)
    random.seed(base_seed)
    np.random.seed(base_seed)
    dataset = worker_info.dataset
    if hasattr(dataset, "reseed"):
        dataset.reseed(worker_info.seed)


def create_cyclegan_dataloader(
    config: ProjectConfig,
    random_pair: bool = True,
    num_workers: int | None = None,
    use_processed: bool = False,
    is_train: bool = False,
    horizontal_flip_prob: float = 0.5,
) -> DataLoader[dict[str, Any]]:
    """Create a reproducible PyTorch DataLoader for unpaired CycleGAN data."""
    dataset = UnpairedCycleGANDataset.from_config(
        config,
        random_pair=random_pair,
        use_processed=use_processed,
        is_train=is_train,
        horizontal_flip_prob=horizontal_flip_prob,
    )
    loader_cfg = config.dataset["loader"]
    seed = int(loader_cfg.get("seed", config.training.get("seed", 42)))

    generator = torch.Generator()
    generator.manual_seed(seed)

    workers = int(loader_cfg.get("num_workers", 0)) if num_workers is None else num_workers

    return DataLoader(
        dataset,
        batch_size=int(config.training["batch_size"]),
        shuffle=bool(loader_cfg.get("shuffle", True)),
        num_workers=workers,
        pin_memory=bool(loader_cfg.get("pin_memory", False)) and torch.cuda.is_available(),
        drop_last=bool(loader_cfg.get("drop_last", True)),
        generator=generator,
        worker_init_fn=_seed_dataloader_worker if workers > 0 else None,
    )
