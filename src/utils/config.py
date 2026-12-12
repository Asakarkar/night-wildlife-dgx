"""Centralized YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.utils.exceptions import ConfigurationError

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    """Container for all project YAML configurations."""

    project_root: Path
    config_dir: Path
    dataset: dict[str, Any]
    model: dict[str, Any]
    training: dict[str, Any]

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        """Resolve a path relative to project_root unless already absolute."""
        candidate = Path(relative_or_absolute)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()


def load_yaml(file_path: Path) -> dict[str, Any]:
    """Load and parse a YAML file into a dictionary."""
    if not file_path.exists():
        raise ConfigurationError(f"Configuration file not found: {file_path}")
    if not file_path.is_file():
        raise ConfigurationError(f"Configuration path is not a file: {file_path}")

    try:
        with file_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse YAML file {file_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigurationError(f"Failed to read configuration file {file_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Configuration file {file_path} must contain a YAML mapping at the top level."
        )
    return data


def _require_keys(mapping: dict[str, Any], keys: list[str], context: str) -> None:
    """Ensure all required keys exist in a configuration mapping."""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigurationError(f"Missing required keys in {context}: {', '.join(missing)}")


def _validate_dataset_config(dataset: dict[str, Any]) -> None:
    _require_keys(dataset, ["paths", "image", "loader", "validation"], "dataset.yaml")
    _require_keys(
        dataset["paths"],
        ["raw_day", "raw_night", "processed", "synthetic", "combined"],
        "dataset.yaml:paths",
    )
    _require_keys(dataset["image"], ["height", "width", "channels", "extensions"], "dataset.yaml:image")

    if dataset["image"]["height"] <= 0 or dataset["image"]["width"] <= 0:
        raise ConfigurationError("dataset.yaml: image height and width must be positive integers.")
    if dataset["image"]["channels"] <= 0:
        raise ConfigurationError("dataset.yaml: image channels must be a positive integer.")


def _validate_model_config(model: dict[str, Any]) -> None:
    _require_keys(model, ["architecture", "generator", "discriminator", "init"], "model.yaml")
    if model["architecture"] != "cyclegan":
        raise ConfigurationError(
            f"Unsupported architecture '{model['architecture']}' in model.yaml. "
            "Only 'cyclegan' is permitted."
        )


def _validate_training_config(training: dict[str, Any]) -> None:
    _require_keys(
        training,
        ["device", "batch_size", "epochs", "optimizer", "loss_weights", "checkpoints", "logging"],
        "training.yaml",
    )
    if training["batch_size"] <= 0:
        raise ConfigurationError("training.yaml: batch_size must be a positive integer.")
    if training["epochs"].get("total", 0) <= 0:
        raise ConfigurationError("training.yaml: epochs.total must be a positive integer.")
    if training["optimizer"].get("lr", 0) <= 0:
        raise ConfigurationError("training.yaml: optimizer.lr must be positive.")


def load_config(
    config_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> ProjectConfig:
    """Load dataset, model, and training YAML configs from config_dir."""
    resolved_root = Path(project_root).resolve() if project_root else DEFAULT_PROJECT_ROOT
    resolved_config_dir = (
        Path(config_dir).resolve() if config_dir else (resolved_root / "configs").resolve()
    )

    if not resolved_config_dir.is_dir():
        raise ConfigurationError(f"Configuration directory not found: {resolved_config_dir}")

    dataset_cfg = load_yaml(resolved_config_dir / "dataset.yaml")
    model_cfg = load_yaml(resolved_config_dir / "model.yaml")
    training_cfg = load_yaml(resolved_config_dir / "training.yaml")

    _validate_dataset_config(dataset_cfg)
    _validate_model_config(model_cfg)
    _validate_training_config(training_cfg)

    return ProjectConfig(
        project_root=resolved_root,
        config_dir=resolved_config_dir,
        dataset=dataset_cfg,
        model=model_cfg,
        training=training_cfg,
    )
