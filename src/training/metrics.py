"""Training metrics tracking and persistence for CycleGAN."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class EpochMetrics:
    """Aggregated CycleGAN losses and runtime stats for one epoch."""

    epoch: int
    steps: int
    loss_g_total: float
    loss_g_a: float
    loss_g_b: float
    loss_cycle_a: float
    loss_cycle_b: float
    loss_idt_a: float
    loss_idt_b: float
    loss_d_a: float
    loss_d_b: float
    lr_g: float
    lr_d: float
    epoch_duration_sec: float


class TrainingMetricsTracker:
    """Records epoch-level metrics and exports JSON/CSV logs."""

    def __init__(self) -> None:
        self.history: list[EpochMetrics] = []

    def add_epoch(self, metrics: EpochMetrics) -> None:
        self.history.append(metrics)

    def to_dicts(self) -> list[dict[str, float | int]]:
        return [asdict(m) for m in self.history]

    def save(self, output_dir: Path, prefix: str = "training_metrics") -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = self.to_dicts()

        json_path = output_dir / f"{prefix}.json"
        json_tmp = output_dir / f"{prefix}.json.tmp.{os.getpid()}"
        try:
            with json_tmp.open("w", encoding="utf-8") as handle:
                json.dump(rows, handle, indent=2)
            os.replace(json_tmp, json_path)
        except Exception:
            if json_tmp.exists():
                json_tmp.unlink(missing_ok=True)
            raise

        csv_path = output_dir / f"{prefix}.csv"
        csv_tmp = output_dir / f"{prefix}.csv.tmp.{os.getpid()}"
        fieldnames = list(rows[0].keys()) if rows else list(EpochMetrics.__dataclass_fields__.keys())
        try:
            with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                if rows:
                    writer.writerows(rows)
            os.replace(csv_tmp, csv_path)
        except Exception:
            if csv_tmp.exists():
                csv_tmp.unlink(missing_ok=True)
            raise

        return json_path, csv_path
