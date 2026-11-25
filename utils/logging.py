"""Small logging helper: console + text log + CSV metrics + (optional) TB."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

METRIC_FIELDS: List[str] = [
    "global_step",
    "epoch",
    "phase",
    "loss",
    "lr",
    "grad_norm",
    "tokens_per_sec",
    "elapsed_s",
    "peak_mem_mb",
]


class RunLogger:
    """Append-only logger scoped to one run directory."""

    def __init__(
        self,
        run_dir: str | Path,
        quiet: bool = False,
        tensorboard: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.quiet = quiet
        self._log_path = self.run_dir / "train.log"
        self._metrics_path = self.run_dir / "metrics.csv"
        self._writer = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
            except Exception as exc:  # pragma: no cover - tensorboard may be absent
                self.warning(f"tensorboard unavailable ({exc}); continuing without it")

    # ------------------------------------------------------------------ #
    def _emit(self, level: str, message: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} | {level:<5} | {message}"
        if not self.quiet:
            print(line, flush=True)
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def info(self, message: str) -> None:
        self._emit("INFO", message)

    def warning(self, message: str) -> None:
        self._emit("WARN", message)

    def error(self, message: str) -> None:
        self._emit("ERROR", message)

    # ------------------------------------------------------------------ #
    def metric(self, *, phase: str = "train", **values: Any) -> None:
        """Append one row to ``metrics.csv`` (header aware, resume safe)."""
        row: Dict[str, Any] = {field: values.get(field, None) for field in METRIC_FIELDS}
        row["phase"] = phase
        new_file = not self._metrics_path.exists() or self._metrics_path.stat().st_size == 0
        with self._metrics_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)

        if self._writer is not None:
            step = int(values.get("global_step") or 0)
            for key, value in values.items():
                if isinstance(value, (int, float)) and value is not None:
                    self._writer.add_scalar(f"{phase}/{key}", value, step)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None


class NullLogger:
    """Stand-in used by unit tests."""

    def info(self, message: str) -> None:  # noqa: D102
        pass

    def warning(self, message: str) -> None:  # noqa: D102
        pass

    def error(self, message: str) -> None:  # noqa: D102
        pass

    def metric(self, **values: Any) -> None:  # noqa: D102
        pass

    def close(self) -> None:  # noqa: D102
        pass


def format_metrics(metrics: Dict[str, Any], keys: Optional[List[str]] = None) -> str:
    keys = keys or list(metrics.keys())
    parts = []
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        else:
            parts.append(f"{key}={value}")
    return " ".join(parts)
