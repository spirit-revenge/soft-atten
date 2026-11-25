"""Training-stability summaries derived from the per-step ``metrics.csv`` log.

The spec asks for gradient norms, NaN/Inf occurrences, *loss fluctuations* and
convergence steps.  Per-step values are logged during training; this module
turns them into the scalar summary that ends up in ``results.json`` /
``runs.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def stability_summary(
    metrics_csv: str | Path,
    tail: Optional[int] = None,
) -> Dict[str, Any]:
    """Loss-fluctuation and gradient-norm statistics of one run.

    ``tail`` restricts the analysis to the last N logged train points (useful
    when a run is resumed and early confusion in the loss curve is irrelevant).
    """
    path = Path(metrics_csv)
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path)
    except Exception:  # a partially written CSV must never break evaluation
        return {}
    if frame.empty or "phase" not in frame.columns or "loss" not in frame.columns:
        return {}

    train = frame[frame["phase"] == "train"].dropna(subset=["loss"])
    if train.empty:
        return {}

    losses = train["loss"].astype(float).to_numpy()
    if tail is not None and tail > 0:
        losses = losses[-tail:]
    if losses.size == 0:
        return {}

    summary: Dict[str, Any] = {
        "n_train_logs": int(losses.size),
        "train_loss_mean": float(losses.mean()),
        "train_loss_std": float(losses.std(ddof=1)) if losses.size > 1 else 0.0,
        "train_loss_max_jump": (
            float(np.abs(np.diff(losses)).max()) if losses.size > 1 else 0.0
        ),
    }
    if summary["train_loss_mean"]:
        summary["train_loss_cv"] = summary["train_loss_std"] / abs(summary["train_loss_mean"])

    grad = train["grad_norm"].dropna().astype(float).to_numpy() if "grad_norm" in train else np.array([])
    if grad.size:
        summary.update(
            {
                "grad_norm_mean": float(grad.mean()),
                "grad_norm_std": float(grad.std(ddof=1)) if grad.size > 1 else 0.0,
                "grad_norm_max": float(grad.max()),
                "grad_norm_p95": float(np.percentile(grad, 95)),
            }
        )
    return summary
