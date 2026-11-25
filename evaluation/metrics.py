"""Loss / perplexity evaluation helpers (shared by training and final eval)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from utils.env import autocast_context


def perplexity(loss: float) -> float:
    """``exp(loss)`` with a guard against overflow on diverged models."""
    if loss != loss or loss == float("inf"):  # NaN / inf
        return float("inf")
    return float(math.exp(min(float(loss), 50.0)))


@torch.no_grad()
def evaluate_loss(
    model,
    batcher,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    max_batches: Optional[int] = None,
    log=print,
) -> Dict[str, float]:
    """Token-weighted cross-entropy over ``batcher`` (never uses test data)."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    for x, y in batcher:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device, amp_dtype, use_amp):
            _, loss, _ = model(x, y)
        n_tokens = int(y.numel())
        total_loss += float(loss.detach()) * n_tokens
        total_tokens += n_tokens
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    if was_training:
        model.train()
    if total_tokens == 0:
        raise RuntimeError("empty evaluation set -- no batches were produced")

    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "ppl": perplexity(mean_loss),
        "n_tokens": float(total_tokens),
        "n_batches": float(n_batches),
    }
