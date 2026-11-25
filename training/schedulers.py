"""Learning-rate schedules (warmup + cosine / linear / constant)."""

from __future__ import annotations

import math
import torch


def lr_lambda(
    step: int,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
) -> float:
    """Multiplier in ``[min_lr_ratio, 1]`` for a given step (0-indexed)."""
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(int(warmup_steps), 0)
    min_lr_ratio = float(min_lr_ratio)

    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)

    if schedule == "cosine":
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "linear":
        coeff = 1.0 - progress
    elif schedule in ("constant", "none"):
        coeff = 1.0
    else:
        raise ValueError(f"unknown lr schedule: {schedule!r}")
    return min_lr_ratio + (1.0 - min_lr_ratio) * coeff


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_lambda(step, total_steps, warmup_steps, min_lr_ratio, schedule),
    )


def build_optimizer(
    model: torch.nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    betas=(0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    """AdamW with no weight decay on biases / LayerNorm / 1-D parameters.

    Matching GPT-2/nanoGPT practice: every parameter that takes part in a
    matmul or embedding gets decay, everything else does not.  Gate and
    temperature parameters are 1-D or 2-D matrix-shaped tensors; gates get
    decay (consistent across all mechanisms that have them).
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 2-D / N-D tensors (matmuls, embeddings, gate matrices) get decay;
        # 1-D tensors (biases, LayerNorm scales, temperatures) do not.
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas), eps=eps)


def param_groups_summary(optimizer: torch.optim.Optimizer) -> dict:
    return {
        "n_groups": len(optimizer.param_groups),
        "n_params": sum(len(g["params"]) for g in optimizer.param_groups),
        "weight_decays": [g.get("weight_decay") for g in optimizer.param_groups],
    }
