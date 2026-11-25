"""Attention statistics used for the analysis section.

Definitions (documented in the README as well)
----------------------------------------------
``row_mass``        sum of attention weights over the causal prefix of a query.
                    It is 1 for softmax / *normalized* sigmoid variants and
                    varies for the raw sigmoid variant -- this is exactly the
                    difference the analysis wants to expose.
``entropy``         Shannon entropy (nats) of the row-*normalized* weights
                    ``p = w / sum(w)``. For softmax/normalised variants this is
                    the ordinary attention entropy; for the unnormalised
                    sigmoid variant it is the entropy of the equivalent
                    probability distribution, which is the only meaningful
                    entropy for a non-normalised map. Masked (future) keys are
                    excluded, they have weight exactly 0.
``entropy_frac``    ``entropy / log(T)`` (roughly 0 = one-hot, 1 = uniform).
``weight_mean`` /   mean & variance of the *raw* attention weights over valid
``weight_var``      causal entries.
``sparsity``        fraction of valid causal entries with ``w < threshold``
                    (default 1e-3).
``top1_mass``       mean probability mass of each query's largest weight.
``diag_mass``       mean weight on the query's own position (locality).
``head_diversity``  1 - mean pairwise cosine similarity between the flattened
                    attention maps of the heads inside a layer, averaged over
                    layers and batch items. 0 = identical heads, 1 = orthogonal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from utils.env import autocast_context

_EPS = 1e-12


def _new_accumulator() -> Dict[str, float]:
    return {
        "n_entries": 0.0,
        "n_rows": 0.0,
        "weight_sum": 0.0,
        "weight_sq_sum": 0.0,
        "entropy_sum": 0.0,
        "row_mass_sum": 0.0,
        "sparse_sum": 0.0,
        "top1_sum": 0.0,
        "diag_sum": 0.0,
        "head_div_sum": 0.0,
        "head_div_count": 0.0,
    }


def _merge(target: Dict[str, float], src: Dict[str, float]) -> None:
    for key, value in src.items():
        target[key] = target.get(key, 0.0) + float(value)


def _finalize(acc: Dict[str, float], seq_len: int, threshold: float) -> Dict[str, float]:
    n_entries = max(acc["n_entries"], 1.0)
    n_rows = max(acc["n_rows"], 1.0)
    mean_w = acc["weight_sum"] / n_entries
    var_w = max(acc["weight_sq_sum"] / n_entries - mean_w**2, 0.0)
    entropy = acc["entropy_sum"] / n_rows
    return {
        "row_mass": acc["row_mass_sum"] / n_rows,
        "entropy": entropy,
        "entropy_frac": entropy / float(np.log(seq_len)) if seq_len > 1 else 0.0,
        "weight_mean": mean_w,
        "weight_var": var_w,
        "sparsity": acc["sparse_sum"] / n_entries,
        "sparsity_threshold": float(threshold),
        "top1_mass": acc["top1_sum"] / n_rows,
        "diag_mass": acc["diag_sum"] / n_rows,
        "head_diversity": acc["head_div_sum"] / max(acc["head_div_count"], 1.0),
        "n_rows": acc["n_rows"],
    }


def _layer_stats(w: torch.Tensor, valid: torch.Tensor, threshold: float) -> Dict[str, float]:
    """``w``: [B, H, T, T] float32, ``valid``: [T, T] bool (lower triangle)."""
    batch, heads, seq_len, _ = w.shape
    valid_f = valid.to(w.dtype)

    row_sum = w.sum(dim=-1, keepdim=True).clamp_min(_EPS)
    p = w / row_sum
    logp = torch.log(p + _EPS)
    entropy = -(p * logp * valid_f).sum(dim=-1)  # [B,H,T]

    w_valid = w * valid_f
    acc = {
        "n_entries": float(valid_f.sum().item() * batch * heads),
        "n_rows": float(batch * heads * seq_len),
        "weight_sum": float(w_valid.sum().item()),
        "weight_sq_sum": float((w_valid**2).sum().item()),
        "entropy_sum": float(entropy.sum().item()),
        "row_mass_sum": float(row_sum.squeeze(-1).sum().item()),
        "sparse_sum": float(((w < threshold) & valid).to(w.dtype).sum().item()),
        "top1_sum": float(p.max(dim=-1).values.sum().item()),
        "diag_sum": float(torch.diagonal(p, dim1=-2, dim2=-1).sum().item()),
    }

    # head diversity: 1 - mean pairwise cosine similarity of head maps
    flat = p.reshape(batch, heads, -1)  # [B,H,T*T]
    flat = torch.nn.functional.normalize(flat, p=2, dim=-1, eps=1e-8)
    sim = torch.einsum("bhd,bgd->bhg", flat, flat)  # [B,H,H]
    if heads > 1:
        mask = ~torch.eye(heads, dtype=torch.bool, device=w.device)
        pairwise = sim[:, mask].mean(dim=-1)  # [B]
        acc["head_div_sum"] = float((1.0 - pairwise).sum().item())
        acc["head_div_count"] = float(batch)
    else:
        acc["head_div_sum"] = 0.0
        acc["head_div_count"] = 0.0
    return acc


@torch.no_grad()
def collect_attention_stats(
    model,
    batcher,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    max_batches: int = 8,
    threshold: float = 1e-3,
    tokenizer: Optional[Any] = None,
    keep_heatmaps: bool = True,
) -> Dict[str, Any]:
    """Aggregate attention statistics over ``max_batches`` evaluation batches."""
    was_training = model.training
    model.eval()

    overall = _new_accumulator()
    per_layer: Dict[int, Dict[str, float]] = {}
    heatmaps: List[np.ndarray] = []
    tokens: Optional[List[str]] = None
    seq_len_seen = 0

    for batch_idx, (x, y) in enumerate(batcher):
        if batch_idx >= max_batches:
            break
        x = x.to(device)
        with autocast_context(device, amp_dtype, use_amp):
            _, _, maps = model(x, need_attn=True)
        if maps is None:
            raise RuntimeError("model did not return attention maps")

        seq_len = int(x.size(1))
        seq_len_seen = seq_len
        valid = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))

        for layer_idx, w in enumerate(maps):
            w = w.float()
            stats = _layer_stats(w, valid, threshold)
            _merge(overall, stats)
            _merge(per_layer.setdefault(layer_idx, _new_accumulator()), stats)

            if keep_heatmaps and batch_idx == 0:
                heatmaps.append(w[0].detach().cpu().numpy().astype(np.float32))
                if tokens is None:
                    ids = x[0].detach().cpu().tolist()
                    decode = getattr(tokenizer, "decode", None)
                    if callable(decode):
                        tokens = [str(decode([int(i)])) for i in ids]
                    else:
                        tokens = [str(int(i)) for i in ids]

    model.train(was_training)

    result: Dict[str, Any] = _finalize(overall, seq_len_seen or 2, threshold)
    result["per_layer"] = {
        int(layer): _finalize(acc, seq_len_seen or 2, threshold)
        for layer, acc in sorted(per_layer.items())
    }
    if heatmaps:
        result["heatmaps"] = np.stack(heatmaps).astype(np.float32)  # [L,H,T,T]
        result["tokens"] = np.asarray(tokens or [], dtype=object)
    return result
