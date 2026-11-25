"""Final evaluation of one trained run: test loss, efficiency, attention stats."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from data.batching import BlockBatcher
from utils.config import get
from utils.env import read_json, resolve_amp, write_json
from utils.logging import RunLogger

from .attention_stats import collect_attention_stats
from .efficiency import benchmark_efficiency
from .metrics import evaluate_loss


def convergence_point(history, tolerance: float = 0.01) -> Dict[str, Any]:
    """First epoch whose val loss is within ``tolerance`` of the final best."""
    if not history:
        return {"epoch": None, "global_step": None}
    best = min(h["val_loss"] for h in history)
    target = best * (1.0 + tolerance)
    for record in history:
        if record["val_loss"] <= target:
            return {"epoch": record["epoch"], "global_step": record["global_step"]}
    return {"epoch": None, "global_step": None}


def _temperature_report(model) -> Dict[str, Any]:
    per_layer = []
    for idx, attn in enumerate(model.attention_modules()):
        if hasattr(attn, "temperatures"):
            tau = attn.temperatures().detach().float().cpu()
            per_layer.append(
                {
                    "layer": idx,
                    "mean": float(tau.mean()),
                    "min": float(tau.min()),
                    "max": float(tau.max()),
                    "values": [float(v) for v in tau],
                }
            )
    if not per_layer:
        return {}
    means = [layer["mean"] for layer in per_layer]
    return {"per_layer": per_layer, "mean": float(np.mean(means))}


def evaluate_run(
    cfg: Dict[str, Any],
    model: torch.nn.Module,
    data,
    run_dir: str | Path,
    device: torch.device,
    logger: Optional[RunLogger] = None,
    checkpoint: Optional[str | Path] = None,
    collect_attention: bool = True,
) -> Dict[str, Any]:
    """Load the best checkpoint and evaluate it on the held-out test split."""
    run_dir = Path(run_dir)
    logger = logger or RunLogger(run_dir, quiet=True)
    ecfg = cfg.get("eval", {})
    amp_dtype, use_amp = resolve_amp(device, cfg.get("dtype", "auto"))

    ckpt_path = Path(checkpoint) if checkpoint else (run_dir / "best.pt")
    if not ckpt_path.exists():
        ckpt_path = run_dir / "last.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"no checkpoint in {run_dir}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    logger.info(f"[eval] loaded {ckpt_path.name}")

    test_batcher = BlockBatcher(
        data.test_blocks,
        int(ecfg.get("batch_size", 32)),
        shuffle=False,
        drop_last=False,
    )
    test = evaluate_loss(
        model,
        test_batcher,
        device,
        amp_dtype,
        use_amp,
        max_batches=ecfg.get("max_batches"),
    )
    logger.info(f"[eval] test loss {test['loss']:.4f} ppl {test['ppl']:.2f}")

    efficiency = benchmark_efficiency(
        model,
        device,
        block_size=data.block_size,
        batch_size=int(get(cfg, "data.batch_size", 16)),
        vocab_size=data.vocab_size,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        warmup=int(ecfg.get("latency_warmup", 10)),
        iters=int(ecfg.get("latency_iters", 50)),
    )
    logger.info(
        f"[eval] fwd {efficiency['forward_ms']:.2f}ms bwd {efficiency['backward_ms']:.2f}ms "
        f"{efficiency['tokens_per_sec']:,.0f} tok/s peak {efficiency['peak_memory_mb']:.0f}MB"
    )

    attention: Dict[str, Any] = {}
    if collect_attention:
        attn_batcher = BlockBatcher(
            data.test_blocks,
            int(ecfg.get("attention_batch_size", 8)),
            shuffle=False,
            drop_last=False,
        )
        attention = collect_attention_stats(
            model,
            attn_batcher,
            device,
            amp_dtype,
            use_amp,
            max_batches=int(ecfg.get("attention_batches", 8)),
            threshold=float(ecfg.get("sparsity_threshold", 1e-3)),
            tokenizer=data.tokenizer,
            keep_heatmaps=True,
        )
        if "heatmaps" in attention:
            heatmaps = attention.pop("heatmaps")
            tokens = attention.pop("tokens", np.asarray([], dtype=object))
            np.savez_compressed(
                run_dir / "attention_maps.npz",
                heatmaps=heatmaps,
                tokens=tokens,
            )
        logger.info(
            f"[eval] attention entropy {attention['entropy']:.3f} "
            f"row_mass {attention['row_mass']:.3f} "
            f"head_div {attention['head_diversity']:.3f}"
        )

    history = (read_json(run_dir / "trainer_state.json", {}) or {}).get("history", [])
    result = {
        "test_loss": test["loss"],
        "test_ppl": test["ppl"],
        "test_tokens": int(test["n_tokens"]),
        "efficiency": efficiency,
        "attention": attention,
        "temperature": _temperature_report(model),
        "convergence": convergence_point(history),
        "checkpoint": ckpt_path.name,
        "checkpoint_extra": ckpt.get("extra", {}),
    }
    write_json(run_dir / "eval.json", result)
    return result
