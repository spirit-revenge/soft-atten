"""All nine report figures.

Every function takes the list of ``results.json`` dicts (see
``experiments.collect_results.load_results``) and writes one PNG.  Figures are
skipped with a warning when the required data is not available yet, so the
plotting step is safe to run on a partially finished experiment grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
from utils.config import PROJECT_ROOT  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ATTENTIONS: Sequence[str] = (
    "softmax",
    "sigmoid",
    "normalized_sigmoid",
    "temperature_sigmoid",
    "gated_sigmoid",
)
LABELS = {
    "softmax": "Softmax (baseline)",
    "sigmoid": "Sigmoid (raw)",
    "normalized_sigmoid": "Sigmoid (normalised)",
    "temperature_sigmoid": "Sigmoid (temperature)",
    "gated_sigmoid": "Sigmoid (gated)",
}
PALETTE = {
    "softmax": "#1f77b4",
    "sigmoid": "#d62728",
    "normalized_sigmoid": "#2ca02c",
    "temperature_sigmoid": "#ff7f0e",
    "gated_sigmoid": "#9467bd",
}


def setup_style(dpi: int = 150) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": dpi,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.autolayout": True,
        }
    )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _by_attention(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for res in results:
        if res.get("status") == "partial":
            continue
        attention = res.get("attention")
        if attention in ATTENTIONS:
            grouped.setdefault(attention, []).append(res)
    for attention in grouped:
        grouped[attention].sort(key=lambda r: r.get("seed", 0))
    return {a: grouped[a] for a in ATTENTIONS if a in grouped}


def _ordered(grouped: Dict[str, Any]) -> List[str]:
    return [a for a in ATTENTIONS if a in grouped]


def _run_path(res: Dict[str, Any]) -> Path:
    """Absolute run directory (prefers ``run_dir_abs`` written by the runner)."""
    raw = res.get("run_dir_abs") or res.get("run_dir") or ""
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _metrics_frame(res: Dict[str, Any]) -> Optional[pd.DataFrame]:
    path = _run_path(res) / "metrics.csv"
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    return frame if not frame.empty else None


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _bar_with_seeds(ax, grouped, key, ylabel, title, log=False):
    names = _ordered(grouped)
    values, errors, seeds_x, seeds_y = [], [], [], []
    rng = np.random.default_rng(0)
    for i, attention in enumerate(names):
        vals = [v for v in (_dig(r, *key) for r in grouped[attention]) if v is not None and np.isfinite(v)]
        values.append(float(np.mean(vals)) if vals else np.nan)
        errors.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        for v in vals:
            seeds_x.append(i + rng.uniform(-0.08, 0.08))
            seeds_y.append(v)

    positions = np.arange(len(names))
    ax.bar(
        positions,
        values,
        yerr=errors,
        capsize=4,
        color=[PALETTE[a] for a in names],
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.scatter(seeds_x, seeds_y, color="black", s=14, zorder=3, label="individual seeds")
    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")


def _dig(node: Any, *keys, default=None):
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


# --------------------------------------------------------------------------- #
# 1. training loss
# --------------------------------------------------------------------------- #
def fig_training_loss(results, out_dir: Path, dpi: int = 150) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    plotted = False
    for attention in _ordered(grouped):
        curves = []
        for res in grouped[attention]:
            frame = _metrics_frame(res)
            if frame is None:
                continue
            curve = frame[frame["phase"] == "train"][["global_step", "loss"]].dropna()
            if not curve.empty:
                curves.append(curve.set_index("global_step")["loss"])
        if not curves:
            continue
        stacked = pd.concat(curves, axis=1)
        mean, std = stacked.mean(axis=1), stacked.std(axis=1).fillna(0.0)
        ax.plot(mean.index, mean.values, color=PALETTE[attention], label=LABELS[attention])
        ax.fill_between(mean.index, mean - std, mean + std, color=PALETTE[attention], alpha=0.15)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (cross-entropy)")
    ax.set_title("Training loss (mean +/- std across seeds)")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "fig1_training_loss.png")


# --------------------------------------------------------------------------- #
# 2. validation loss
# --------------------------------------------------------------------------- #
def fig_validation_loss(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    plotted = False
    for attention in _ordered(grouped):
        series = []
        for res in grouped[attention]:
            history = res.get("history") or []
            if history:
                series.append(
                    pd.Series(
                        [h["val_loss"] for h in history],
                        index=[h["epoch"] for h in history],
                    )
                )
        if not series:
            continue
        stacked = pd.concat(series, axis=1)
        mean, std = stacked.mean(axis=1), stacked.std(axis=1).fillna(0.0)
        ax.plot(mean.index, mean.values, marker="o", ms=3, color=PALETTE[attention], label=LABELS[attention])
        ax.fill_between(mean.index, mean - std, mean + std, color=PALETTE[attention], alpha=0.15)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss (mean +/- std across seeds)")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "fig2_validation_loss.png")


# --------------------------------------------------------------------------- #
# 3. perplexity
# --------------------------------------------------------------------------- #
def fig_perplexity(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    _bar_with_seeds(axes[0], grouped, ("test", "ppl"), "test perplexity", "Test perplexity (lower is better)")
    _bar_with_seeds(axes[1], grouped, ("valid", "ppl"), "validation perplexity", "Best validation perplexity")
    return _save(fig, out_dir, "fig3_perplexity.png")


# --------------------------------------------------------------------------- #
# 4. training time / throughput
# --------------------------------------------------------------------------- #
def fig_training_time(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    names = _ordered(grouped)
    positions = np.arange(len(names))
    times = [np.mean([_dig(r, "train", "train_seconds") or np.nan for r in grouped[a]]) for a in names]
    t_err = [
        np.std([_dig(r, "train", "train_seconds") or np.nan for r in grouped[a]], ddof=1)
        if len(grouped[a]) > 1
        else 0.0
        for a in names
    ]
    axes[0].bar(positions, times, yerr=t_err, capsize=4, color=[PALETTE[a] for a in names], alpha=0.85, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=8)
    axes[0].set_ylabel("wall-clock training time (s)")
    axes[0].set_title("Training time (identical architecture/schedule)")

    tps = [np.mean([_dig(r, "train", "tokens_per_sec") or np.nan for r in grouped[a]]) for a in names]
    axes[1].bar(positions, tps, color=[PALETTE[a] for a in names], alpha=0.85, edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=8)
    axes[1].set_ylabel("training throughput (tokens / s)")
    axes[1].set_title("Training throughput")
    return _save(fig, out_dir, "fig4_training_time.png")


# --------------------------------------------------------------------------- #
# 5. GPU memory
# --------------------------------------------------------------------------- #
def fig_gpu_memory(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    names = _ordered(grouped)
    positions = np.arange(len(names))
    train_mem = [np.mean([_dig(r, "train", "peak_mem_mb") or 0.0 for r in grouped[a]]) for a in names]
    bench_mem = [np.mean([_dig(r, "efficiency", "peak_memory_mb") or 0.0 for r in grouped[a]]) for a in names]
    width = 0.38
    ax.bar(positions - width / 2, train_mem, width, label="training peak", color=[PALETTE[a] for a in names], alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(positions + width / 2, bench_mem, width, label="benchmark peak (fwd+bwd)", color=[PALETTE[a] for a in names], alpha=0.45, edgecolor="black", linewidth=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=8)
    ax.set_ylabel("peak GPU memory (MB)")
    ax.set_title("Peak GPU memory")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "fig5_gpu_memory.png")


# --------------------------------------------------------------------------- #
# 6. attention entropy / sparsity
# --------------------------------------------------------------------------- #
def fig_attention_entropy(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    specs = [
        (("attention_stats", "entropy"), "attention entropy (nats)", "Attention entropy (row-normalised)"),
        (("attention_stats", "sparsity"), "fraction of weights < 1e-3", "Attention sparsity"),
        (("attention_stats", "row_mass"), "mean row mass", "Row mass (1 = normalised)"),
    ]
    names = _ordered(grouped)
    positions = np.arange(len(names))
    for ax, (key, ylabel, title) in zip(axes, specs):
        values = [np.mean([_dig(r, *key) or np.nan for r in grouped[a]]) for a in names]
        errors = [
            np.std([_dig(r, *key) or np.nan for r in grouped[a]], ddof=1) if len(grouped[a]) > 1 else 0.0
            for a in names
        ]
        ax.bar(positions, values, yerr=errors, capsize=3, color=[PALETTE[a] for a in names], alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.set_xticks(positions)
        ax.set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    return _save(fig, out_dir, "fig6_attention_entropy.png")


# --------------------------------------------------------------------------- #
# 7. attention heatmaps
# --------------------------------------------------------------------------- #
def fig_attention_heatmaps(results, out_dir: Path, layer: int = 0) -> Optional[Path]:
    available = []
    for res in _by_attention(results).values():
        for item in res:
            path = _run_path(item) / "attention_maps.npz"
            if path.exists():
                available.append((item["attention"], item["seed"], path))
                break
    if not available:
        return None
    available.sort(key=lambda x: ATTENTIONS.index(x[0]))
    max_heads = 0
    loaded = []
    for attention, seed, path in available:
        with np.load(path, allow_pickle=True) as npz:
            maps = npz["heatmaps"]  # [L, H, T, T]
        if layer >= maps.shape[0]:
            continue
        maps = maps[layer]
        max_heads = max(max_heads, maps.shape[0])
        loaded.append((attention, seed, maps))
    if not loaded:
        return None

    fig, axes = plt.subplots(
        len(loaded), max_heads, figsize=(2.2 * max_heads, 2.2 * len(loaded)), squeeze=False
    )
    for row, (attention, seed, maps) in enumerate(loaded):
        for head in range(max_heads):
            ax = axes[row][head]
            if head >= maps.shape[0]:
                ax.axis("off")
                continue
            matrix = maps[head]
            vmax = float(np.percentile(matrix, 99.5)) or 1.0
            ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax, origin="upper")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"head {head}", fontsize=9)
            if head == 0:
                ax.set_ylabel(f"{LABELS[attention]}\n(seed {seed})", fontsize=8)
    fig.suptitle(f"Causal attention maps, layer {layer} (first test sequence)", fontsize=11)
    return _save(fig, out_dir, f"fig7_attention_heatmaps_layer{layer}.png")


# --------------------------------------------------------------------------- #
# 8. temperature sensitivity
# --------------------------------------------------------------------------- #
def fig_temperature_sensitivity(results, out_dir: Path) -> Optional[Path]:
    fixed: Dict[float, List[float]] = {}
    learnable: List[float] = []
    learned_taus: List[float] = []
    for res in results:
        if res.get("attention") != "temperature_sigmoid" or res.get("status") == "partial":
            continue
        learn = _dig(res, "config", "model", "attn", "learnable_temperature")
        ppl = _dig(res, "valid", "ppl")
        if ppl is None:
            continue
        if learn is False:
            tau = float(_dig(res, "config", "model", "attn", "temperature", 1.0))
            fixed.setdefault(tau, []).append(ppl)
        elif learn:
            learnable.append(ppl)
            mean_tau = _dig(res, "temperature", "mean")
            if mean_tau:
                learned_taus.append(mean_tau)
    if not fixed and not learnable:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    xs, ys, errs, labels = [], [], [], []
    for tau in sorted(fixed):
        xs.append(tau)
        ys.append(float(np.mean(fixed[tau])))
        errs.append(float(np.std(fixed[tau], ddof=1)) if len(fixed[tau]) > 1 else 0.0)
        labels.append(f"tau={tau:g}")
    if fixed:
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="o",
            capsize=4,
            color=PALETTE["temperature_sigmoid"],
            label="fixed temperature",
        )
        if learnable:
            ax.axhline(
                float(np.mean(learnable)),
                color="black",
                linestyle="--",
                label=f"learnable tau=softplus(w) (ppl {np.mean(learnable):.1f})",
            )
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel("temperature tau")
        ax.set_ylabel("validation perplexity")
        ax.set_title("Temperature sensitivity (Exp 3)")
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "no fixed-temperature runs yet\nrun: python experiments/temperature_sweep.py",
            ha="center",
            va="center",
            fontsize=9,
        )

    ax = axes[1]
    if learned_taus:
        ax.hist(learned_taus, bins=min(10, max(3, len(learned_taus))), color=PALETTE["temperature_sigmoid"], alpha=0.85, edgecolor="black")
        ax.axvline(1.0, color="black", linestyle=":", label="initial tau = 1.0")
        ax.set_xlabel("final mean learned temperature")
        ax.set_ylabel("runs")
        ax.set_title("Learned temperature after training")
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "learnable tau runs not available", ha="center", va="center")
    return _save(fig, out_dir, "fig8_temperature_sensitivity.png")


# --------------------------------------------------------------------------- #
# 9. seed variance
# --------------------------------------------------------------------------- #
def fig_seed_variance(results, out_dir: Path) -> Optional[Path]:
    grouped = _by_attention(results)
    if not grouped:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    names = _ordered(grouped)
    rng = np.random.default_rng(0)
    for i, attention in enumerate(names):
        seeds = [r.get("seed") for r in grouped[attention]]
        values = [_dig(r, "test", "ppl") for r in grouped[attention]]
        xs = i + rng.uniform(-0.12, 0.12, size=len(seeds))
        axes[0].scatter(xs, values, color=PALETTE[attention], s=45, label=LABELS[attention], zorder=3)
        mean = np.nanmean(values)
        axes[0].plot([i - 0.22, i + 0.22], [mean, mean], color="black", linewidth=1.4)
        for x, y, seed in zip(xs, values, seeds):
            axes[0].annotate(str(seed), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    axes[0].set_xticks(np.arange(len(names)))
    axes[0].set_xticklabels([LABELS[a].replace(" (", "\n(") for a in names], fontsize=7)
    axes[0].set_ylabel("test perplexity")
    axes[0].set_title("Per-seed test perplexity")

    for attention in names:
        for res in grouped[attention]:
            history = res.get("history") or []
            if not history:
                continue
            axes[1].plot(
                [h["epoch"] for h in history],
                [h["val_loss"] for h in history],
                color=PALETTE[attention],
                alpha=0.55,
                linewidth=1.0,
            )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation loss")
    axes[1].set_title("Seed-to-seed spread of validation curves")
    handles = [plt.Line2D([], [], color=PALETTE[a], label=LABELS[a]) for a in names]
    axes[1].legend(handles=handles, fontsize=7)
    return _save(fig, out_dir, "fig9_seed_variance.png")


# --------------------------------------------------------------------------- #
def make_all(results: List[Dict[str, Any]], out_dir: str | Path, dpi: int = 150) -> Dict[str, Path]:
    setup_style(dpi)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    produced: Dict[str, Path] = {}
    jobs = [
        ("fig1", lambda: fig_training_loss(results, out_dir)),
        ("fig2", lambda: fig_validation_loss(results, out_dir)),
        ("fig3", lambda: fig_perplexity(results, out_dir)),
        ("fig4", lambda: fig_training_time(results, out_dir)),
        ("fig5", lambda: fig_gpu_memory(results, out_dir)),
        ("fig6", lambda: fig_attention_entropy(results, out_dir)),
        ("fig7", lambda: fig_attention_heatmaps(results, out_dir, layer=0)),
        ("fig7b", lambda: fig_attention_heatmaps(results, out_dir, layer=-1)),
        ("fig8", lambda: fig_temperature_sensitivity(results, out_dir)),
        ("fig9", lambda: fig_seed_variance(results, out_dir)),
    ]
    for name, job in jobs:
        try:
            path = job()
        except Exception as exc:  # a broken figure must not kill the report
            print(f"[figures] {name} failed: {type(exc).__name__}: {exc}")
            continue
        if path is not None:
            produced[name] = path
            print(f"[figures] {path}")
        else:
            print(f"[figures] {name}: not enough data yet, skipped")
    return produced
