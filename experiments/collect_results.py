#!/usr/bin/env python
"""Aggregate ``results.json`` files into tidy CSVs (and a markdown table).

python experiments/collect_results.py --runs runs --out results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.env import read_json  # noqa: E402

RUN_COLUMNS: List[str] = [
    "exp_name",
    "attention",
    "seed",
    "smoke",
    "synthetic",
    "completed",
    "stop_reason",
    "params_total",
    "params_non_embedding",
    "epochs_run",
    "global_step",
    "best_epoch",
    "n_train_tokens",
    "batch_size",
    "block_size",
    "final_train_loss",
    "val_loss",
    "val_ppl",
    "test_loss",
    "test_ppl",
    "train_seconds",
    "wall_seconds",
    "tokens_per_sec",
    "peak_mem_mb",
    "nan_events",
    "skipped_steps",
    "train_loss_std",
    "loss_max_jump",
    "grad_norm_mean",
    "grad_norm_max",
    "forward_ms",
    "forward_backward_ms",
    "backward_ms",
    "bench_tokens_per_sec",
    "bench_peak_mem_mb",
    "attn_entropy",
    "attn_entropy_frac",
    "attn_row_mass",
    "attn_weight_mean",
    "attn_weight_var",
    "attn_sparsity",
    "attn_top1_mass",
    "attn_diag_mass",
    "head_diversity",
    "temperature_mean",
    "tau_learnable",
    "convergence_epoch",
    "convergence_step",
    "run_dir",
    "finished_at",
]

SUMMARY_METRICS = [
    ("test_ppl", "test_ppl"),
    ("val_ppl", "val_ppl"),
    ("test_loss", "test_loss"),
    ("train_seconds", "train_s"),
    ("tokens_per_sec", "tok/s"),
    ("peak_mem_mb", "peak_MB"),
    ("forward_ms", "fwd_ms"),
    ("backward_ms", "bwd_ms"),
    ("grad_norm_mean", "gnorm"),
    ("attn_entropy", "entropy"),
    ("attn_row_mass", "row_mass"),
    ("attn_sparsity", "sparsity"),
    ("attn_top1_mass", "top1"),
    ("head_diversity", "head_div"),
]


def _g(node: Any, *keys, default=None):
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def to_row(result: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one results dict into a single CSV row."""
    cfg = result.get("config", {}) or {}
    row = {
        "exp_name": result.get("exp_name"),
        "attention": result.get("attention"),
        "seed": result.get("seed"),
        "smoke": result.get("smoke"),
        "synthetic": result.get("synthetic"),
        "completed": _g(result, "train", "completed"),
        "stop_reason": _g(result, "train", "stop_reason"),
        "params_total": result.get("params_total"),
        "params_non_embedding": result.get("params_non_embedding"),
        "epochs_run": _g(result, "train", "epochs_run"),
        "global_step": _g(result, "train", "global_step"),
        "best_epoch": _g(result, "train", "best_epoch"),
        "n_train_tokens": result.get("n_train_tokens"),
        "batch_size": result.get("batch_size"),
        "block_size": result.get("block_size"),
        "final_train_loss": _g(result, "train", "final_train_loss"),
        "val_loss": _g(result, "valid", "loss"),
        "val_ppl": _g(result, "valid", "ppl"),
        "test_loss": _g(result, "test", "loss"),
        "test_ppl": _g(result, "test", "ppl"),
        "train_seconds": _g(result, "train", "train_seconds"),
        "wall_seconds": _g(result, "train", "wall_seconds"),
        "tokens_per_sec": _g(result, "train", "tokens_per_sec"),
        "peak_mem_mb": _g(result, "train", "peak_mem_mb"),
        "nan_events": _g(result, "train", "nan_events"),
        "skipped_steps": _g(result, "train", "skipped_steps"),
        "train_loss_std": _g(result, "stability", "train_loss_std"),
        "loss_max_jump": _g(result, "stability", "train_loss_max_jump"),
        "grad_norm_mean": _g(result, "stability", "grad_norm_mean"),
        "grad_norm_max": _g(result, "stability", "grad_norm_max"),
        "forward_ms": _g(result, "efficiency", "forward_ms"),
        "forward_backward_ms": _g(result, "efficiency", "forward_backward_ms"),
        "backward_ms": _g(result, "efficiency", "backward_ms"),
        "bench_tokens_per_sec": _g(result, "efficiency", "tokens_per_sec"),
        "bench_peak_mem_mb": _g(result, "efficiency", "peak_memory_mb"),
        "attn_entropy": _g(result, "attention_stats", "entropy"),
        "attn_entropy_frac": _g(result, "attention_stats", "entropy_frac"),
        "attn_row_mass": _g(result, "attention_stats", "row_mass"),
        "attn_weight_mean": _g(result, "attention_stats", "weight_mean"),
        "attn_weight_var": _g(result, "attention_stats", "weight_var"),
        "attn_sparsity": _g(result, "attention_stats", "sparsity"),
        "attn_top1_mass": _g(result, "attention_stats", "top1_mass"),
        "attn_diag_mass": _g(result, "attention_stats", "diag_mass"),
        "head_diversity": _g(result, "attention_stats", "head_diversity"),
        "temperature_mean": _g(result, "temperature", "mean"),
        "tau_learnable": _g(cfg, "model", "attn", "learnable_temperature"),
        "convergence_epoch": _g(result, "convergence", "epoch"),
        "convergence_step": _g(result, "convergence", "global_step"),
        "run_dir": result.get("run_dir"),
        "finished_at": result.get("finished_at"),
    }
    return row


def load_results(root: str | Path) -> List[Dict[str, Any]]:
    root = Path(root)
    if not root.exists():
        return []
    results = []
    for path in sorted(root.rglob("results.json")):
        data = read_json(path)
        if isinstance(data, dict):
            # trust the directory we just read: makes plotting work for a backup
            # copy or a restored run tree, not only for the original location
            data.setdefault("run_dir", str(path.parent))
            data["run_dir_abs"] = str(path.parent.resolve())
            results.append(data)
    return results


def build_frames(results: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    rows = [to_row(r) for r in results]
    runs = pd.DataFrame(rows)
    if runs.empty:
        empty = pd.DataFrame(columns=RUN_COLUMNS)
        return {"runs": empty, "summary": pd.DataFrame(), "temp_sweep": pd.DataFrame()}
    runs = runs.reindex(columns=RUN_COLUMNS)
    for column in RUN_COLUMNS:
        if column in ("exp_name", "attention", "stop_reason", "run_dir", "finished_at"):
            continue
        runs[column] = pd.to_numeric(runs[column], errors="coerce")
    runs = runs.sort_values(["attention", "seed"]).reset_index(drop=True)

    summary = summarize(runs)
    temp = runs[runs["attention"] == "temperature_sigmoid"].copy()
    return {"runs": runs, "summary": summary, "temp_sweep": temp}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean / std across seeds for every experiment (attention variant)."""
    group = runs.groupby("exp_name", dropna=False)
    rows = []
    for exp_name, frame in group:
        row: Dict[str, Any] = {
            "exp_name": exp_name,
            "attention": frame["attention"].iloc[0],
            "n_seeds": int(frame["seed"].nunique()),
            "seeds": ",".join(str(int(s)) for s in sorted(frame["seed"].dropna().unique())),
        }
        for column, short in SUMMARY_METRICS:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            row[f"{short}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{short}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        row["params_total"] = int(frame["params_total"].iloc[0]) if frame["params_total"].notna().any() else None
        rows.append(row)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        order = {name: i for i, name in enumerate(order_attentions())}
        summary["_order"] = summary["attention"].map(lambda a: order.get(a, 99))
        summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return summary


def order_attentions() -> List[str]:
    return [
        "softmax",
        "sigmoid",
        "normalized_sigmoid",
        "temperature_sigmoid",
        "gated_sigmoid",
    ]


def to_markdown(runs: pd.DataFrame, summary: pd.DataFrame) -> str:
    lines = ["# Result summary", ""]
    lines.append(f"Runs: {len(runs)} (mean +/- std across seeds)")
    lines.append("")
    if summary.empty:
        lines.append("_no completed runs yet_")
        return "\n".join(lines)

    header = (
        "| exp | seeds | test ppl | val ppl | train s | tok/s | peak MB | "
        "fwd ms | bwd ms | entropy | row mass | sparsity | head div |"
    )
    lines.append(header)
    lines.append("|" + "---|" * 13)
    for _, r in summary.iterrows():
        lines.append(
            "| {exp} | {n} | {tp:.2f} +/- {tps:.2f} | {vp:.2f} +/- {vps:.2f} | "
            "{ts:.0f} +/- {tss:.0f} | {tok:,.0f} | {mem:.0f} | {fwd:.1f} | {bwd:.1f} | "
            "{ent:.3f} +/- {ents:.3f} | {mass:.3f} | {spar:.3f} | {div:.3f} |".format(
                exp=r["exp_name"],
                n=r["n_seeds"],
                tp=r.get("test_ppl_mean", np.nan),
                tps=r.get("test_ppl_std", np.nan),
                vp=r.get("val_ppl_mean", np.nan),
                vps=r.get("val_ppl_std", np.nan),
                ts=r.get("train_s_mean", np.nan),
                tss=r.get("train_s_std", np.nan),
                tok=r.get("tok/s_mean", np.nan) or np.nan,
                mem=r.get("peak_MB_mean", np.nan) or np.nan,
                fwd=r.get("fwd_ms_mean", np.nan) or np.nan,
                bwd=r.get("bwd_ms_mean", np.nan) or np.nan,
                ent=r.get("entropy_mean", np.nan),
                ents=r.get("entropy_std", np.nan),
                mass=r.get("row_mass_mean", np.nan),
                spar=r.get("sparsity_mean", np.nan),
                div=r.get("head_div_mean", np.nan),
            )
        )
    lines.append("")
    return "\n".join(lines)


def collect(root: str | Path, out_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """Read all results under ``root`` and write CSV/markdown artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(root)
    frames = build_frames(results)
    runs, summary, temp = frames["runs"], frames["summary"], frames["temp_sweep"]

    runs.to_csv(out_dir / "runs.csv", index=False)
    if not summary.empty:
        summary.to_csv(out_dir / "summary.csv", index=False)
    if not temp.empty:
        temp.to_csv(out_dir / "temp_sweep.csv", index=False)
    (out_dir / "summary.md").write_text(to_markdown(runs, summary), encoding="utf-8")

    print(f"[collect] {len(runs)} runs from {root} -> {out_dir}")
    if not summary.empty:
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(
                summary[
                    ["exp_name", "n_seeds", "test_ppl_mean", "test_ppl_std", "train_s_mean", "peak_MB_mean"]
                ].to_string(index=False)
            )
    return frames


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs", help="root directory to scan for results.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    collect(args.runs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
