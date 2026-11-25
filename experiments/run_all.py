#!/usr/bin/env python
"""Run the full comparison grid (5 attention mechanisms x N seeds).

Idempotent and cloud friendly (Google Colab / Alibaba Cloud PAI-DSW):

* finished runs (``results.json`` present) are skipped unless ``--force``;
* interrupted runs resume from ``last.pt``;
* ``--time-budget-min`` stops cleanly *between* runs so a short cloud session
  (Colab free tier, DSW instance) can be split over several days -- just re-run
  the same command;
* ``--smoke`` uses a 150-step budget and a separate ``runs_smoke`` directory.

Examples
--------
python experiments/run_all.py --smoke
python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \\
    --output-dir /mnt/workspace/sigmoid-atten/runs --time-budget-min 300   # Aliyun DSW
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner import ATTENTIONS, build_config, run_dir_for, run_one  # noqa: E402
from data import build_dataset  # noqa: E402
from utils.backup import backup_run, copy_aggregate  # noqa: E402
from utils.config import resolve_path  # noqa: E402
from utils.env import persistence_warning, resolve_device  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument(
        "--attentions", nargs="+", choices=list(ATTENTIONS), default=list(ATTENTIONS)
    )
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="stop starting new runs after this many minutes (resume later)",
    )
    parser.add_argument("--force", action="store_true", help="re-run finished runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="after every run, copy the small artefacts (results.json, metrics.csv, ...) "
        "here; use a persistent cloud path (Drive on Colab, /mnt/workspace on DSW)",
    )
    parser.add_argument("--no-collect", action="store_true", help="skip CSV aggregation")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    device = resolve_device(args.device)

    base_cfg = build_config(
        attention=args.attentions[0],
        seed=args.seeds[0],
        config_path=args.config,
        experiment_config=args.experiment_config,
        overrides=args.overrides,
        output_dir=args.output_dir,
        smoke=args.smoke,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    if args.device != "auto":
        base_cfg["device"] = args.device
    if args.dtype:
        base_cfg["dtype"] = args.dtype

    output_dir = resolve_path(
        base_cfg["project"]["output_dir"], base_cfg["project"].get("root")
    )
    warning = persistence_warning(output_dir)
    if warning:
        print("\n" + "!" * 78)
        print("[WARNING] " + warning)
        if not args.backup_dir:
            print("          (no --backup-dir given: results will be lost)")
        print("!" * 78 + "\n")

    runs_root = resolve_path(base_cfg["project"]["output_dir"])
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    # data is identical for every run in this invocation -> build it once
    data = None
    if not args.dry_run:
        data = build_dataset(base_cfg, log=print, synthetic=args.synthetic)

    total = len(args.attentions) * len(args.seeds)
    print(
        f"\n=== {total} runs: {len(args.attentions)} attention x {len(args.seeds)} seeds | "
        f"device={device} | epochs={base_cfg['train']['epochs']} | "
        f"out={output_dir} ===\n"
    )

    done, skipped, partial, failed = 0, 0, 0, 0
    plan = []
    for attention in args.attentions:
        for seed in args.seeds:
            cfg = build_config(
                attention=attention,
                seed=seed,
                config_path=args.config,
                experiment_config=args.experiment_config,
                overrides=args.overrides,
                output_dir=args.output_dir,
                smoke=args.smoke,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )
            if args.device != "auto":
                cfg["device"] = args.device
            if args.dtype:
                cfg["dtype"] = args.dtype
            plan.append((attention, seed, cfg))

    for index, (attention, seed, cfg) in enumerate(plan, start=1):
        run_dir = run_dir_for(cfg)
        finished = (run_dir / "results.json").exists()
        label = f"[{index}/{total}] {attention} seed={seed}"
        if finished and not args.force:
            print(f"{label}: already finished -> skip ({run_dir})")
            skipped += 1
            if backup_dir is not None:
                copied = backup_run(run_dir, backup_dir, runs_root=runs_root)
                if copied:
                    print(f"  backup: {len(copied)} file(s) -> {backup_dir}")
            continue

        if args.time_budget_min is not None:
            spent_min = (time.time() - started) / 60.0
            remaining_min = args.time_budget_min - spent_min
            if remaining_min <= 1.0:
                print(
                    f"\n[time budget] {args.time_budget_min} min used; stopping before "
                    f"{label}. Re-run the same command to continue."
                )
                break
            # leave a safety margin for evaluation / checkpoint writes
            setattr_time_budget(cfg, max(120.0, remaining_min * 60.0 - 180.0))

        print(f"\n{label}: {run_dir}")
        if args.dry_run:
            print(
                f"  would train {cfg['train']['epochs']} epochs, "
                f"max_steps={cfg['train'].get('max_steps')}, "
                f"batch={cfg['data']['batch_size']}, block={cfg['data']['block_size']}"
            )
            continue
        try:
            result = run_one(
                cfg,
                device=device,
                data=data,
                resume="auto",
                force=args.force,
                synthetic=args.synthetic,
                quiet=args.quiet,
            )
            if result.get("status") == "partial":
                partial += 1
                print(f"{label}: partial ({result.get('stop_reason')})")
            else:
                done += 1
                print(
                    f"{label}: test_ppl={result['test']['ppl']:.2f} "
                    f"val_ppl={result['valid']['ppl']:.2f} "
                    f"time={result['train']['train_seconds']:.0f}s"
                )
            if backup_dir is not None:
                copied = backup_run(run_dir, backup_dir, runs_root=runs_root)
                if copied:
                    print(f"  backup: {len(copied)} file(s) -> {backup_dir}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:  # keep the grid going; log and continue
            failed += 1
            print(f"{label}: FAILED -> {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc()

    elapsed = time.time() - started
    print(
        f"\n=== finished: trained={done} skipped={skipped} partial={partial} "
        f"failed={failed} in {elapsed / 60.0:.1f} min ==="
    )

    if not args.dry_run and not args.no_collect:
        from experiments.collect_results import collect

        out_dir = Path(args.output_dir or base_cfg["project"]["output_dir"])
        try:
            collect(out_dir, Path("results"))
            if backup_dir is not None:
                n = copy_aggregate(Path("results"), backup_dir / "results")
                if n:
                    print(f"[backup] {n} aggregate file(s) -> {backup_dir / 'results'}")
        except Exception as exc:  # aggregation is best-effort
            print(f"[collect] failed: {type(exc).__name__}: {exc}")
    return 0


def setattr_time_budget(cfg, seconds: float) -> None:
    """Cap the per-run training time so a session ends cleanly (run is resumable)."""
    train_cfg = cfg.setdefault("train", {})
    existing = train_cfg.get("max_seconds")
    train_cfg["max_seconds"] = min(float(existing), seconds) if existing else float(seconds)


if __name__ == "__main__":
    raise SystemExit(main())
