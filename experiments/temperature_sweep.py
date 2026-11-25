#!/usr/bin/env python
"""Temperature sensitivity sweep for Exp 3 (fixed tau vs learnable tau).

Runs the temperature-sigmoid variant with fixed temperatures 0.5 / 1.0 / 2.0.
The *learnable* variant is the main ``temperature_sigmoid`` run produced by
``run_all.py``, so it is not duplicated here; the plotting script picks it up
from ``results/runs.csv``.

A failing tau does not abort the sweep: the traceback is printed, the remaining
temperatures still run, and the exit code is non-zero only if nothing finished.
Memory is released between runs (3 sequential runs in one Colab process).

python experiments/temperature_sweep.py --seeds 42 --taus 0.5 1.0 2.0 --epochs 10
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import build_dataset  # noqa: E402
from experiments.runner import build_config, run_dir_for, run_one  # noqa: E402
from utils.backup import backup_run  # noqa: E402
from utils.config import resolve_path  # noqa: E402
from utils.env import persistence_warning, resolve_device  # noqa: E402

FIXED_TAUS = (0.5, 1.0, 2.0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--taus", type=float, nargs="+", default=list(FIXED_TAUS))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="stop starting new runs after N minutes (resume later)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="copy the small artefacts of every finished run into this directory",
    )
    parser.add_argument("--no-collect", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def _free_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(argv=None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    started = time.time()
    data = None
    done: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    stop = False
    data_warned = False
    for tau in args.taus:
        for seed in args.seeds:
            remaining_min = float("inf")
            if args.time_budget_min is not None:
                spent_min = (time.time() - started) / 60.0
                remaining_min = args.time_budget_min - spent_min
                if remaining_min <= 1.0:
                    print(
                        f"\n[time budget] {args.time_budget_min} min used; stopping before "
                        f"tau={tau:g} seed={seed}. Re-run the same command to continue."
                    )
                    stop = True
                    break

            name = f"tempsweep_tau{tau:g}"
            cfg = build_config(
                attention="temperature_sigmoid",
                seed=seed,
                config_path=args.config,
                overrides=[
                    "model.attn.learnable_temperature=false",
                    f"model.attn.temperature={tau}",
                ],
                output_dir=args.output_dir,
                name=name,
                smoke=args.smoke,
                epochs=args.epochs,
                batch_size=args.batch_size,
            )
            if args.device != "auto":
                cfg["device"] = args.device
            if args.time_budget_min is not None:
                remaining_s = max(120.0, remaining_min * 60.0 - 180.0)
                cfg.setdefault("train", {})["max_seconds"] = remaining_s

            run_dir = run_dir_for(cfg)
            if not data_warned:
                warn = persistence_warning(
                    resolve_path(cfg["project"]["output_dir"], cfg["project"].get("root"))
                )
                if warn:
                    print("\n" + "!" * 78)
                    print("[WARNING] " + warn)
                    if backup_dir is None:
                        print("          (no --backup-dir given: results will be lost)")
                    print("!" * 78 + "\n")
                    data_warned = True
            print(f"\n[temp sweep] tau={tau:g} seed={seed} -> {run_dir}")
            if args.dry_run:
                continue

            try:
                if data is None:
                    data = build_dataset(cfg, log=print, synthetic=args.synthetic)
                result = run_one(
                    cfg, device=device, data=data, quiet=args.quiet, resume="auto"
                )
                if result.get("status") == "partial":
                    print(
                        f"[temp sweep] tau={tau:g}: partial "
                        f"({result.get('stop_reason')}); rerun to resume"
                    )
                else:
                    print(
                        f"[temp sweep] tau={tau:g} val_ppl={result['valid']['ppl']:.2f} "
                        f"test_ppl={result['test']['ppl']:.2f}"
                    )
                    done.append(
                        {
                            "tau": tau,
                            "seed": seed,
                            "val_ppl": result["valid"]["ppl"],
                            "test_ppl": result["test"]["ppl"],
                        }
                    )
            except Exception as exc:  # one broken tau must not kill the sweep
                failures.append({"tau": tau, "seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                print("\n" + "!" * 72)
                print(f"[temp sweep] tau={tau:g} FAILED: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                print("!" * 72 + "\n")
            finally:
                if backup_dir is not None:
                    copied = backup_run(
                        run_dir, backup_dir, runs_root=resolve_path(cfg["project"]["output_dir"])
                    )
                    if copied:
                        print(f"  backup: {len(copied)} file(s) -> {backup_dir}")
                _free_memory(device)

        if stop:
            break

    print(f"\n=== temperature sweep finished in {(time.time() - started) / 60:.1f} min ===")
    if done:
        print(f"{'tau':>6} {'seed':>5} {'val_ppl':>10} {'test_ppl':>10}")
        for row in done:
            print(f"{row['tau']:>6g} {row['seed']:>5} {row['val_ppl']:>10.2f} {row['test_ppl']:>10.2f}")
    if failures:
        print(f"\n{len(failures)} failed run(s):")
        for row in failures:
            print(f"  tau={row['tau']:g} seed={row['seed']}: {row['error']}")

    if done and not args.dry_run and not args.no_collect:
        try:
            from experiments.collect_results import collect

            last_cfg = build_config(
                attention="temperature_sigmoid",
                seed=args.seeds[0],
                config_path=args.config,
                overrides=["model.attn.learnable_temperature=false"],
                output_dir=args.output_dir,
                smoke=args.smoke,
            )
            collect(Path(last_cfg["project"]["output_dir"]), Path("results"))
        except Exception as exc:  # reporting must not mask successful runs
            print(f"[temp sweep] aggregation failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
