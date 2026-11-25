#!/usr/bin/env python
"""Run one attention experiment (single seed).

Examples
--------
python experiments/run_experiment.py --attention normalized_sigmoid
python experiments/run_experiment.py --attention gated_sigmoid --seed 123 --epochs 2
python experiments/run_experiment.py --attention softmax --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner import ATTENTIONS, build_config, run_dir_for, run_one  # noqa: E402
from utils.config import get, load_experiment_config, resolve_path  # noqa: E402
from utils.env import persistence_warning  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--attention",
        choices=list(ATTENTIONS),
        default=None,
        help="attention mechanism (default: model.attention_type from the config)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--experiment-config", default=None, help="extra YAML merged on top")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config override, e.g. --set train.lr=1e-4",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="run root; use a persistent path, e.g. /mnt/workspace/sigmoid-atten/runs "
        "(Aliyun DSW) or /content/drive/MyDrive/sigmoid-atten/runs (Colab)",
    )
    parser.add_argument("--name", default=None, help="experiment name / results sub-directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None, help="auto|fp16|bf16|fp32")
    parser.add_argument("--smoke", action="store_true", help="150-step pipeline smoke test")
    parser.add_argument("--synthetic", action="store_true", help="random tokens (pipeline test only)")
    parser.add_argument("--resume", default="auto", help="auto | never | <checkpoint path>")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite an existing results.json")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.attention is None:
        # respect model.attention_type from the YAML when --attention is omitted
        raw = load_experiment_config(
            resolve_path(args.config),
            resolve_path(args.experiment_config) if args.experiment_config else None,
            args.overrides,
        )
        attention = get(raw, "model.attention_type", "softmax")
    else:
        attention = args.attention

    cfg = build_config(
        attention=attention,
        seed=args.seed,
        config_path=args.config,
        experiment_config=args.experiment_config,
        overrides=args.overrides,
        output_dir=args.output_dir,
        name=args.name,
        smoke=args.smoke,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    if args.device != "auto":
        cfg["device"] = args.device
    if args.dtype:
        cfg["dtype"] = args.dtype
    if args.tensorboard:
        cfg.setdefault("project", {})["tensorboard"] = True

    warning = persistence_warning(
        resolve_path(cfg["project"]["output_dir"], cfg["project"].get("root"))
    )
    if warning:
        print("\n" + "!" * 78)
        print("[WARNING] " + warning)
        print("!" * 78 + "\n")

    started = time.time()
    result = run_one(
        cfg,
        resume=args.resume,
        force=args.force,
        eval_only=args.eval_only,
        synthetic=args.synthetic,
        quiet=args.quiet,
    )

    print("\n" + "=" * 78)
    print(f"run dir : {run_dir_for(cfg)}")
    if result.get("status") == "partial":
        print(f"status  : PARTIAL (stop reason: {result.get('stop_reason')})")
        print("         rerun the same command to resume from last.pt")
    else:
        print(f"attention       : {result['attention']}  seed={result['seed']}")
        print(f"params          : {result['params_total']:,}")
        print(f"best val loss   : {result['valid']['loss']:.4f} (ppl {result['valid']['ppl']:.2f})")
        print(f"test loss       : {result['test']['loss']:.4f} (ppl {result['test']['ppl']:.2f})")
        print(f"train seconds   : {result['train']['train_seconds']:.1f}")
        print(f"tokens / second : {result['train']['tokens_per_sec']:,.0f}")
        print(f"peak memory     : {result['train']['peak_mem_mb']:.0f} MB")
    print(f"elapsed         : {time.time() - started:.1f}s")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
