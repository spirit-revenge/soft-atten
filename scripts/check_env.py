#!/usr/bin/env python
"""Environment check + throughput probe (run this before a long cloud session).

It prints the runtime facts that go into ``env.json`` and measures the actual
tokens/second of the configured model for a few steps, from which the total
time of the full 15-run grid is estimated.

python scripts/check_env.py
python scripts/check_env.py --epochs 10 --seeds 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from models import TransformerLM  # noqa: E402
from utils.env import (  # noqa: E402
    cloud_runtime,
    configure_hf_mirror,
    dsw_workspace,
    drive_mounted,
    environment_info,
    is_colab,
    persistence_warning,
    resolve_amp,
    resolve_device,
)

# WikiText-2 train split, GPT-2 tokenised with EOS separators (measured)
WIKITEXT2_TRAIN_TOKENS = 2_415_651


def main(argv=None) -> int:
    configure_hf_mirror()  # before any transformers/datasets import
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--runs-per-seed", type=int, default=5, help="5 attention mechanisms")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--output-dir", default="runs", help="where checkpoints will be written")
    args = parser.parse_args(argv)

    device = resolve_device("auto")
    amp_dtype, use_amp = resolve_amp(device, args.dtype)
    info = environment_info(Path(__file__).resolve().parents[1])
    for duplicate in ("runtime", "hf_endpoint", "dsw_workspace"):
        info.pop(duplicate, None)   # printed explicitly below

    print("=" * 66)
    print("environment")
    print("=" * 66)
    for key, value in info.items():
        print(f"  {key:<22} {value}")
    print(f"  {'device':<22} {device}")
    print(f"  {'autocast dtype':<22} {amp_dtype} (enabled={use_amp})")
    print(f"  {'runtime':<22} {cloud_runtime()}")
    workspace = dsw_workspace()
    if workspace is not None:
        print(f"  {'DSW workspace':<22} {workspace}  (persistent)")
    if is_colab():
        print(f"  {'drive mounted':<22} {drive_mounted()}")
    print(f"  {'HF endpoint':<22} {os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'}")
    warning = persistence_warning(args.output_dir)
    print(f"  {'output persistence':<22} {'EPHEMERAL' if warning else 'persistent'}")
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"  {'gpu memory free':<22} {free / 2**30:.2f} / {total / 2**30:.2f} GiB")

    cfg = {
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 1024,
        "max_seq_len": args.block_size,
    }
    model = TransformerLM(vocab_size=50257, **cfg).to(device).train()
    print(f"  {'parameters':<22} {model.num_parameters(non_embedding=False):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    autocast = torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp)

    x = torch.randint(0, 50257, (args.batch_size, args.block_size), device=device)
    y = torch.randint(0, 50257, (args.batch_size, args.block_size), device=device)

    # warm-up (kernel autotuning, cudnn benchmarks, ...)
    for _ in range(3):
        with autocast:
            _, loss, _ = model(x, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    for _ in range(args.steps):
        with autocast:
            _, loss, _ = model(x, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    tokens = args.steps * args.batch_size * args.block_size
    tps = tokens / max(elapsed, 1e-9)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0

    print("=" * 66)
    print(f"  throughput            {tps:,.0f} tokens/s")
    print(f"  step time             {elapsed / args.steps * 1e3:.1f} ms "
          f"(batch {args.batch_size}, seq {args.block_size})")
    print(f"  peak memory           {peak:.2f} GiB")

    tokens_per_epoch = WIKITEXT2_TRAIN_TOKENS
    grid_epochs = args.epochs * args.seeds * args.runs_per_seed
    grid_tokens = tokens_per_epoch * grid_epochs
    hours = grid_tokens / max(tps, 1.0) / 3600
    print("=" * 66)
    print(f"  full grid             {args.runs_per_seed * args.seeds} runs x {args.epochs} epochs")
    print(f"  total tokens          {grid_tokens / 1e9:.2f} B")
    print(f"  estimated time        {hours:.1f} h  (training only)")
    print("  session advice        use --time-budget-min 240 and resume in the next session")
    if warning:
        print("!" * 78)
        print("[WARNING] " + warning)
        print("!" * 78)
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
