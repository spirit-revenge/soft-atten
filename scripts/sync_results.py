#!/usr/bin/env python
"""Copy experiment artefacts to a persistent location (DSW workspace / Drive).

Only the *small* files are copied by default -- enough to rebuild every table
and figure:

    results.json  eval.json  config.yaml  env.json  metrics.csv
    trainer_state.json  train.log  attention_maps.npz

Usage
-----
python scripts/sync_results.py \
    --runs /content/runs \
    --dest /content/drive/MyDrive/sigmoid-attention/backup \
    --results-dir results --verify

Re-running is cheap: unchanged files are skipped (size + mtime check).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.backup import (  # noqa: E402
    backup_run,
    backup_summary,
    copy_aggregate,
    verify_json_files,
)
from utils.env import persistence_warning  # noqa: E402

def find_run_dirs(runs_root: Path) -> List[Path]:
    """Every directory that looks like one run (results.json or trainer_state.json)."""
    run_dirs = set()
    for marker in ("results.json", "trainer_state.json", "partial.json"):
        run_dirs |= {path.parent for path in runs_root.rglob(marker)}
    return sorted(run_dirs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", default="runs", help="runs root directory")
    parser.add_argument(
        "--dest",
        required=True,
        help="backup directory (persistent path: /mnt/workspace/... on DSW, Drive on Colab)",
    )
    parser.add_argument("--results-dir", default="results", help="aggregate CSV/figure dir")
    parser.add_argument("--include-checkpoints", action="store_true", help="also copy *.pt (~260 MB/run)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true", help="check that copied JSON files parse")
    args = parser.parse_args(argv)

    runs_root = Path(args.runs).resolve()
    dest = Path(args.dest).expanduser()
    if not runs_root.exists():
        print(f"[sync] runs root not found: {runs_root}")
        return 1

    warn = persistence_warning(dest)
    if warn:
        print("!" * 78)
        print("[WARNING] " + warn)
        print("!" * 78)

    run_dirs = find_run_dirs(runs_root)
    if not run_dirs:
        print(f"[sync] no runs found under {runs_root}")
        return 1

    total_files = 0
    for run_dir in run_dirs:
        copied = backup_run(
            run_dir,
            dest,
            runs_root=runs_root,
            include_checkpoints=args.include_checkpoints,
            dry_run=args.dry_run,
        )
        total_files += len(copied)
        if copied:
            print(f"[sync] {run_dir.relative_to(runs_root)}: {len(copied)} file(s)")

    agg = copy_aggregate(Path(args.results_dir), dest / "results", dry_run=args.dry_run)
    if agg:
        print(f"[sync] aggregate results: {agg} file(s)")

    label = "would copy" if args.dry_run else "copied"
    print(f"[sync] {label} {total_files} run artefact(s) -> {dest}")

    summary = backup_summary(dest)
    print(
        f"[sync] backup now holds {summary.get('runs', 0)} run(s), "
        f"{summary.get('files', 0)} file(s), {summary.get('size_mb', 0)} MB"
    )

    if args.verify and not args.dry_run:
        broken = verify_json_files(dest)
        if broken:
            print(f"[sync] {len(broken)} unreadable JSON file(s):")
            for path in broken[:10]:
                print("   ", path)
            return 1
        print("[sync] verify: all JSON files parse")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
