#!/usr/bin/env python
"""Render every report figure from finished runs.

python visualization/make_figures.py --runs runs --out results/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.collect_results import load_results  # noqa: E402
from visualization.plots import make_all  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results/figures")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)

    results = load_results(args.runs)
    if not results:
        print(f"no results.json found under {args.runs}; run the experiments first")
        return 1
    produced = make_all(results, args.out, dpi=args.dpi)
    print(f"\n{len(produced)} figure(s) written to {args.out}")
    return 0 if produced else 1


if __name__ == "__main__":
    raise SystemExit(main())
