"""Incremental backup of run artefacts (the small, valuable files).

Why this exists
---------------
On Colab the VM disk (``/content`` except the Drive mount) is wiped when the
session ends.  A full ``last.pt`` is ~200 MB, but everything needed to *report*
a finished run is a few hundred kilobytes:

    results.json, eval.json, config.yaml, env.json, metrics.csv,
    trainer_state.json, train.log, attention_maps.npz

``backup_run`` copies exactly those files to a persistent location (usually a
Drive folder) and skips anything that is already up to date, so calling it after
every run costs almost nothing.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ARTIFACTS: Sequence[str] = (
    "results.json",
    "eval.json",
    "config.yaml",
    "env.json",
    "metrics.csv",
    "trainer_state.json",
    "train.log",
    "attention_maps.npz",
    "partial.json",
)


def _needs_copy(src: Path, dst: Path) -> bool:
    if not dst.exists():
        return True
    try:
        s, d = src.stat(), dst.stat()
    except OSError:
        return True
    return s.st_size != d.st_size or int(s.st_mtime) > int(d.st_mtime)


def _relative_run_path(run_dir: Path, runs_root: Optional[Path]) -> Path:
    if runs_root is not None:
        try:
            return run_dir.resolve().relative_to(Path(runs_root).resolve())
        except ValueError:
            pass
    return Path(run_dir.parent.name) / run_dir.name


def backup_run(
    run_dir: str | Path,
    backup_root: str | Path,
    runs_root: Optional[str | Path] = None,
    artifacts: Iterable[str] = ARTIFACTS,
    include_checkpoints: bool = False,
    dry_run: bool = False,
) -> List[str]:
    """Copy the small artefacts of one run into ``backup_root``.

    Returns the list of files that were (or would be) copied, as
    ``"<exp>/seed<seed>/<file>"`` strings.
    """
    run_dir = Path(run_dir)
    backup_root = Path(backup_root)
    rel = _relative_run_path(run_dir, Path(runs_root) if runs_root else None)
    dest_dir = backup_root / rel

    names = list(artifacts)
    if include_checkpoints:
        names += ["last.pt", "best.pt"]

    copied: List[str] = []
    for name in names:
        src = run_dir / name
        if not src.is_file():
            continue
        dst = dest_dir / name
        if not _needs_copy(src, dst):
            continue
        copied.append(f"{rel}/{name}")
        if dry_run:
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return copied


AGGREGATE_SUFFIXES = {".csv", ".md", ".json"}
FIGURE_SUFFIXES = {".png", ".pdf", ".svg"}


def copy_aggregate(
    src_dir: str | Path,
    dest_dir: str | Path,
    dry_run: bool = False,
) -> int:
    """Copy ``results/*.csv|md|json`` and ``results/figures/*.png`` into ``dest_dir``."""
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)
    if not src_dir.exists():
        return 0
    copied = 0
    for src in src_dir.rglob("*"):
        if not src.is_file():
            continue
        suffix = src.suffix.lower()
        if suffix not in AGGREGATE_SUFFIXES and suffix not in FIGURE_SUFFIXES:
            continue
        dst = dest_dir / src.relative_to(src_dir)
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        copied += 1
        if dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return copied


def verify_json_files(root: str | Path) -> List[str]:
    """Return the JSON files under ``root`` that cannot be parsed."""
    broken: List[str] = []
    for path in Path(root).rglob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as fh:
                json.load(fh)
        except Exception:
            broken.append(str(path))
    return broken


def backup_summary(root: str | Path) -> Dict[str, Any]:
    """Size / count report for a backup directory."""
    root = Path(root)
    if not root.exists():
        return {"path": str(root), "exists": False, "files": 0, "size_mb": 0.0}
    files = [p for p in root.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    runs = {p.parent for p in files if p.name == "results.json"}
    return {
        "path": str(root),
        "exists": True,
        "files": len(files),
        "runs": len(runs),
        "size_mb": round(total / 2**20, 2),
    }
