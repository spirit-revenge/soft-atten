"""Tests for the incremental artefact backup."""

from __future__ import annotations

import json

import pytest

from utils.backup import ARTIFACTS, backup_run, backup_summary, verify_json_files


def make_run(root):
    run = root / "runs" / "softmax" / "seed42"
    run.mkdir(parents=True)
    (run / "results.json").write_text(json.dumps({"attention": "softmax"}), encoding="utf-8")
    (run / "metrics.csv").write_text("global_step,loss\n1,4.0\n", encoding="utf-8")
    (run / "last.pt").write_bytes(b"\0" * 32)
    return run


def test_backup_copies_small_artifacts_only(tmp_path):
    runs_root = tmp_path / "runs"
    run = make_run(tmp_path)
    dest = tmp_path / "backup"

    copied = backup_run(run, dest, runs_root=runs_root)
    assert sorted(copied) == ["softmax/seed42/metrics.csv", "softmax/seed42/results.json"]
    assert (dest / "softmax/seed42/results.json").exists()
    assert not (dest / "softmax/seed42/last.pt").exists()
    assert "last.pt" not in ARTIFACTS


def test_backup_is_incremental(tmp_path):
    runs_root = tmp_path / "runs"
    run = make_run(tmp_path)
    dest = tmp_path / "backup"

    assert backup_run(run, dest, runs_root=runs_root)
    assert backup_run(run, dest, runs_root=runs_root) == []  # nothing changed

    (run / "metrics.csv").write_text("global_step,loss\n1,4.0\n2,3.9\n", encoding="utf-8")
    copied = backup_run(run, dest, runs_root=runs_root)
    assert copied == ["softmax/seed42/metrics.csv"]


def test_backup_can_include_checkpoints(tmp_path):
    runs_root = tmp_path / "runs"
    run = make_run(tmp_path)
    dest = tmp_path / "backup"
    copied = backup_run(run, dest, runs_root=runs_root, include_checkpoints=True)
    assert "softmax/seed42/last.pt" in copied
    assert (dest / "softmax/seed42/last.pt").read_bytes() == b"\0" * 32


def test_backup_without_runs_root_keeps_exp_name(tmp_path):
    run = make_run(tmp_path)
    dest = tmp_path / "backup"
    copied = backup_run(run, dest)
    assert "softmax/seed42/results.json" in copied
    assert (dest / "softmax" / "seed42" / "results.json").exists()


def test_dry_run_writes_nothing(tmp_path):
    runs_root = tmp_path / "runs"
    run = make_run(tmp_path)
    dest = tmp_path / "backup"
    copied = backup_run(run, dest, runs_root=runs_root, dry_run=True)
    assert copied
    assert not dest.exists()


def test_summary_and_verify(tmp_path):
    runs_root = tmp_path / "runs"
    run = make_run(tmp_path)
    dest = tmp_path / "backup"
    backup_run(run, dest, runs_root=runs_root)

    summary = backup_summary(dest)
    assert summary["runs"] == 1 and summary["files"] == 2
    assert summary["size_mb"] >= 0
    assert verify_json_files(dest) == []

    (dest / "softmax/seed42/broken.json").write_text("{not json", encoding="utf-8")
    assert verify_json_files(dest) == [str(dest / "softmax/seed42/broken.json")]
