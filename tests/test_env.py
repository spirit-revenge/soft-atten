"""Runtime detection and persistence warnings (Colab / Aliyun PAI-DSW / local)."""

from __future__ import annotations

import os

import utils.env as env


def test_local_runtime_never_warns(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "is_colab", lambda: False)
    monkeypatch.setattr(env, "is_dsw", lambda: False)
    assert env.cloud_runtime() == "local"
    assert env.persistent_roots() == ()
    assert env.is_persistent_path(tmp_path / "runs") is True
    assert env.persistence_warning(tmp_path / "runs") is None
    assert env.persistent_workdir(tmp_path) == tmp_path


def test_dsw_workspace_is_persistent_and_outside_warns(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(env, "is_colab", lambda: False)
    monkeypatch.setenv("DSW_REGION", "cn-hangzhou")
    monkeypatch.setattr(env, "DSW_WORKSPACES", (workspace,))

    assert env.is_dsw() is True
    assert env.cloud_runtime() == "pai-dsw"
    assert env.dsw_workspace() == workspace
    assert env.persistent_workdir(tmp_path) == workspace

    runs = workspace / "sigmoid-atten" / "runs"
    runs.mkdir(parents=True)
    assert env.is_persistent_path(runs) is True
    assert env.persistence_warning(runs) is None

    outside = tmp_path / "ephemeral" / "runs"
    outside.mkdir(parents=True)
    assert env.is_persistent_path(outside) is False
    warning = env.persistence_warning(outside)
    assert warning is not None and "persistent DSW workspace" in warning


def test_colab_only_drive_is_persistent(monkeypatch, tmp_path):
    drive = tmp_path / "drive"
    (drive / "MyDrive").mkdir(parents=True)
    monkeypatch.setattr(env, "is_colab", lambda: True)
    monkeypatch.setattr(env, "is_dsw", lambda: False)
    monkeypatch.setattr(env, "COLAB_DRIVE", drive)
    monkeypatch.setattr(env, "drive_mounted", lambda: True)

    assert env.cloud_runtime() == "colab"
    assert env.is_persistent_path(drive / "MyDrive" / "runs") is True
    assert env.is_persistent_path(tmp_path / "runs") is False
    warning = env.persistence_warning(tmp_path / "runs")
    assert warning is not None and "ephemeral" in warning


def test_hf_mirror_is_used_on_dsw(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("SIGMOID_ATTEN_HF_ENDPOINT", raising=False)
    monkeypatch.setattr(env, "is_dsw", lambda: True)
    assert env.configure_hf_mirror() == env.DEFAULT_HF_MIRROR
    assert os.environ["HF_ENDPOINT"] == env.DEFAULT_HF_MIRROR
    # an explicit endpoint always wins and is normalised
    assert env.configure_hf_mirror("https://mirror.example/") == "https://mirror.example"
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


def test_hf_mirror_is_opt_in_locally(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("SIGMOID_ATTEN_HF_ENDPOINT", raising=False)
    monkeypatch.setattr(env, "is_dsw", lambda: False)
    assert env.configure_hf_mirror() is None
    monkeypatch.setenv("SIGMOID_ATTEN_HF_ENDPOINT", "https://hf-mirror.com/")
    assert env.configure_hf_mirror() == "https://hf-mirror.com"
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


def test_hf_home_is_persistent_on_dsw(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(env, "is_dsw", lambda: True)
    assert env.configure_hf_home(tmp_path) == str(tmp_path / "cache" / "hf")
    assert (tmp_path / "cache" / "hf").is_dir()
    # an explicit HF_HOME always wins
    assert env.configure_hf_home(tmp_path / "other") == str(tmp_path / "cache" / "hf")
    monkeypatch.delenv("HF_HOME", raising=False)


def test_hf_home_is_untouched_locally(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(env, "is_dsw", lambda: False)
    assert env.configure_hf_home(tmp_path) is None
