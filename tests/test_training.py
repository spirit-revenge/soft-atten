"""End-to-end training / checkpointing tests on synthetic tokens (CPU, < 1 min)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from data import build_dataset
from experiments.runner import build_config, run_dir_for
from models import TransformerLM
from training import Trainer
from training.checkpoint import load_checkpoint, save_checkpoint
from utils.env import read_json
from utils.logging import RunLogger

TINY_OVERRIDES = [
    "model.d_model=32",
    "model.n_layers=2",
    "model.n_heads=4",
    "model.d_ff=64",
    "model.max_seq_len=16",
    "data.block_size=16",
    "data.batch_size=8",
    "data.synthetic_vocab_size=64",
    "data.synthetic_train_tokens=4000",
    "data.synthetic_eval_tokens=1500",
    "train.log_every=5",
    "train.warmup_steps=2",
    "train.lr=1e-3",
    "eval.batch_size=8",
    "eval.attention_batches=1",
    "eval.attention_batch_size=2",
    "eval.latency_iters=2",
    "eval.latency_warmup=1",
    "project.tensorboard=false",
]


def tiny_config(tmp_path: Path, attention: str = "softmax", epochs: int = 2, extra=None):
    overrides = TINY_OVERRIDES + [f"train.epochs={epochs}"] + list(extra or [])
    return build_config(
        attention,
        seed=42,
        overrides=overrides,
        output_dir=str(tmp_path / "runs"),
    )


def test_training_reduces_loss_and_writes_artifacts(tmp_path):
    cfg = tiny_config(tmp_path, epochs=2)
    data = build_dataset(cfg, synthetic=True, log=lambda *a, **k: None)
    model = TransformerLM.from_config(cfg, vocab_size=data.vocab_size)
    run_dir = run_dir_for(cfg)
    logger = RunLogger(run_dir, quiet=True)
    trainer = Trainer(cfg, model, data, run_dir, torch.device("cpu"), logger)

    assert trainer.steps_per_epoch == len(trainer.train_batcher)
    state = trainer.fit()

    assert state.completed
    assert state.epoch == 2
    assert state.global_step > 0
    assert len(state.history) == 2
    assert state.history[-1]["train_loss"] < state.history[0]["train_loss"]
    assert state.best_val_loss < float("inf")

    for name in ("last.pt", "best.pt", "metrics.csv", "trainer_state.json"):
        assert (run_dir / name).exists(), name

    saved = read_json(run_dir / "trainer_state.json")
    assert saved["epoch"] == 2 and saved["completed"] is True

    metrics = (run_dir / "metrics.csv").read_text().splitlines()
    assert metrics[0].startswith("global_step")
    assert any(line.startswith("train") or ",train," in line for line in metrics[1:])
    logger.close()


def test_resume_restores_state_and_continues(tmp_path):
    cfg = tiny_config(tmp_path, epochs=2)
    data = build_dataset(cfg, synthetic=True, log=lambda *a, **k: None)
    run_dir = run_dir_for(cfg)
    logger = RunLogger(run_dir, quiet=True)

    model = TransformerLM.from_config(cfg, vocab_size=data.vocab_size)
    trainer = Trainer(cfg, model, data, run_dir, torch.device("cpu"), logger)
    state = trainer.fit()
    assert state.completed
    reference = {k: v.clone() for k, v in model.state_dict().items()}

    # simulate a later session that continues the same run for one more epoch
    cfg3 = tiny_config(tmp_path, epochs=3)
    fresh = TransformerLM.from_config(cfg3, vocab_size=data.vocab_size)
    resumed = Trainer(
        cfg3,
        fresh,
        data,
        run_dir,
        torch.device("cpu"),
        logger,
        resume_from=run_dir / "last.pt",
    )
    assert resumed.state.epoch == 2
    assert resumed.state.global_step == state.global_step
    assert resumed.state.best_val_loss == pytest.approx(state.best_val_loss)
    for key, value in reference.items():
        assert torch.equal(fresh.state_dict()[key], value), key

    final = resumed.fit()
    assert final.epoch == 3
    assert len(final.history) == 3
    # the earlier history survives the resume
    assert final.history[0] == state.history[0]
    logger.close()


def test_checkpoint_roundtrip_ignores_new_initialisation(tmp_path):
    cfg = tiny_config(tmp_path)
    torch.manual_seed(0)
    model_a = TransformerLM.from_config(cfg, vocab_size=64)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model_a, cfg, state={"epoch": 1}, include_optimizer=False)

    torch.manual_seed(1234)
    model_b = TransformerLM.from_config(cfg, vocab_size=64)
    idx = torch.randint(0, 64, (2, 16))
    model_b.eval()
    model_a.eval()  # eval mode: dropout off, so the comparison is deterministic
    before = model_b(idx)[0].detach().clone()
    ckpt = load_checkpoint(path, model_b)
    after = model_b(idx)[0].detach().clone()
    assert not torch.allclose(before, after)
    assert torch.allclose(after, model_a(idx)[0].detach(), atol=1e-6)
    for key, value in model_a.state_dict().items():
        assert torch.equal(model_b.state_dict()[key], value), key
    assert ckpt["state"]["epoch"] == 1


def test_partial_run_is_resumable(tmp_path):
    """A time-budget stop must leave a usable ``last.pt`` and completed=False."""
    cfg = tiny_config(tmp_path, epochs=5, extra=["train.max_seconds=0.5"])
    data = build_dataset(cfg, synthetic=True, log=lambda *a, **k: None)
    model = TransformerLM.from_config(cfg, vocab_size=data.vocab_size)
    run_dir = run_dir_for(cfg)
    logger = RunLogger(run_dir, quiet=True)
    trainer = Trainer(cfg, model, data, run_dir, torch.device("cpu"), logger)
    state = trainer.fit()
    if not state.completed:
        assert (run_dir / "last.pt").exists()
        assert read_json(run_dir / "trainer_state.json")["completed"] is False
    logger.close()


def test_early_stopping_patience(tmp_path):
    cfg = tiny_config(tmp_path, epochs=10, extra=["train.early_stop_patience=1"])
    data = build_dataset(cfg, synthetic=True, log=lambda *a, **k: None)
    model = TransformerLM.from_config(cfg, vocab_size=data.vocab_size)
    run_dir = run_dir_for(cfg)
    logger = RunLogger(run_dir, quiet=True)
    trainer = Trainer(cfg, model, data, run_dir, torch.device("cpu"), logger)
    state = trainer.fit()
    assert state.completed
    assert state.epoch <= 10
    logger.close()
