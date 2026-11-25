"""Tests for loss aggregation, attention statistics and convergence reporting."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from data.batching import BlockBatcher
from data.wikitext import pack_blocks
from evaluation.attention_stats import collect_attention_stats
from evaluation.evaluate_run import convergence_point
from evaluation.metrics import evaluate_loss, perplexity
from evaluation.stability import stability_summary
from models import TransformerLM


class ConstantModel(torch.nn.Module):
    """Predicts a uniform distribution -> loss must be exactly log(vocab)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, targets=None, need_attn=False):
        logits = torch.zeros(*x.shape, self.vocab_size, device=x.device) + self.dummy * 0
        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, self.vocab_size), targets.reshape(-1)
            )
        return logits, loss, None


@pytest.fixture()
def blocks():
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 64, size=2000).astype(np.uint16)
    return pack_blocks(tokens, 16)


def test_perplexity_guards():
    assert perplexity(0.0) == pytest.approx(1.0)
    assert perplexity(math.log(64)) == pytest.approx(64.0)
    assert perplexity(float("nan")) == float("inf")


def test_evaluate_loss_uniform_model(blocks):
    model = ConstantModel(64)
    batcher = BlockBatcher(blocks, 8, shuffle=False, drop_last=False)
    result = evaluate_loss(model, batcher, torch.device("cpu"))
    assert result["loss"] == pytest.approx(math.log(64), rel=1e-5)
    assert result["ppl"] == pytest.approx(64.0, rel=1e-5)
    assert result["n_tokens"] == blocks.shape[0] * 16


def test_evaluate_loss_respects_max_batches(blocks):
    model = ConstantModel(64)
    batcher = BlockBatcher(blocks, 8, shuffle=False, drop_last=False)
    full = evaluate_loss(model, batcher, torch.device("cpu"))
    partial = evaluate_loss(model, batcher, torch.device("cpu"), max_batches=2)
    assert partial["n_batches"] == 2
    assert partial["n_tokens"] == 2 * 8 * 16
    assert partial["n_tokens"] < full["n_tokens"]


def test_evaluate_loss_restores_training_mode(blocks):
    tiny = TransformerLM(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )
    tiny.train()
    evaluate_loss(tiny, BlockBatcher(blocks, 8, drop_last=False), torch.device("cpu"))
    assert tiny.training is True


def test_attention_statistics_are_well_formed(blocks):
    model = TransformerLM(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        attention_type="normalized_sigmoid",
    ).eval()
    batcher = BlockBatcher(blocks, 4, shuffle=False, drop_last=False)
    stats = collect_attention_stats(
        model, batcher, torch.device("cpu"), max_batches=2, keep_heatmaps=True
    )
    assert 0.0 <= stats["entropy"] <= math.log(16) + 1e-6
    assert 0.0 <= stats["entropy_frac"] <= 1.0
    assert stats["row_mass"] == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= stats["sparsity"] <= 1.0
    assert 0.0 <= stats["top1_mass"] <= 1.0
    assert -1.0 <= stats["head_diversity"] <= 1.0
    assert stats["weight_mean"] > 0
    assert set(stats["per_layer"]) == {0, 1}
    assert stats["heatmaps"].shape == (2, 4, 16, 16)
    assert len(stats["tokens"]) == 16


def test_raw_sigmoid_row_mass_is_not_one(blocks):
    model = TransformerLM(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        attention_type="sigmoid",
    ).eval()
    batcher = BlockBatcher(blocks, 4, drop_last=False)
    stats = collect_attention_stats(
        model, batcher, torch.device("cpu"), max_batches=1, keep_heatmaps=False
    )
    assert stats["row_mass"] > 1.5


def test_stability_summary(tmp_path):
    metrics = tmp_path / "metrics.csv"
    metrics.write_text(
        "global_step,epoch,phase,loss,lr,grad_norm,tokens_per_sec,elapsed_s,peak_mem_mb\n"
        "10,0,train,4.0,3e-4,2.0,100,1.0,0\n"
        "20,0,train,4.2,3e-4,1.5,100,2.0,0\n"
        "30,0,train,3.9,3e-4,1.0,100,3.0,0\n"
        "40,1,valid,3.5,3e-4,,0,4.0,0\n",
        encoding="utf-8",
    )
    stats = stability_summary(metrics)
    assert stats["n_train_logs"] == 3
    assert stats["train_loss_mean"] == pytest.approx(4.0333, rel=1e-3)
    assert stats["train_loss_std"] == pytest.approx(0.15275, rel=1e-2)
    assert stats["train_loss_max_jump"] == pytest.approx(0.3, rel=1e-6)
    assert stats["grad_norm_max"] == pytest.approx(2.0)
    assert stats["grad_norm_p95"] <= 2.0
    assert stability_summary(tmp_path / "missing.csv") == {}


def test_convergence_point():
    history = [
        {"epoch": 1, "global_step": 100, "val_loss": 5.0},
        {"epoch": 2, "global_step": 200, "val_loss": 4.0},
        {"epoch": 3, "global_step": 300, "val_loss": 3.5},
        {"epoch": 4, "global_step": 400, "val_loss": 3.6},
    ]
    assert convergence_point(history, tolerance=0.01) == {"epoch": 3, "global_step": 300}
    assert convergence_point([]) == {"epoch": None, "global_step": None}
