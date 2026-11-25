"""Autograd + efficiency-benchmark tests.

These tests run on CPU and are deliberately tiny, but they execute the *same*
code path as the CUDA benchmark -- including a real ``loss.backward()`` inside
``measure_peak_memory``.  That is what makes a ``@torch.no_grad()`` regression
fail here instead of only on a GPU runtime.
"""

from __future__ import annotations

import pytest
import torch

from evaluation.efficiency import (
    benchmark_backward,
    benchmark_efficiency,
    benchmark_forward,
    measure_peak_memory,
)
from models import TransformerLM
from models.attention import ATTENTION_TYPES

VOCAB = 64
CPU = torch.device("cpu")


def tiny_model(attention: str = "softmax") -> TransformerLM:
    torch.manual_seed(0)
    return TransformerLM(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        attention_dropout=0.0,
        emb_dropout=0.0,
        attention_type=attention,
    )


def batch(batch_size: int = 2, seq_len: int = 16):
    x = torch.randint(0, VOCAB, (batch_size, seq_len))
    return x, x.clone()


# --------------------------------------------------------------------------- #
# the minimal forward / loss / backward test requested by the bug report
# --------------------------------------------------------------------------- #
def test_forward_loss_backward_minimal():
    model = tiny_model()
    x, y = batch()

    with torch.enable_grad():  # exactly what the benchmark now does
        logits, loss, _ = model(x, y)

    assert logits.shape == (2, 16, VOCAB)
    assert torch.isfinite(loss)
    assert loss.requires_grad is True
    assert loss.grad_fn is not None

    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    for grad in grads:
        assert torch.isfinite(grad).all()


def test_backward_fails_inside_no_grad_which_is_the_original_bug():
    """Guard against somebody re-adding @torch.no_grad() to a backward path."""
    model = tiny_model()
    x, y = batch()
    with torch.no_grad():
        _, loss, _ = model(x, y)
    assert loss.requires_grad is False
    with pytest.raises(RuntimeError):
        loss.backward()


# --------------------------------------------------------------------------- #
# peak-memory probe
# --------------------------------------------------------------------------- #
def test_measure_peak_memory_runs_backward_and_restores_state():
    model = tiny_model()
    model.train()
    x, y = batch()

    peak = measure_peak_memory(model, x, y, CPU, torch.float32, False)

    assert peak == 0.0  # no CUDA device in CI
    assert model.training is True, "train/eval mode was not restored"
    assert all(p.grad is None for p in model.parameters()), "gradients leaked"

    # the model is still differentiable afterwards
    with torch.enable_grad():
        _, loss, _ = model(x, y)
    assert loss.requires_grad
    loss.backward()


def test_measure_peak_memory_rejects_detached_loss():
    class DetachedLossModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, targets=None, need_attn=False):
            logits = torch.zeros(*x.shape, 4) + self.p
            return logits, torch.tensor(1.0), None  # no graph -> no grad_fn

    with pytest.raises(RuntimeError, match="does not require grad"):
        measure_peak_memory(
            DetachedLossModel(), *batch(), CPU, torch.float32, False
        )


def test_measure_peak_memory_rejects_frozen_model():
    model = tiny_model()
    for param in model.parameters():
        param.requires_grad_(False)
    with pytest.raises(RuntimeError, match="requires_grad=True"):
        measure_peak_memory(model, *batch(), CPU, torch.float32, False)


def test_measure_peak_memory_rejects_missing_loss():
    class NoLossModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, targets=None, need_attn=False):
            return torch.zeros(*x.shape, 4) + self.p, None, None

    with pytest.raises(RuntimeError, match="no loss"):
        measure_peak_memory(NoLossModel(), *batch(), CPU, torch.float32, False)


# --------------------------------------------------------------------------- #
# latency benchmarks
# --------------------------------------------------------------------------- #
def test_forward_and_backward_benchmarks_are_positive():
    model = tiny_model()
    x, y = batch()
    fwd_ms = benchmark_forward(model, x, CPU, torch.float32, False, warmup=1, iters=2)
    fwd_bwd_ms = benchmark_backward(model, x, y, CPU, torch.float32, False, warmup=1, iters=2)
    assert fwd_ms > 0.0
    assert fwd_bwd_ms > 0.0
    assert fwd_bwd_ms >= fwd_ms * 0.5  # sanity: backward is not free
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("attention", ATTENTION_TYPES)
def test_benchmark_efficiency_runs_for_every_mechanism(attention):
    model = tiny_model(attention)
    model.eval()

    result = benchmark_efficiency(
        model,
        CPU,
        block_size=16,
        batch_size=2,
        vocab_size=VOCAB,
        amp_dtype=torch.float32,
        use_amp=False,
        warmup=1,
        iters=2,
    )

    for key in (
        "forward_ms",
        "forward_backward_ms",
        "backward_ms",
        "tokens_per_sec",
        "peak_memory_mb",
        "batch_size",
        "block_size",
    ):
        assert key in result, key
    assert result["forward_ms"] > 0
    assert result["forward_backward_ms"] > 0
    assert result["backward_ms"] >= 0
    assert result["tokens_per_sec"] > 0
    assert result["peak_memory_mb"] == 0.0
    assert result["batch_size"] == 2 and result["block_size"] == 16
    assert model.training is False, "eval mode was not restored"
