"""Numerical tests for the five attention mechanisms.

Reference implementations recompute every formula from scratch (independent of
the module code path) and compare, which validates the projection order, the
causal mask, the normalisation and the gating arithmetic.
"""

from __future__ import annotations

import math

import pytest
import torch

from models.attention import (
    ATTENTION_REGISTRY,
    ATTENTION_TYPES,
    build_attention,
    inverse_softplus,
)

D_MODEL = 32
N_HEADS = 4
SEQ = 16
BATCH = 2
MASK_VALUE = -1.0e4


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make(attention_type: str, **kwargs):
    module = build_attention(
        attention_type,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        max_seq_len=SEQ,
        attn_dropout=0.0,
        mask_value=MASK_VALUE,
        **kwargs,
    )
    module.eval()
    return module


def reference_attention(module, x, tau=None, gate=None, eps=1e-6):
    """Independent re-implementation of all five formulas."""
    batch, seq, _ = x.shape
    d_head = D_MODEL // N_HEADS
    q = module.q_proj(x).view(batch, seq, N_HEADS, d_head).transpose(1, 2)
    k = module.k_proj(x).view(batch, seq, N_HEADS, d_head).transpose(1, 2)
    v = module.v_proj(x).view(batch, seq, N_HEADS, d_head).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_head)
    mask = torch.triu(torch.full((seq, seq), MASK_VALUE), diagonal=1)
    scores = scores + mask

    kind = module.attention_type
    if kind == "softmax":
        weights = torch.softmax(scores, dim=-1)
    elif kind == "sigmoid":
        weights = torch.sigmoid(scores)
    elif kind == "normalized_sigmoid":
        gates = torch.sigmoid(scores)
        weights = gates / (gates.sum(-1, keepdim=True) + eps)
    else:
        tau_t = torch.as_tensor(tau, dtype=scores.dtype)
        tau_t = tau_t.expand(N_HEADS).view(1, N_HEADS, 1, 1)
        gates = torch.sigmoid(scores / tau_t)
        weights = gates / (gates.sum(-1, keepdim=True) + eps)

    out = weights @ v
    if gate is not None:
        out = gate * out
    out = out.transpose(1, 2).reshape(batch, seq, D_MODEL)
    return module.out_proj(out)


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_shapes_and_dtype(attention_type):
    module = make(attention_type)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    out, weights = module(x, need_weights=True)
    assert out.shape == (BATCH, SEQ, D_MODEL)
    assert weights.shape == (BATCH, N_HEADS, SEQ, SEQ)
    assert torch.isfinite(out).all()
    assert torch.isfinite(weights).all()


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_masked_positions_have_exact_zero_weight(attention_type):
    """Future positions must receive weight exactly 0.0 (not just ~0)."""
    module = make(attention_type)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    _, weights = module(x, need_weights=True)
    future = torch.triu(torch.ones(SEQ, SEQ, dtype=torch.bool), diagonal=1)
    assert torch.equal(weights[:, :, future], torch.zeros_like(weights[:, :, future]))
    # and the diagonal must be strictly positive (the query sees itself)
    diagonal = torch.diagonal(weights, dim1=-2, dim2=-1)
    assert (diagonal > 0).all()


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_causality_future_tokens_do_not_leak(attention_type):
    module = make(attention_type)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    x2 = x.clone()
    x2[:, SEQ // 2 :] += 10.0
    out1, _ = module(x)
    out2, _ = module(x2)
    torch.testing.assert_close(
        out1[:, : SEQ // 2], out2[:, : SEQ // 2], atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize(
    "attention_type", ["softmax", "normalized_sigmoid", "temperature_sigmoid", "gated_sigmoid"]
)
def test_normalised_weights_sum_to_one(attention_type):
    module = make(attention_type)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    _, weights = module(x, need_weights=True)
    row_sums = weights.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums), atol=1e-5, rtol=1e-5)


def test_raw_sigmoid_is_not_normalised():
    """Exp 1 must *not* normalise: with ~T/2 keys the row mass is far from 1."""
    module = make("sigmoid")
    x = torch.randn(BATCH, SEQ, D_MODEL)
    _, weights = module(x, need_weights=True)
    row_sums = weights.sum(dim=-1)
    assert float(row_sums.mean()) > 1.5
    assert not torch.allclose(row_sums, torch.ones_like(row_sums), atol=0.1)


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_forward_matches_independent_reference(attention_type):
    module = make(attention_type, temperature=1.7, learnable_temperature=False)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    out, _ = module(x)

    gate = None
    if getattr(module, "gate_w", None) is not None:
        batch, seq, _ = x.shape
        d_head = D_MODEL // N_HEADS
        q = module.q_proj(x).view(batch, seq, N_HEADS, d_head).transpose(1, 2)
        gate = torch.sigmoid(
            torch.einsum("bhtd,hd->bht", q, module.gate_w) + module.gate_b.view(1, -1, 1)
        ).unsqueeze(-1)

    expected = reference_attention(module, x, tau=1.7, gate=gate)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_gated_reference_matches_and_gate_is_multiplicative():
    module = make("gated_sigmoid", temperature=1.0, learnable_temperature=True)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    out, _ = module(x)

    batch, seq, _ = x.shape
    d_head = D_MODEL // N_HEADS
    q = module.q_proj(x).view(batch, seq, N_HEADS, d_head).transpose(1, 2)
    gate = torch.sigmoid(
        torch.einsum("bhtd,hd->bht", q, module.gate_w) + module.gate_b.view(1, -1, 1)
    ).unsqueeze(-1)
    assert gate.shape == (BATCH, N_HEADS, SEQ, 1)
    assert ((gate > 0) & (gate < 1)).all()

    expected = reference_attention(module, x, tau=module.temperatures(), gate=gate)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    # disabling the gate (R = 1) must reduce to plain temperature sigmoid
    with torch.no_grad():
        module.gate_w.zero_()
        module.gate_b.fill_(50.0)  # sigmoid(50) = 1
    out_open, _ = module(x)
    plain = make("temperature_sigmoid", temperature=1.0, learnable_temperature=False)
    plain.load_state_dict(
        {
            key: value
            for key, value in module.state_dict().items()
            if not key.startswith("gate")
        },
        strict=False,
    )
    out_plain, _ = plain(x)
    torch.testing.assert_close(out_open, out_plain, atol=1e-4, rtol=1e-4)


def test_temperature_scaling_softens_attention():
    """Larger tau -> smoother distribution -> higher entropy (for fixed inputs)."""
    torch.manual_seed(1)
    module = make("temperature_sigmoid", learnable_temperature=False, temperature=0.05)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    _, strict = module(x, need_weights=True)
    with torch.no_grad():
        module.fixed_tau.fill_(5.0)
    _, soft = module(x, need_weights=True)

    def entropy(w):
        p = w / w.sum(-1, keepdim=True)
        p = p.clamp_min(1e-12)
        return float((-(p * p.log()).sum(-1)).mean())

    assert entropy(soft) > entropy(strict)


def test_learnable_temperature_is_positive_and_initialised_to_one():
    module = make("temperature_sigmoid", learnable_temperature=True, temperature=1.0)
    tau = module.temperatures()
    assert tau.shape == (N_HEADS,)
    torch.testing.assert_close(tau, torch.ones(N_HEADS), atol=1e-5, rtol=1e-5)
    assert (tau > 0).all()
    # inverse_softplus round-trip
    x = inverse_softplus(1.0)
    assert abs(math.log1p(math.exp(x)) - 1.0) < 1e-6  # softplus(x) == 1.0


def test_learnable_temperature_receives_gradient():
    module = make("temperature_sigmoid", learnable_temperature=True)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    out, _ = module(x)
    out.pow(2).mean().backward()
    assert module.raw_tau.grad is not None
    assert torch.isfinite(module.raw_tau.grad).all()
    assert module.raw_tau.grad.abs().sum() > 0


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_all_parameters_receive_finite_gradients(attention_type):
    module = make(attention_type, temperature=1.0, learnable_temperature=True)
    x = torch.randn(BATCH, SEQ, D_MODEL)
    out, _ = module(x)
    out.pow(2).mean().backward()
    for name, param in module.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has a non-finite gradient"


def test_parameter_counts_differ_only_by_temperature_and_gate():
    base_params = None
    for attention_type in ATTENTION_TYPES:
        module = make(attention_type, learnable_temperature=True)
        extra = sum(
            p.numel() for name, p in module.named_parameters() if "gate" in name or "tau" in name
        )
        trunk = sum(
            p.numel()
            for name, p in module.named_parameters()
            if "gate" not in name and "tau" not in name
        )
        if base_params is None:
            base_params = trunk
            assert extra == 0
        else:
            assert trunk == base_params, f"{attention_type} trunk differs"
    # gated variant adds d_head x n_heads gate weights + n_heads bias
    gated = make("gated_sigmoid")
    assert gated.gate_w.numel() == N_HEADS * (D_MODEL // N_HEADS)
    assert gated.gate_b.numel() == N_HEADS


@pytest.mark.parametrize("attention_type", ATTENTION_TYPES)
def test_no_nan_with_large_inputs(attention_type):
    module = make(attention_type, temperature=0.5, learnable_temperature=False)
    x = torch.randn(BATCH, SEQ, D_MODEL) * 50.0
    out, weights = module(x, need_weights=True)
    assert torch.isfinite(out).all()
    assert torch.isfinite(weights).all()


def test_sequence_longer_than_max_seq_len_raises():
    module = make("softmax")
    with pytest.raises(ValueError):
        module(torch.randn(1, SEQ + 1, D_MODEL))


def test_unknown_attention_type_raises():
    with pytest.raises(ValueError):
        build_attention("relu", d_model=D_MODEL, n_heads=N_HEADS, max_seq_len=SEQ)
    assert set(ATTENTION_REGISTRY) == set(ATTENTION_TYPES)
