"""Tests for the decoder-only Transformer."""

from __future__ import annotations

import pytest
import torch

from models import TransformerLM, count_parameters

VOCAB = 128


def tiny_model(**kwargs):
    defaults = dict(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        attention_dropout=0.0,
        emb_dropout=0.0,
    )
    defaults.update(kwargs)
    return TransformerLM(**defaults)


@pytest.mark.parametrize(
    "attention_type",
    ["softmax", "sigmoid", "normalized_sigmoid", "temperature_sigmoid", "gated_sigmoid"],
)
def test_forward_backward(attention_type):
    torch.manual_seed(0)
    model = tiny_model(attention_type=attention_type)
    idx = torch.randint(0, VOCAB, (2, 16))
    logits, loss, maps = model(idx, idx, need_attn=True)
    assert logits.shape == (2, 16, VOCAB)
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert len(maps) == 2 and maps[0].shape == (2, 4, 16, 16)
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_weight_tying_and_param_count():
    model = tiny_model(tie_embeddings=True)
    assert model.lm_head.weight is model.tok_emb.weight
    total = count_parameters(model, trainable_only=False)
    assert total == model.num_parameters(non_embedding=False)
    non_emb = model.num_parameters()
    assert non_emb < total
    assert non_emb > 0
    # learned positional table is excluded from the non-embedding count
    assert total - non_emb == VOCAB * 32 + 16 * 32


def test_loss_matches_manual_cross_entropy():
    torch.manual_seed(0)
    model = tiny_model()
    idx = torch.randint(0, VOCAB, (3, 16))
    logits, loss, _ = model(idx, idx)
    manual = torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), idx.reshape(-1)
    )
    torch.testing.assert_close(loss, manual)


def test_positional_encoding_variants():
    idx = torch.randint(0, VOCAB, (1, 8))
    for kind in ("learned", "sinusoidal"):
        model = tiny_model(pos_emb=kind)
        logits, _, _ = model(idx)
        assert torch.isfinite(logits).all()
    with pytest.raises(ValueError):
        tiny_model(pos_emb="rotary")


def test_sequence_too_long_raises():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.randint(0, VOCAB, (1, 17)))


def test_generate_shapes():
    model = tiny_model()
    prompt = torch.randint(0, VOCAB, (2, 4))
    out = model.generate(prompt, max_new_tokens=6)
    assert out.shape == (2, 10)
    assert (out < VOCAB).all()


def test_num_parameters_by_mechanism():
    plain = tiny_model(attention_type="softmax")
    gated = tiny_model(attention_type="gated_sigmoid")
    plain_counts = plain.num_parameters_by_mechanism()
    gated_counts = gated.num_parameters_by_mechanism()
    assert plain_counts["temperature"] == 0 and plain_counts["gate"] == 0
    assert gated_counts["temperature"] == 2 * 4  # n_layers * n_heads
    assert gated_counts["gate"] == 2 * (4 * 8 + 4)  # n_layers * (H*d_head + H)
