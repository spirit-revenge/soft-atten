"""Synthetic data: only for pipeline / CI smoke checks (results are meaningless)."""

from __future__ import annotations

import numpy as np

from .wikitext import DataBundle, pack_blocks


def synthetic_tokens(vocab_size: int, n_tokens: int, seed: int = 0, zipf: bool = True) -> np.ndarray:
    """Random token ids with a Zipf-like frequency profile (mimics text)."""
    rng = np.random.default_rng(seed)
    if zipf:
        probs = 1.0 / np.arange(1, vocab_size + 1, dtype=np.float64) ** 1.05
        probs /= probs.sum()
        ids = rng.choice(vocab_size, size=n_tokens, p=probs)
    else:
        ids = rng.integers(0, vocab_size, size=n_tokens)
    return ids.astype(np.uint16)


def make_synthetic_bundle(
    vocab_size: int = 1024,
    n_tokens: int = 200_000,
    n_eval_tokens: int = 40_000,
    block_size: int = 256,
    seed: int = 0,
) -> DataBundle:
    class _FakeTokenizer:
        def __init__(self, vocab_size: int) -> None:
            self.vocab_size = vocab_size
            self.eos_token_id = vocab_size - 1

        def decode(self, ids) -> str:
            return "".join(f"<{int(i)}>" for i in ids)

        def __call__(self, texts, add_special_tokens=False):
            # deterministic pseudo-tokenisation, only used by the pipeline test
            return {"input_ids": [[ord(ch) % (self.vocab_size - 1) for ch in text] for text in texts]}

    tok = _FakeTokenizer(vocab_size)

    train = pack_blocks(synthetic_tokens(vocab_size, n_tokens, seed), block_size)
    valid = pack_blocks(synthetic_tokens(vocab_size, n_eval_tokens, seed + 1), block_size)
    test = pack_blocks(synthetic_tokens(vocab_size, n_eval_tokens, seed + 2), block_size)
    return DataBundle(
        train_blocks=train,
        valid_blocks=valid,
        test_blocks=test,
        tokenizer=tok,
        vocab_size=vocab_size,
        block_size=block_size,
        meta={"dataset": "synthetic", "tokenizer": "synthetic"},
    )
