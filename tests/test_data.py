"""Tests for tokenisation, packing and batching."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from data.batching import BlockBatcher
from data.wikitext import pack_blocks, tokenize_texts


class FakeTokenizer:
    """Character-code tokenizer with a tiny vocab (no HF download needed)."""

    eos_token_id = 9
    vocab_size = 16

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[ord(ch) % 9 for ch in text] for text in texts]}


def test_tokenize_appends_eos_per_document():
    tokenizer = FakeTokenizer()
    texts = ["abc", "de", ""]
    ids = tokenize_texts(tokenizer, texts, add_eos=True)
    assert ids.dtype == np.uint16
    assert len(ids) == 3 + 1 + 2 + 1  # 'abc'+eos, 'de'+eos, '' -> nothing
    assert ids[3] == 9 and ids[-1] == 9


def test_tokenize_stops_at_max_tokens():
    tokenizer = FakeTokenizer()
    texts = ["abcdefghij"] * 100  # 10 ids + eos each
    ids = tokenize_texts(tokenizer, texts, add_eos=True, max_tokens=105)
    assert len(ids) == 105
    assert ids.dtype == np.uint16


def test_pack_blocks_shapes_and_continuity():
    tokens = np.arange(1000, dtype=np.uint16)
    blocks = pack_blocks(tokens, 16)
    assert blocks.shape == (62, 17)  # (1000-1)//16 = 62
    # consecutive blocks overlap by exactly one token (no gaps, no duplicates)
    for i in range(blocks.shape[0] - 1):
        assert blocks[i, -1] == blocks[i + 1, 0]
    # the non-overlapping parts (block[:-1]) tile the stream exactly once
    covered = blocks.shape[0] * 16 + 1
    flattened = np.concatenate([blocks[:, :-1].reshape(-1), blocks[-1, -1:]])
    assert flattened.shape[0] == covered
    assert np.array_equal(flattened, tokens[:covered])


def test_pack_blocks_drops_tail_without_padding():
    tokens = np.arange(101, dtype=np.uint16)
    blocks = pack_blocks(tokens, 10)
    assert blocks.shape == (10, 11)
    # the last 10 tokens (91..100) are kept; nothing is padded to a fake id
    assert blocks[-1, -1] == 100


def test_pack_blocks_rejects_tiny_input():
    with pytest.raises(ValueError):
        pack_blocks(np.arange(5, dtype=np.uint16), 16)


def test_batcher_shift_and_lengths():
    tokens = np.arange(500, dtype=np.uint16)
    blocks = pack_blocks(tokens, 8)
    batcher = BlockBatcher(blocks, batch_size=4, shuffle=False, drop_last=True)
    assert len(batcher) == blocks.shape[0] // 4
    x, y = next(iter(batcher))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # y is the one-token-shifted x ...
    assert torch.equal(y[:, :-1], x[:, 1:])
    # ... and the last target continues into the next block (no gap at borders)
    for row in range(3):
        assert int(y[row, -1]) == int(x[row + 1, 0])
        assert int(y[row, -1]) == int(x[row, -1]) + 1

    eval_batcher = BlockBatcher(blocks, batch_size=4, shuffle=False, drop_last=False)
    seen = sum(x.shape[0] for x, _ in eval_batcher)
    assert seen == blocks.shape[0]


def test_batcher_epoch_shuffle_is_deterministic_and_permuted():
    blocks = pack_blocks(np.arange(2000, dtype=np.uint16), 8)

    def epoch_batches(batcher, epoch):
        batcher.set_epoch(epoch)
        return [x.clone() for x, _ in batcher]

    first = epoch_batches(BlockBatcher(blocks, 4, shuffle=True, seed=7), 0)
    again = epoch_batches(BlockBatcher(blocks, 4, shuffle=True, seed=7), 0)
    second = epoch_batches(BlockBatcher(blocks, 4, shuffle=True, seed=7), 1)

    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not all(torch.equal(a, b) for a, b in zip(first, second))

    # one pass covers every block exactly once (drop_last=False keeps the tail)
    exhaustive = BlockBatcher(blocks, 4, shuffle=True, seed=7, drop_last=False)
    exhaustive.set_epoch(0)
    stacked = torch.cat([x for x, _ in exhaustive], dim=0)
    unique = torch.unique(stacked[:, 0])
    assert unique.numel() == blocks.shape[0]


def test_batcher_rejects_bad_input():
    with pytest.raises(ValueError):
        BlockBatcher(np.zeros(10, dtype=np.uint16), 2)
