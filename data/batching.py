"""Deterministic block batching (one pass = one shuffled epoch)."""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import torch


class BlockBatcher:
    """Iterate packed blocks ``[n, block_size + 1]`` in batches.

    * ``shuffle=True`` -> new permutation per ``set_epoch`` (training).
    * ``shuffle=False`` -> fixed order (validation / test).
    * ``drop_last`` -> skip a short tail batch (training) or keep it (eval).
    """

    def __init__(
        self,
        blocks: np.ndarray,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if blocks.ndim != 2:
            raise ValueError(f"blocks must be 2-D [n, T+1], got {blocks.shape}")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.blocks = np.ascontiguousarray(blocks)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.block_size = int(blocks.shape[1] - 1)
        self._epoch = 0

    # ------------------------------------------------------------------ #
    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    @property
    def n_blocks(self) -> int:
        return int(self.blocks.shape[0])

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_blocks // self.batch_size
        return (self.n_blocks + self.batch_size - 1) // self.batch_size

    # ------------------------------------------------------------------ #
    def _order(self) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n_blocks)
        rng = np.random.default_rng(self.seed + 1_000_003 * self._epoch)
        return rng.permutation(self.n_blocks)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        order = self._order()
        for start in range(0, self.n_blocks, self.batch_size):
            idx = order[start : start + self.batch_size]
            if len(idx) < self.batch_size and self.drop_last:
                break
            chunk = self.blocks[idx]  # [b, T+1]
            x = torch.as_tensor(chunk[:, :-1], dtype=torch.long)
            y = torch.as_tensor(chunk[:, 1:], dtype=torch.long)
            yield x, y

    # ------------------------------------------------------------------ #
    def sample_batch(self, device: Optional[torch.device] = None, seed: int = 0):
        """One fixed batch (used for latency / memory benchmarks)."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.n_blocks, size=self.batch_size, replace=self.n_blocks < self.batch_size)
        chunk = self.blocks[idx]
        x = torch.as_tensor(chunk[:, :-1], dtype=torch.long)
        y = torch.as_tensor(chunk[:, 1:], dtype=torch.long)
        if device is not None:
            x, y = x.to(device), y.to(device)
        return x, y
