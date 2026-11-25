"""WikiText loading, tokenisation and fixed-length sequence packing.

Design
------
* Each split is tokenised independently (GPT-2 BPE) into a flat ``uint16``
  token-id array, with an ``<|endoftext|>`` token appended after every
  document/line so the model sees document boundaries.
* Token ids are cached as ``.npy`` under ``project.cache_dir`` keyed by
  (dataset, tokenizer, add_eos, token limit), so repeated runs (15 runs!) do not
  re-tokenise the corpus.
* The flat stream is packed into contiguous blocks of ``block_size + 1``
  tokens. Each block yields ``x = block[:-1]`` and ``y = block[1:]``, i.e. every
  token is a prediction target exactly once, with no padding and no data from
  other splits.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from utils.config import get, resolve_path

SPLITS = ("train", "validation", "test")


@dataclass
class DataBundle:
    """Packed token blocks for all three splits plus metadata."""

    train_blocks: np.ndarray
    valid_blocks: np.ndarray
    test_blocks: np.ndarray
    tokenizer: Any
    vocab_size: int
    block_size: int
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_epoch(self) -> int:
        return int(self.train_blocks.shape[0] * (self.train_blocks.shape[1] - 1))

    def describe(self) -> str:
        return (
            f"train_blocks={self.train_blocks.shape[0]} "
            f"valid_blocks={self.valid_blocks.shape[0]} "
            f"test_blocks={self.test_blocks.shape[0]} "
            f"block_size={self.block_size} "
            f"tokens/epoch={self.tokens_per_epoch:,}"
        )


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
def get_tokenizer(name: str = "gpt2", cache_dir: Optional[str] = None):
    """Load the GPT-2 tokenizer (no model weights are used anywhere)."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
    except Exception as exc:  # network / mirror / offline problems
        endpoint = os.environ.get("HF_ENDPOINT")
        raise RuntimeError(
            f"could not load the {name!r} tokenizer: {type(exc).__name__}: {exc}\n"
            "  - from mainland China (e.g. Aliyun PAI-DSW) huggingface.co is not "
            "reachable: set HF_ENDPOINT=https://hf-mirror.com\n"
            "    (`python scripts/setup_dsw.py --download` does this for you)\n"
            f"  - current endpoint: {endpoint or 'https://huggingface.co (default)'}"
        ) from exc
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token
    return tok


# --------------------------------------------------------------------------- #
# raw text / token ids
# --------------------------------------------------------------------------- #
def load_raw_texts(cfg: Dict[str, Any], cache_dir: Optional[str] = None) -> Dict[str, List[str]]:
    """Download (or hit the HF cache) WikiText and return non-empty lines."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "the `datasets` package is required to load WikiText; "
            "install it with `pip install datasets`"
        ) from exc

    data_cfg = cfg.get("data", {})
    path = data_cfg.get("path", "Salesforce/wikitext")
    name = data_cfg.get("name", "wikitext-2-raw-v1")
    try:
        ds = load_dataset(path, name=name, cache_dir=cache_dir)
    except Exception as exc:  # network / mirror / offline cache problems
        endpoint = os.environ.get("HF_ENDPOINT")
        raise RuntimeError(
            f"could not download {path}/{name}: {type(exc).__name__}: {exc}\n"
            "  - from mainland China (e.g. Aliyun PAI-DSW) huggingface.co is not "
            "reachable: set HF_ENDPOINT=https://hf-mirror.com\n"
            "    (scripts/setup_dsw.py does this, or run "
            "`python scripts/setup_dsw.py --download`)\n"
            f"  - current endpoint: {endpoint or 'https://huggingface.co (default)'}\n"
            "  - or copy a pre-tokenised `cache/` directory into the project to "
            "skip the download entirely."
        ) from exc

    out: Dict[str, List[str]] = {}
    for split in SPLITS:
        key = split if split in ds else ("valid" if "valid" in ds else None)
        if key is None:
            raise KeyError(f"split {split!r} missing from dataset {path}/{name}: {list(ds)}")
        texts = [t for t in ds[key]["text"] if t and t.strip()]
        out[split] = texts
    return out


def tokenize_texts(
    tokenizer,
    texts: Sequence[str],
    add_eos: bool = True,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Tokenise documents into one flat ``uint16`` array.

    ``max_tokens`` stops early (used for the WikiText-103 subset and for smoke
    tests) and avoids materialising the tokenised 100M-token corpus in RAM.
    """
    eos_id = tokenizer.eos_token_id
    chunks: List[np.ndarray] = []
    total = 0
    batch_size = 1000
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for text, ids in zip(batch, encoded):
            if not text or not text.strip():
                continue
            ids = list(ids)
            if add_eos:
                ids.append(eos_id)
            if not ids:
                continue
            chunks.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
        if max_tokens is not None and total >= max_tokens:
            break
    if not chunks:
        return np.zeros(0, dtype=np.uint16)
    out = np.concatenate(chunks)
    return out[:max_tokens] if max_tokens is not None else out


def _cache_tag(cfg: Dict[str, Any]) -> str:
    """Cache key: everything that changes the *contents* of the token arrays."""
    data_cfg = cfg.get("data", {})
    eos = bool(data_cfg.get("add_eos", True))
    train_limit = data_cfg.get("max_train_tokens")
    eval_limit = data_cfg.get("max_eval_tokens")
    return (
        f"{data_cfg.get('tokenizer', 'gpt2')}_{'eos' if eos else 'noeos'}"
        f"_tr{train_limit or 'all'}_ev{eval_limit or 'all'}"
    )


def load_token_ids(
    cfg: Dict[str, Any],
    tokenizer,
    cache_dir: Optional[str] = None,
    log=print,
) -> Dict[str, np.ndarray]:
    """Tokenised ids per split, cached on disk."""
    data_cfg = cfg.get("data", {})
    use_cache = bool(data_cfg.get("cache", True))
    add_eos = bool(data_cfg.get("add_eos", True))
    name = data_cfg.get("name", "wikitext-2-raw-v1")
    root = Path(resolve_path(data_cfg.get("cache_dir", "cache"), cfg.get("project", {}).get("root")))
    split_dir = root / name / _cache_tag(cfg)

    ids: Dict[str, np.ndarray] = {}
    missing = []
    for split in SPLITS:
        path = split_dir / f"{split}.npy"
        if use_cache and path.exists():
            ids[split] = np.load(path)
            log(f"[data] cache hit {path} ({len(ids[split]):,} tokens)")
        else:
            missing.append(split)

    if missing:
        texts = load_raw_texts(cfg, cache_dir=cache_dir)
        train_limit = data_cfg.get("max_train_tokens")
        eval_limit = data_cfg.get("max_eval_tokens")
        for split in missing:
            t0 = time.time()
            limit = int(train_limit) if split == "train" and train_limit else None
            if split != "train" and eval_limit:
                limit = int(eval_limit)
            arr = tokenize_texts(tokenizer, texts[split], add_eos=add_eos, max_tokens=limit)
            log(
                f"[data] tokenised {split}: {len(arr):,} tokens "
                f"from {len(texts[split]):,} documents in {time.time() - t0:.1f}s"
            )
            ids[split] = arr
            if use_cache:
                split_dir.mkdir(parents=True, exist_ok=True)
                np.save(split_dir / f"{split}.npy", arr)
        # free the raw strings
        del texts

    max_train = data_cfg.get("max_train_tokens")
    if max_train:
        ids["train"] = ids["train"][: int(max_train)]
    max_eval = data_cfg.get("max_eval_tokens")
    if max_eval:
        for split in ("validation", "test"):
            ids[split] = ids[split][: int(max_eval)]
    return ids


def pack_blocks(tokens: np.ndarray, block_size: int) -> np.ndarray:
    """Pack a flat token stream into ``[n_blocks, block_size + 1]`` blocks.

    ``n = (len(tokens) - 1) // block_size`` complete blocks are kept; the
    remainder (always < block_size tokens at the end of the split) is dropped so
    no sequence is ever padded.
    """
    tokens = np.asarray(tokens)
    if tokens.dtype != np.uint16:
        tokens = tokens.astype(np.uint16)
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    n_blocks = (len(tokens) - 1) // block_size
    if n_blocks <= 0:
        raise ValueError(
            f"not enough tokens ({len(tokens)}) for a single block of {block_size + 1}"
        )
    usable = tokens[: n_blocks * block_size + 1]
    # overlapping windows with stride == block_size: block i is
    # tokens[i*B : i*B + B + 1], so block i's last token == block i+1's first
    windows = np.lib.stride_tricks.sliding_window_view(usable, block_size + 1)[::block_size]
    return np.ascontiguousarray(windows)


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def build_dataset(
    cfg: Dict[str, Any],
    tokenizer=None,
    log=print,
    synthetic: bool = False,
) -> DataBundle:
    """Load + tokenise + pack all splits."""
    data_cfg = cfg.get("data", {})
    block_size = int(data_cfg.get("block_size") or get(cfg, "model.max_seq_len", 256))
    if synthetic:
        from .synthetic import make_synthetic_bundle

        bundle = make_synthetic_bundle(
            vocab_size=int(data_cfg.get("synthetic_vocab_size", 1024)),
            n_tokens=int(data_cfg.get("synthetic_train_tokens", 200_000)),
            n_eval_tokens=int(data_cfg.get("synthetic_eval_tokens", 40_000)),
            block_size=block_size,
            seed=int(cfg.get("seed", 42)),
        )
        log(f"[data] SYNTHETIC data (pipeline test only): {bundle.describe()}")
        return bundle

    if tokenizer is None:
        tokenizer = get_tokenizer(
            data_cfg.get("tokenizer", "gpt2"),
            cache_dir=data_cfg.get("hf_cache_dir"),
        )
    ids = load_token_ids(cfg, tokenizer, cache_dir=data_cfg.get("hf_cache_dir"), log=log)
    blocks = {split: pack_blocks(ids[split], block_size) for split in SPLITS}
    bundle = DataBundle(
        train_blocks=blocks["train"],
        valid_blocks=blocks["validation"],
        test_blocks=blocks["test"],
        tokenizer=tokenizer,
        vocab_size=int(getattr(tokenizer, "vocab_size", 50257)),
        block_size=block_size,
        meta={
            "dataset": f"{data_cfg.get('path')}/{data_cfg.get('name')}",
            "tokenizer": data_cfg.get("tokenizer", "gpt2"),
            "tokens": {split: int(len(ids[split])) for split in SPLITS},
            "add_eos": bool(data_cfg.get("add_eos", True)),
        },
    )
    log(f"[data] {bundle.describe()}")
    return bundle
