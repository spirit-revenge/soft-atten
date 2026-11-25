"""Data pipeline: WikiText -> GPT-2 tokens -> packed blocks."""

from pathlib import Path

from utils.env import configure_hf_home, configure_hf_mirror

# huggingface_hub reads HF_ENDPOINT / HF_HOME at import time; on Aliyun PAI-DSW
# these switch to https://hf-mirror.com and <project>/cache/hf (persistent).
configure_hf_mirror()
configure_hf_home(Path(__file__).resolve().parents[1])

from .batching import BlockBatcher  # noqa: E402,F401
from .synthetic import make_synthetic_bundle, synthetic_tokens  # noqa: E402,F401
from .wikitext import (  # noqa: E402,F401
    SPLITS,
    DataBundle,
    build_dataset,
    get_tokenizer,
    load_token_ids,
    load_raw_texts,
    pack_blocks,
    tokenize_texts,
)
