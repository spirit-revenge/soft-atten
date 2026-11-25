"""Model package: attention variants and the decoder-only Transformer."""

from .attention import (  # noqa: F401
    ATTENTION_REGISTRY,
    ATTENTION_TYPES,
    BaseCausalSelfAttention,
    GatedSigmoidAttention,
    NormalizedSigmoidAttention,
    SigmoidAttention,
    SoftmaxAttention,
    TemperatureSigmoidAttention,
    build_attention,
    inverse_softplus,
)
from .transformer import (  # noqa: F401
    MLP,
    SinusoidalPositionalEmbedding,
    TransformerBlock,
    TransformerLM,
    count_parameters,
)
