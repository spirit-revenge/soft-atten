"""Causal multi-head attention mechanisms.

Five variants share *exactly* the same Q/K/V/output projections so that
parameter counts, FLOPs and memory can be compared fairly:

==================  =======================================================
name                formula
==================  =======================================================
softmax             A = softmax(S + M)
sigmoid             A = sigmoid(S + M)                      (unnormalised)
normalized_sigmoid  A = sigmoid(S + M) / (sum_k + eps)
temperature_sigmoid A = sigmoid((S + M) / tau) / (sum_k + eps)
gated_sigmoid       A = sigmoid((S + M) / tau) / (sum_k + eps)
                    output = (R * A) V, R = sigmoid(Q W_g + b_g)
==================  =======================================================

with ``S = Q K^T / sqrt(d_head)`` and ``M`` an additive causal mask
(``0`` for allowed positions, ``mask_value < 0`` for future positions).
Because ``mask_value`` is large and negative, ``sigmoid(S + M)`` underflows to
exactly ``0`` for masked positions in fp32/fp16/bf16, which guarantees the
"masked positions have zero weight" requirement and keeps causal
normalisation correct (masked keys never contribute to the denominator).

Design notes
------------
* Attention logits are computed with the same fp16/bf16 matmul for every
  variant; the sigmoid/normalisation itself runs in fp32 (native autocast
  behaviour) which is what makes the unnormalised variants stable.
* ``need_weights=True`` returns the *pre-dropout* attention weights so that
  entropy / sparsity statistics describe the actual attention distribution.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_TYPES: Tuple[str, ...] = (
    "softmax",
    "sigmoid",
    "normalized_sigmoid",
    "temperature_sigmoid",
    "gated_sigmoid",
)

DEFAULT_ATTN_CFG: Dict[str, float] = {
    "temperature": 1.0,
    "learnable_temperature": True,
    "tau_min": 0.05,
    "eps": 1e-6,
    "mask_value": -1.0e4,
    "gate_bias_init": 0.0,
    "gate_init_std": 0.02,
}


def inverse_softplus(y: float, eps: float = 1e-6) -> float:
    """``x`` such that ``softplus(x) == y`` (used to initialise tau)."""
    y = max(float(y), eps)
    if y > 20.0:  # avoid overflow, softplus(x) ~= x for large x
        return y
    return math.log(math.expm1(y))


class BaseCausalSelfAttention(nn.Module):
    """Shared multi-head attention trunk (projections, mask, dropout)."""

    attention_type: str = "base"
    needs_temperature: bool = False

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        attn_dropout: float = 0.1,
        qkv_bias: bool = True,
        out_bias: bool = True,
        eps: float = 1e-6,
        mask_value: float = -1.0e4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.eps = float(eps)
        self.mask_value = float(mask_value)
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=out_bias)
        self.attn_dropout = nn.Dropout(attn_dropout)

        # [max_seq_len, max_seq_len]: 0 on/below the diagonal, mask_value above.
        causal = torch.zeros(max_seq_len, max_seq_len)
        causal = torch.triu(causal.fill_(self.mask_value), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer(
            "causal_valid",
            torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)),
            persistent=False,
        )
        # gate parameters are created by the gated subclass
        self.gate_w: Optional[nn.Parameter] = None
        self.gate_b: Optional[nn.Parameter] = None

    # ------------------------------------------------------------------ #
    # shape helpers
    # ------------------------------------------------------------------ #
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)

    def _mask(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.causal_mask.size(0):
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len {self.causal_mask.size(0)}"
            )
        return self.causal_mask[:seq_len, :seq_len]

    # ------------------------------------------------------------------ #
    # to be implemented by subclasses
    # ------------------------------------------------------------------ #
    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _output(self, weights: torch.Tensor, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return weights @ v

    # ------------------------------------------------------------------ #
    def forward(
        self,
        x: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if x.dim() != 3:
            raise ValueError(f"expected [batch, seq, d_model], got {tuple(x.shape)}")
        seq_len = x.size(1)
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        mask = self._mask(seq_len)
        weights = self._attention(q, k, v, mask)  # [B, H, T, T] (fp32)

        # dropout + matmul in the activation dtype of v (fp16/bf16 under autocast)
        w = weights.to(v.dtype)
        w = self.attn_dropout(w)
        out = self._output(w, q, v)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        return out, (weights if need_weights else None)

    # ------------------------------------------------------------------ #
    # diagnostics
    # ------------------------------------------------------------------ #
    def extra_parameters(self) -> Dict[str, torch.Tensor]:
        return {}

    def extra_state(self) -> Dict[str, torch.Tensor]:
        return {}

    def describe(self) -> Dict[str, object]:
        return {"attention_type": self.attention_type, "n_heads": self.n_heads}


class SoftmaxAttention(BaseCausalSelfAttention):
    """A = softmax(S + M)  (baseline)."""

    attention_type = "softmax"

    def _attention(self, q, k, v, mask):
        logits = (q @ k.transpose(-2, -1)) * self.scale + mask
        return F.softmax(logits, dim=-1)


class SigmoidAttention(BaseCausalSelfAttention):
    """A = sigmoid(S + M), deliberately *not* normalised."""

    attention_type = "sigmoid"

    def _attention(self, q, k, v, mask):
        logits = (q @ k.transpose(-2, -1)) * self.scale + mask
        return torch.sigmoid(logits)


class NormalizedSigmoidAttention(BaseCausalSelfAttention):
    """A = sigmoid(S + M) / (sum + eps); masked keys contribute exactly 0."""

    attention_type = "normalized_sigmoid"

    def _attention(self, q, k, v, mask):
        logits = (q @ k.transpose(-2, -1)) * self.scale + mask
        gates = torch.sigmoid(logits)
        denom = gates.sum(dim=-1, keepdim=True) + self.eps
        return gates / denom


class TemperatureSigmoidAttention(BaseCausalSelfAttention):
    """A = sigmoid((S + M) / tau) / (sum + eps), with one tau per head.

    ``tau`` is either a fixed buffer or a learnable parameter
    ``softplus(raw_tau)`` (clamped from below for numerical safety).
    Default initialisation is ``tau = 1.0``, which makes the learnable variant
    start at exactly the normalised-sigmoid behaviour.
    """

    attention_type = "temperature_sigmoid"
    needs_temperature = True

    def __init__(
        self,
        *args,
        temperature: float = 1.0,
        learnable_temperature: bool = True,
        tau_min: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.tau_min = float(tau_min)
        self.learnable_temperature = bool(learnable_temperature)
        if self.learnable_temperature:
            init = torch.full((self.n_heads,), inverse_softplus(temperature))
            self.raw_tau = nn.Parameter(init)
        else:
            self.register_buffer(
                "fixed_tau",
                torch.full((self.n_heads,), float(temperature)),
                persistent=False,
            )
            self.raw_tau = None  # type: ignore[assignment]

    def temperatures(self) -> torch.Tensor:
        """Current per-head temperature, shape ``[n_heads]``."""
        if self.learnable_temperature:
            return F.softplus(self.raw_tau).clamp_min(self.tau_min)
        return self.fixed_tau

    def _attention(self, q, k, v, mask):
        tau = self.temperatures().to(dtype=q.dtype).view(1, self.n_heads, 1, 1)
        logits = ((q @ k.transpose(-2, -1)) * self.scale + mask) / tau
        gates = torch.sigmoid(logits)
        denom = gates.sum(dim=-1, keepdim=True) + self.eps
        return gates / denom

    def extra_state(self) -> Dict[str, torch.Tensor]:
        return {"temperature": self.temperatures().detach().float().cpu()}


class GatedSigmoidAttention(TemperatureSigmoidAttention):
    """Temperature-normalised sigmoid attention multiplied by a query gate.

    ``R = sigmoid(Q W_g + b_g)`` with one scalar gate per (head, query
    position); ``output = (R * A) @ V``.  ``W_g`` is a per-head vector of size
    ``d_head`` and ``b_g`` a per-head bias.
    """

    attention_type = "gated_sigmoid"

    def __init__(
        self,
        *args,
        gate_bias_init: float = 0.0,
        gate_init_std: float = 0.02,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.gate_w = nn.Parameter(torch.empty(self.n_heads, self.d_head))
        self.gate_b = nn.Parameter(torch.full((self.n_heads,), float(gate_bias_init)))
        nn.init.normal_(self.gate_w, mean=0.0, std=float(gate_init_std))

    def gate_values(self, q: torch.Tensor) -> torch.Tensor:
        """Gate in ``(0, 1)`` for each query position, shape ``[B, H, T, 1]``."""
        logits = torch.einsum("bhtd,hd->bht", q, self.gate_w.to(q.dtype))
        logits = logits + self.gate_b.to(q.dtype).view(1, -1, 1)
        return torch.sigmoid(logits).unsqueeze(-1)

    def _output(self, weights, q, v):
        gate = self.gate_values(q).to(weights.dtype)
        return (gate * weights) @ v

    def extra_parameters(self) -> Dict[str, torch.Tensor]:
        return {
            "gate_b_mean": self.gate_b.detach().float().mean().cpu(),
        }


ATTENTION_REGISTRY = {
    "softmax": SoftmaxAttention,
    "sigmoid": SigmoidAttention,
    "normalized_sigmoid": NormalizedSigmoidAttention,
    "temperature_sigmoid": TemperatureSigmoidAttention,
    "gated_sigmoid": GatedSigmoidAttention,
}


def build_attention(
    attention_type: str,
    d_model: int,
    n_heads: int,
    max_seq_len: int,
    attn_dropout: float = 0.1,
    **kwargs,
) -> BaseCausalSelfAttention:
    """Instantiate one of the five mechanisms by name.

    Unknown keyword arguments that are not part of the shared trunk are
    forwarded to the variant constructor, so both ``softmax`` (which ignores
    temperature settings) and ``gated_sigmoid`` can be built from one config.
    """
    cls = ATTENTION_REGISTRY.get(attention_type)
    if cls is None:
        raise ValueError(
            f"unknown attention type {attention_type!r}; "
            f"choose from {sorted(ATTENTION_REGISTRY)}"
        )

    shared = {"eps", "mask_value", "qkv_bias", "out_bias"}
    base_kwargs = {k: v for k, v in kwargs.items() if k in shared}

    # parameters that only the temperature / gated variants accept
    extra_names: set[str] = set()
    if issubclass(cls, TemperatureSigmoidAttention):
        extra_names |= {"temperature", "learnable_temperature", "tau_min"}
    if cls is GatedSigmoidAttention:
        extra_names |= {"gate_bias_init", "gate_init_std"}
    extra_kwargs = {k: v for k, v in kwargs.items() if k in extra_names}
    for key in extra_names:  # fill defaults for a partially specified config
        extra_kwargs.setdefault(key, DEFAULT_ATTN_CFG[key])

    module = cls(
        d_model=d_model,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        attn_dropout=attn_dropout,
        **base_kwargs,
        **extra_kwargs,
    )
    return module
