"""Decoder-only Transformer language model (pre-LayerNorm, GPT-2 style)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import ATTENTION_TYPES, BaseCausalSelfAttention, build_attention


class SinusoidalPositionalEmbedding(nn.Module):
    """Fixed sinusoidal positions (attention-is-all-you-need style)."""

    def __init__(self, d_model: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(base) / d_model)
        )
        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.pe[positions]


class MLP(nn.Module):
    """Position-wise feed-forward network with GELU.

    GPT-2 style: dropout is applied once, by the block's residual dropout, so
    the MLP itself has no dropout (otherwise the branch would see 2x dropout).
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_ff)
        self.fc_out = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.gelu(self.fc_in(x)))


class TransformerBlock(nn.Module):
    """Pre-LN block: x + Attn(LN(x)); x + MLP(LN(x))."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        attention_type: str,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        ln_eps: float = 1e-5,
        attn_kwargs: Optional[Dict] = None,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=ln_eps)
        self.attn: BaseCausalSelfAttention = build_attention(
            attention_type,
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            attn_dropout=attention_dropout,
            **(attn_kwargs or {}),
        )
        self.ln_2 = nn.LayerNorm(d_model, eps=ln_eps)
        self.mlp = MLP(d_model, d_ff)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, weights = self.attn(self.ln_1(x), need_weights=need_weights)
        x = x + self.resid_dropout(attn_out)
        x = x + self.resid_dropout(self.mlp(self.ln_2(x)))
        return x, weights


class TransformerLM(nn.Module):
    """Small GPT-style language model with a pluggable attention mechanism."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 256,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attention_type: str = "softmax",
        pos_emb: str = "learned",
        tie_embeddings: bool = True,
        qkv_bias: bool = True,
        out_bias: bool = True,
        init_std: float = 0.02,
        ln_eps: float = 1e-5,
        attn_kwargs: Optional[Dict] = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if attention_type not in ATTENTION_TYPES:
            raise ValueError(f"attention_type must be one of {ATTENTION_TYPES}")
        if max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.max_seq_len = int(max_seq_len)
        self.attention_type = attention_type
        self.pos_emb_kind = pos_emb
        self.ignore_index = int(ignore_index)
        self.tie_embeddings = bool(tie_embeddings)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        if pos_emb == "learned":
            self.pos_emb: nn.Module = nn.Embedding(max_seq_len, d_model)
        elif pos_emb == "sinusoidal":
            self.pos_emb = SinusoidalPositionalEmbedding(d_model, max_seq_len)
        else:
            raise ValueError(f"unknown pos_emb: {pos_emb!r}")
        self.emb_dropout = nn.Dropout(emb_dropout)

        attn_kwargs = dict(attn_kwargs or {})
        attn_kwargs.setdefault("qkv_bias", qkv_bias)
        attn_kwargs.setdefault("out_bias", out_bias)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    max_seq_len=max_seq_len,
                    attention_type=attention_type,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    ln_eps=ln_eps,
                    attn_kwargs=attn_kwargs,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model, eps=ln_eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2 style scaled init on residual-path projections
        residual_std = init_std / math.sqrt(2 * n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.fc_out.weight, mean=0.0, std=residual_std)
            if block.attn.out_proj.bias is not None:
                nn.init.zeros_(block.attn.out_proj.bias)

        if tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    # ------------------------------------------------------------------ #
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @classmethod
    def from_config(cls, cfg: Dict, vocab_size: int) -> "TransformerLM":
        model_cfg = dict(cfg.get("model", {}))
        attn_kwargs = dict(model_cfg.pop("attn", {}) or {})
        return cls(vocab_size=vocab_size, **model_cfg, attn_kwargs=attn_kwargs)

    # ------------------------------------------------------------------ #
    def num_parameters(self, non_embedding: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
            if isinstance(self.pos_emb, nn.Embedding):
                total -= self.pos_emb.weight.numel()
        return int(total)

    def attention_modules(self) -> List[BaseCausalSelfAttention]:
        return [block.attn for block in self.blocks]

    def num_parameters_by_mechanism(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"trunk": 0, "temperature": 0, "gate": 0}
        for attn in self.attention_modules():
            if getattr(attn, "raw_tau", None) is not None:
                counts["temperature"] += attn.raw_tau.numel()
            if getattr(attn, "gate_w", None) is not None:
                counts["gate"] += attn.gate_w.numel() + attn.gate_b.numel()
        counts["trunk"] = sum(p.numel() for p in self.parameters()) - (
            counts["temperature"] + counts["gate"]
        )
        return counts

    # ------------------------------------------------------------------ #
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        need_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
        """Return ``(logits, loss, attention_maps)``."""
        batch, seq_len = idx.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"input length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(seq_len, device=idx.device)
        x = self.emb_dropout(self.tok_emb(idx) + self.pos_emb(positions))

        attn_maps: Optional[List[torch.Tensor]] = [] if need_attn else None
        for block in self.blocks:
            x, weights = block(x, need_weights=need_attn)
            if attn_maps is not None and weights is not None:
                attn_maps.append(weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.ignore_index,
            )
        return logits, loss, attn_maps

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Minimal greedy / sampled generation (sanity checks only)."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits, _, _ = self(idx_cond, need_attn=False)
            logits = logits[:, -1, :].float()
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < values[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    params: Sequence[torch.nn.Parameter] = (
        [p for p in model.parameters() if p.requires_grad] if trainable_only else list(model.parameters())
    )
    return int(sum(p.numel() for p in params))
