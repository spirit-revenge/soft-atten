"""Visualisation package (matplotlib, PNG output)."""

from .plots import (  # noqa: F401
    ATTENTIONS,
    LABELS,
    PALETTE,
    fig_attention_entropy,
    fig_attention_heatmaps,
    fig_gpu_memory,
    fig_perplexity,
    fig_seed_variance,
    fig_temperature_sensitivity,
    fig_training_loss,
    fig_training_time,
    fig_validation_loss,
    make_all,
    setup_style,
)
