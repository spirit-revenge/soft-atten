"""Evaluation: loss/perplexity, efficiency benchmarks, attention statistics."""

from .attention_stats import collect_attention_stats  # noqa: F401
from .efficiency import benchmark_efficiency  # noqa: F401
from .evaluate_run import convergence_point, evaluate_run  # noqa: F401
from .metrics import evaluate_loss, perplexity  # noqa: F401
