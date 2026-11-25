"""Forward / backward latency, throughput and peak-memory benchmarks.

Autograd rules for this module
------------------------------
``loss.backward()`` must run with gradients **enabled**.  Decorating any
benchmark that calls ``backward()`` with ``torch.no_grad()`` or
``torch.inference_mode()`` makes the loss a leaf without ``grad_fn`` and PyTorch
raises::

    RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn

Therefore:

* :func:`benchmark_forward` and :func:`benchmark_backward` run inside an explicit
  ``torch.enable_grad()`` block, so "forward" and "forward + backward" describe the
  same execution mode and ``backward_ms = fwd_bwd - fwd`` is a meaningful
  training-time decomposition.
* :func:`measure_peak_memory` performs a real grad-enabled forward + backward,
  asserts that the loss actually carries a graph (see :func:`_check_loss_for_backward`),
  then restores the previous ``train()/eval()`` state and clears gradients.
* The CPU/MPS path *also* executes the probe + backward (it only returns ``0.0``
  for peak memory), so autograd problems surface in unit tests on any device,
  not only on a CUDA runtime.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Dict, List

import torch

from utils.env import autocast_context


# --------------------------------------------------------------------------- #
# timing helpers
# --------------------------------------------------------------------------- #
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _time_cuda(fn, iters: int, warmup: int) -> float:
    """Median milliseconds per call of ``fn`` (CUDA events, sync each iter)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    timings = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        timings.append(start.elapsed_time(end))
    return float(statistics.median(timings))


def _time_cpu(fn, iters: int, warmup: int, device: torch.device) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    timings = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        timings.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(timings))


def _time(fn, iters: int, warmup: int, device: torch.device) -> float:
    if device.type == "cuda":
        return _time_cuda(fn, iters, warmup)
    return _time_cpu(fn, iters, warmup, device)


# --------------------------------------------------------------------------- #
# autograd guards
# --------------------------------------------------------------------------- #
def _trainable_parameters(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Fail fast (and clearly) when the benchmark has nothing to differentiate."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(
            "efficiency benchmark needs at least one parameter with requires_grad=True; "
            "the model appears to be frozen"
        )
    return params


def _check_loss_for_backward(loss, context: str) -> None:
    """Assert that ``loss`` can be back-propagated, with an actionable message."""
    if loss is None:
        raise RuntimeError(
            f"{context}: the model returned no loss. Pass (inputs, targets) so a "
            "cross-entropy loss is computed."
        )
    if not isinstance(loss, torch.Tensor):
        raise TypeError(f"{context}: expected a tensor loss, got {type(loss).__name__}")
    if not loss.requires_grad or loss.grad_fn is None:
        raise RuntimeError(
            f"{context}: loss does not require grad "
            f"(requires_grad={loss.requires_grad}, grad_fn={loss.grad_fn}). "
            "The forward pass is probably running inside torch.no_grad()/inference_mode(), "
            "or the loss was detached."
        )
    if not torch.isfinite(loss):
        raise RuntimeError(f"{context}: non-finite loss ({float(loss.detach().float()):.4g})")


def _grad_enabled_forward(model, x, y, device, amp_dtype, use_amp, context: str):
    """Forward with gradients enabled; returns ``(logits, loss)`` after validation."""
    with torch.enable_grad():
        with autocast_context(device, amp_dtype, use_amp):
            logits, loss, _ = model(x, y)
    _check_loss_for_backward(loss, context)
    return logits, loss


def _probe_autograd(model, x, y, device, amp_dtype, use_amp, context: str) -> float:
    """One real grad-enabled forward + backward. Returns the loss value."""
    model.zero_grad(set_to_none=True)
    _, loss = _grad_enabled_forward(model, x, y, device, amp_dtype, use_amp, context)
    loss.backward()
    value = float(loss.detach().float())
    model.zero_grad(set_to_none=True)
    return value


# --------------------------------------------------------------------------- #
# benchmarks
# --------------------------------------------------------------------------- #
def benchmark_forward(
    model,
    x,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    """Median forward latency in ms, measured with autograd record enabled."""

    def run():
        with torch.enable_grad():
            with autocast_context(device, amp_dtype, use_amp):
                model(x)

    return _time(run, iters, warmup, device)


def benchmark_backward(
    model,
    x,
    y,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    warmup: int = 5,
    iters: int = 30,
) -> float:
    """Median forward+backward latency in ms (backward = this - :func:`benchmark_forward`)."""
    _trainable_parameters(model)
    # fail fast with a clear message before measuring anything
    _probe_autograd(model, x, y, device, amp_dtype, use_amp, "backward benchmark")

    def run():
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with autocast_context(device, amp_dtype, use_amp):
                _, loss, _ = model(x, y)
            loss.backward()

    try:
        return _time(run, iters, warmup, device)
    finally:
        model.zero_grad(set_to_none=True)


def measure_peak_memory(
    model,
    x,
    y,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> float:
    """Peak GPU memory (MB) of one forward + backward pass.

    Runs on every device (so the autograd path is exercised by the CPU tests);
    returns ``0.0`` when there is no CUDA device to query.
    """
    _trainable_parameters(model)
    was_training = model.training
    model.eval()  # deterministic dropout, same memory footprint
    model.zero_grad(set_to_none=True)
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        _probe_autograd(model, x, y, device, amp_dtype, use_amp, "peak-memory probe")

        peak_mb = (
            torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        )
        return float(peak_mb)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def benchmark_efficiency(
    model,
    device: torch.device,
    block_size: int,
    batch_size: int,
    vocab_size: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
    warmup: int = 10,
    iters: int = 50,
    seed: int = 0,
) -> Dict[str, Any]:
    """Benchmark a *trained* model (eval-mode, no dropout) for the report."""
    _trainable_parameters(model)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(0, vocab_size, (batch_size, block_size), generator=generator).to(device)
    y = torch.randint(0, vocab_size, (batch_size, block_size), generator=generator).to(device)

    was_training = model.training
    model.eval()
    try:
        fwd_ms = benchmark_forward(model, x, device, amp_dtype, use_amp, warmup, iters)
        fwd_bwd_ms = benchmark_backward(
            model, x, y, device, amp_dtype, use_amp, warmup, max(1, iters // 2)
        )
        peak_mb = measure_peak_memory(model, x, y, device, amp_dtype, use_amp)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    tokens = batch_size * block_size
    step_ms = max(fwd_bwd_ms, 1e-9)
    return {
        "forward_ms": fwd_ms,
        "forward_backward_ms": fwd_bwd_ms,
        "backward_ms": max(fwd_bwd_ms - fwd_ms, 0.0),
        "tokens_per_sec": tokens / (step_ms / 1e3),
        "peak_memory_mb": peak_mb,
        "batch_size": int(batch_size),
        "block_size": int(block_size),
    }
