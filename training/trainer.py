"""Training loop: AMP, grad accumulation/clipping, eval, checkpoints, resume."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from data.batching import BlockBatcher
from evaluation.metrics import evaluate_loss
from utils.config import get
from utils.env import autocast_context, make_grad_scaler, resolve_amp
from utils.logging import RunLogger

from .checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from .schedulers import build_optimizer, build_scheduler


@dataclass
class TrainerState:
    """Everything needed to resume a run exactly where it stopped."""

    epoch: int = 0
    global_step: int = 0
    best_val_loss: float = float("inf")
    best_epoch: int = -1
    train_seconds: float = 0.0
    tokens_seen: int = 0
    nan_events: int = 0
    skipped_steps: int = 0
    completed: bool = False
    stop_reason: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    peak_mem_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainerState":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


class Trainer:
    """Single-GPU trainer shared by every attention mechanism."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        model: torch.nn.Module,
        data,
        run_dir: str | Path,
        device: torch.device,
        logger: Optional[RunLogger] = None,
        resume_from: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.logger = logger or RunLogger(self.run_dir, quiet=True)
        self.log = self.logger.info

        tcfg = cfg.get("train", {})
        ecfg = cfg.get("eval", {})
        self.seed = int(cfg.get("seed", 42))
        self.epochs = int(tcfg.get("epochs", 10))
        self.max_steps = int(tcfg["max_steps"]) if tcfg.get("max_steps") else None
        self.max_seconds = (
            float(tcfg["max_seconds"]) if tcfg.get("max_seconds") else None
        )
        self.grad_clip = float(tcfg.get("grad_clip", 1.0))
        self.accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
        self.log_every = max(1, int(tcfg.get("log_every", 20)))
        self.early_stop_patience = int(tcfg.get("early_stop_patience", 0) or 0)
        self.ckpt_every_steps = int(tcfg.get("checkpoint_every_steps") or 0)
        self.ckpt_every_epochs = max(1, int(tcfg.get("checkpoint_every_epochs", 1) or 1))
        self.save_optimizer = bool(tcfg.get("save_optimizer", True))
        self.keep_epoch_ckpts = int(tcfg.get("keep_epoch_checkpoints", 1))

        self.amp_dtype, self.use_amp = resolve_amp(device, cfg.get("dtype", "auto"))
        self.scaler = make_grad_scaler(device, self.amp_dtype, self.use_amp)

        batch_size = int(get(cfg, "data.batch_size", 16))
        self.train_batcher = BlockBatcher(
            data.train_blocks, batch_size, shuffle=True, seed=self.seed, drop_last=True
        )
        self.valid_batcher = BlockBatcher(
            data.valid_blocks,
            int(ecfg.get("batch_size", 32)),
            shuffle=False,
            drop_last=False,
        )
        self.steps_per_epoch = len(self.train_batcher)
        if self.steps_per_epoch == 0:
            raise ValueError(
                f"no training batches: {data.train_blocks.shape[0]} blocks with "
                f"batch_size={batch_size}"
            )
        self.opt_steps_per_epoch = math.ceil(self.steps_per_epoch / self.accum)

        total_steps = self.epochs * self.opt_steps_per_epoch
        if self.max_steps:
            total_steps = min(total_steps, self.max_steps)
        self.total_steps = max(1, total_steps)

        self.optimizer = build_optimizer(
            model,
            lr=float(tcfg.get("lr", 3e-4)),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
            betas=tuple(tcfg.get("betas", (0.9, 0.95))),
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_steps=int(tcfg.get("warmup_steps", 0) or 0),
            min_lr_ratio=float(tcfg.get("min_lr_ratio", 0.1)),
            schedule=str(tcfg.get("lr_schedule", "cosine")),
        )

        self.model = model.to(device)
        self.state = TrainerState()
        self.eval_batches = ecfg.get("max_batches")

        if resume_from:
            self._resume(resume_from)

        self.model.train()

    # ------------------------------------------------------------------ #
    def _resume(self, path: str | Path) -> None:
        ckpt = load_checkpoint(
            path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
        )
        self.state = TrainerState.from_dict(ckpt.get("state", {}))
        if not ckpt.get("has_optimizer", False):
            self.log(
                f"[resume] WARNING {path} has no optimizer state; "
                "optimizer/scheduler start fresh"
            )
        self.log(
            f"[resume] {path} -> epoch={self.state.epoch} step={self.state.global_step} "
            f"best_val={self.state.best_val_loss:.4f}"
        )

    # ------------------------------------------------------------------ #
    def _to_device(self, batch):
        x, y = batch
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

    def _peak_mem_mb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
        return 0.0

    def _save_state(self) -> None:
        from utils.env import write_json

        write_json(self.run_dir / "trainer_state.json", self.state.to_dict())

    # ------------------------------------------------------------------ #
    def _step(self) -> tuple[float, bool]:
        """Unscale -> clip -> step -> zero_grad. Returns ``(grad_norm, finite)``.

        ``grad_norm`` is the *pre-clipping* total norm (the metric we report);
        clipping to ``train.grad_clip`` happens in the same call.
        """
        self.scaler.unscale_(self.optimizer)
        params = [p for p in self.model.parameters() if p.requires_grad]
        gnorm_t = torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
        grad_norm = float(gnorm_t.item())
        finite = math.isfinite(grad_norm)

        if self.scaler.is_enabled():
            # the scaler itself skips the update when inf/nan grads are present
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
        elif finite:
            self.optimizer.step()
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        self.state.global_step += 1
        if not finite:
            self.state.skipped_steps += 1
        return grad_norm, finite

    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch: int) -> Dict[str, Any]:
        self.model.train()
        self.train_batcher.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)

        epoch_loss_sum = 0.0
        epoch_tokens = 0
        interval_loss_sum = 0.0
        interval_steps = 0
        interval_tokens = 0
        epoch_start = time.time()
        interval_start = epoch_start
        seconds_before_epoch = self.state.train_seconds
        last_gnorm = 0.0
        pending_micro = 0
        stop_reason = ""

        n_batches = self.steps_per_epoch
        for batch_idx, batch in enumerate(self.train_batcher):
            if self.max_steps and self.state.global_step >= self.max_steps:
                stop_reason = "max_steps"
                break
            if self.max_seconds is not None:
                elapsed = seconds_before_epoch + (time.time() - epoch_start)
                if elapsed > self.max_seconds and interval_tokens > 0:
                    stop_reason = "time_budget"
                    break

            x, y = self._to_device(batch)
            n_tokens = int(y.numel())

            with autocast_context(self.device, self.amp_dtype, self.use_amp):
                _, loss, _ = self.model(x, y)

            if loss is None or not torch.isfinite(loss):
                self.state.nan_events += 1
                self.logger.warning(
                    f"non-finite loss at step {self.state.global_step} "
                    f"(epoch {epoch}); batch skipped"
                )
                self.optimizer.zero_grad(set_to_none=True)
                pending_micro = 0
                continue

            self.scaler.scale(loss / self.accum).backward()
            pending_micro += 1
            self.state.tokens_seen += n_tokens
            epoch_tokens += n_tokens
            interval_tokens += n_tokens
            loss_value = float(loss.detach())
            epoch_loss_sum += loss_value * n_tokens
            interval_loss_sum += loss_value

            is_last_batch = batch_idx == n_batches - 1
            if pending_micro == self.accum or is_last_batch:
                last_gnorm, finite = self._step()
                pending_micro = 0
                if not finite:
                    self.logger.warning(
                        f"gradient norm not finite at step {self.state.global_step}; "
                        "optimizer step skipped"
                    )

                interval_steps += 1
                if self.state.global_step % self.log_every == 0:
                    now = time.time()
                    tps = interval_tokens / max(now - interval_start, 1e-9)
                    avg_loss = interval_loss_sum / max(interval_steps, 1)
                    self.logger.metric(
                        global_step=self.state.global_step,
                        epoch=epoch,
                        phase="train",
                        loss=avg_loss,
                        lr=self.optimizer.param_groups[0]["lr"],
                        grad_norm=last_gnorm,
                        tokens_per_sec=tps,
                        elapsed_s=seconds_before_epoch + (now - epoch_start),
                        peak_mem_mb=self._peak_mem_mb(),
                    )
                    self.log(
                        f"epoch {epoch} step {self.state.global_step}/{self.total_steps} "
                        f"loss {avg_loss:.4f} lr {self.optimizer.param_groups[0]['lr']:.2e} "
                        f"gnorm {last_gnorm:.3f} tok/s {tps:,.0f}"
                    )
                    interval_loss_sum = 0.0
                    interval_steps = 0
                    interval_tokens = 0
                    interval_start = now

                if self.ckpt_every_steps and self.state.global_step % self.ckpt_every_steps == 0:
                    save_checkpoint(
                        self.run_dir / f"epoch_{epoch + 1:03d}_step_{self.state.global_step}.pt",
                        self.model,
                        self.cfg,
                        state=self.state.to_dict(),
                        include_optimizer=self.save_optimizer,
                    )
                    prune_checkpoints(self.run_dir, keep=self.keep_epoch_ckpts)

            if stop_reason:
                break

        self.state.train_seconds = seconds_before_epoch + (time.time() - epoch_start)
        self.state.peak_mem_mb = max(self.state.peak_mem_mb, self._peak_mem_mb())
        return {
            "train_loss": epoch_loss_sum / max(epoch_tokens, 1),
            "n_tokens": epoch_tokens,
            "grad_norm": last_gnorm,
            "stop_reason": stop_reason,
            "optimizer_steps": math.ceil(n_batches / self.accum),
        }

    # ------------------------------------------------------------------ #
    def fit(self) -> TrainerState:
        """Run until completion, step budget, time budget or early stop."""
        self._save_state()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.log(
            f"start training: epochs={self.epochs} steps/epoch={self.steps_per_epoch} "
            f"opt_steps/epoch={self.opt_steps_per_epoch} total_steps={self.total_steps} "
            f"accum={self.accum} amp={self.amp_dtype} batch={self.train_batcher.batch_size}"
        )

        epochs_without_improvement = 0
        while self.state.epoch < self.epochs:
            epoch = self.state.epoch
            t_epoch = time.time()
            metrics = self._train_epoch(epoch)
            epoch_seconds = time.time() - t_epoch

            val = evaluate_loss(
                self.model,
                self.valid_batcher,
                self.device,
                self.amp_dtype,
                self.use_amp,
                max_batches=self.eval_batches,
            )

            self.state.epoch = epoch + 1
            improved = val["loss"] < self.state.best_val_loss
            if improved:
                self.state.best_val_loss = val["loss"]
                self.state.best_epoch = self.state.epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            record = {
                "epoch": self.state.epoch,
                "global_step": self.state.global_step,
                "train_loss": metrics["train_loss"],
                "val_loss": val["loss"],
                "val_ppl": val["ppl"],
                "grad_norm": metrics["grad_norm"],
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_seconds": epoch_seconds,
                "train_seconds": self.state.train_seconds,
                "tokens_seen": self.state.tokens_seen,
                "best_val_loss": self.state.best_val_loss,
                "peak_mem_mb": self.state.peak_mem_mb,
            }
            self.state.history.append(record)
            self.logger.metric(
                global_step=self.state.global_step,
                epoch=self.state.epoch,
                phase="valid",
                loss=val["loss"],
                lr=self.optimizer.param_groups[0]["lr"],
                elapsed_s=self.state.train_seconds,
                peak_mem_mb=self.state.peak_mem_mb,
            )
            self.log(
                f"epoch {self.state.epoch}/{self.epochs} "
                f"train_loss {metrics['train_loss']:.4f} "
                f"val_loss {val['loss']:.4f} val_ppl {val['ppl']:.2f} "
                f"best {self.state.best_val_loss:.4f} ({self.state.best_epoch}) "
                f"{epoch_seconds:.1f}s"
            )

            # refresh `last.pt` (resume point); `best.pt` stays weights-only
            reached_budget = bool(metrics["stop_reason"]) or self.state.epoch >= self.epochs
            if (self.state.epoch % self.ckpt_every_epochs == 0) or reached_budget:
                save_checkpoint(
                    self.run_dir / "last.pt",
                    self.model,
                    self.cfg,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    state=self.state.to_dict(),
                    include_optimizer=self.save_optimizer,
                )
            if improved:
                save_checkpoint(
                    self.run_dir / "best.pt",
                    self.model,
                    self.cfg,
                    state=self.state.to_dict(),
                    extra={"val_loss": val["loss"], "val_ppl": val["ppl"]},
                    include_optimizer=False,
                )
            self._save_state()

            if metrics["stop_reason"] == "time_budget":
                self.state.stop_reason = "time_budget"
                self.state.completed = False
                self.log("stopping: time budget reached (run can be resumed later)")
                break
            if metrics["stop_reason"] == "max_steps" or (
                self.max_steps and self.state.global_step >= self.max_steps
            ):
                self.state.stop_reason = "max_steps"
                self.state.completed = True
                break
            if self.early_stop_patience and epochs_without_improvement >= self.early_stop_patience:
                self.state.stop_reason = "early_stopping"
                self.state.completed = True
                self.log(
                    f"early stopping: no val improvement for "
                    f"{epochs_without_improvement} epochs"
                )
                break
            if self.state.epoch >= self.epochs:
                self.state.stop_reason = "epochs"
                self.state.completed = True

        if not self.state.completed and self.state.epoch >= self.epochs:
            self.state.completed = True
            self.state.stop_reason = self.state.stop_reason or "epochs"
        self._save_state()
        self.log(
            f"training finished: epoch={self.state.epoch} step={self.state.global_step} "
            f"reason={self.state.stop_reason} completed={self.state.completed} "
            f"best_val={self.state.best_val_loss:.4f} "
            f"train_seconds={self.state.train_seconds:.1f}"
        )
        return self.state

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def final_train_loss(self, max_batches: int = 20) -> float:
        """Quick token-weighted train loss on a few fixed batches (logging only)."""
        batcher = BlockBatcher(
            self.train_batcher.blocks,
            self.train_batcher.batch_size,
            shuffle=False,
            drop_last=False,
        )
        res = evaluate_loss(
            self.model,
            batcher,
            self.device,
            self.amp_dtype,
            self.use_amp,
            max_batches=max_batches,
        )
        return res["loss"]
