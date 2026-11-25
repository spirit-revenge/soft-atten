"""Shared experiment driver: config assembly, single-run execution, results."""

from __future__ import annotations

import copy
import gc
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from data import DataBundle, build_dataset, get_tokenizer
from evaluation.evaluate_run import evaluate_run
from evaluation.metrics import perplexity
from evaluation.stability import stability_summary
from models import TransformerLM
from training import Trainer
from utils.config import (
    PROJECT_ROOT,
    dump_yaml,
    get,
    load_experiment_config,
    load_yaml,
    resolve_path,
    set_in,
    to_builtin,
)
from utils.env import (
    environment_info,
    read_json,
    resolve_device,
    seed_everything,
    write_json,
)
from utils.logging import RunLogger

ATTENTIONS: Sequence[str] = (
    "softmax",
    "sigmoid",
    "normalized_sigmoid",
    "temperature_sigmoid",
    "gated_sigmoid",
)

SMOKE_OVERRIDES: Dict[str, Any] = {
    "train.epochs": 1,
    "train.max_steps": 150,
    "train.log_every": 10,
    "data.max_train_tokens": 700_000,
    "data.max_eval_tokens": 40_000,
    "eval.attention_batches": 2,
    "eval.attention_batch_size": 4,
    "eval.latency_warmup": 2,
    "eval.latency_iters": 10,
    "project.output_dir": "runs_smoke",
}


def build_config(
    attention: str,
    seed: int,
    config_path: str | Path = "configs/base.yaml",
    experiment_config: str | Path | None = None,
    overrides: Optional[Sequence[str]] = None,
    output_dir: str | Path | None = None,
    name: str | None = None,
    smoke: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
) -> Dict[str, Any]:
    """Assemble the resolved config for one (attention, seed) run."""
    cfg = load_experiment_config(
        resolve_path(config_path) if not Path(config_path).is_absolute() else config_path,
        resolve_path(experiment_config) if experiment_config else None,
        overrides,
    )
    cfg.setdefault("project", {})
    cfg["project"]["root"] = str(PROJECT_ROOT)
    set_in(cfg, "model.attention_type", attention)
    cfg["seed"] = int(seed)
    cfg["exp_name"] = name or attention

    if smoke:
        cfg["smoke"] = True
        for key, value in SMOKE_OVERRIDES.items():
            if key == "project.output_dir" and output_dir is not None:
                continue
            set_in(cfg, key, value)
    if output_dir is not None:
        set_in(cfg, "project.output_dir", str(output_dir))
    if epochs is not None:
        set_in(cfg, "train.epochs", int(epochs))
        # an explicit epoch budget overrides a smoke step budget
        if not smoke:
            set_in(cfg, "train.max_steps", None)
    if batch_size is not None:
        set_in(cfg, "data.batch_size", int(batch_size))
    if lr is not None:
        set_in(cfg, "train.lr", float(lr))

    # block size defines the context length actually used
    block_size = int(get(cfg, "data.block_size") or get(cfg, "model.max_seq_len", 256))
    if block_size > int(get(cfg, "model.max_seq_len", 256)):
        raise ValueError(
            f"data.block_size={block_size} > model.max_seq_len={get(cfg, 'model.max_seq_len')}"
        )
    set_in(cfg, "data.block_size", block_size)
    return cfg


def run_dir_for(cfg: Dict[str, Any]) -> Path:
    root = resolve_path(cfg.get("project", {}).get("output_dir", "runs"))
    return root / str(cfg["exp_name"]) / f"seed{cfg['seed']}"


def _rel(path: Path) -> str:
    """Project-relative path when possible, absolute otherwise (e.g. Drive)."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(Path(path).resolve())


def run_one(
    cfg: Dict[str, Any],
    *,
    device: Optional[torch.device] = None,
    data: Optional[DataBundle] = None,
    resume: str = "auto",
    force: bool = False,
    eval_only: bool = False,
    synthetic: bool = False,
    quiet: bool = False,
    tokenizer=None,
) -> Dict[str, Any]:
    """Train (or resume) and evaluate a single run. Returns the results dict.

    If ``results.json`` already exists the run is skipped (use ``force=True``
    to redo it). If training was completed but evaluation crashed, training is
    skipped automatically and only the evaluation is repeated.
    """
    device = device or resolve_device(cfg.get("device", "auto"))
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(
        run_dir, quiet=quiet, tensorboard=bool(get(cfg, "project.tensorboard", False))
    )
    results_path = run_dir / "results.json"
    trainer_state = read_json(run_dir / "trainer_state.json", {}) or {}

    if results_path.exists() and not force and not eval_only:
        result = read_json(results_path)
        logger.info(f"[skip] existing results: {_rel(results_path)}")
        logger.close()
        return result

    seed_everything(int(cfg["seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(get(cfg, "train.allow_tf32", True))

    # `train.max_seconds` is a runtime session budget, not a hyperparameter:
    # strip it before persisting so a resumed run does not look like a config change
    saved_cfg = copy.deepcopy(cfg)
    if get(saved_cfg, "train.max_seconds") is not None:
        set_in(saved_cfg, "train.max_seconds", None)

    # never overwrite the config a run was started with (reproducibility):
    # a resume with different overrides gets its own timestamped YAML
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        if to_builtin(load_yaml(config_path)) != to_builtin(saved_cfg):
            alt = run_dir / f"config.{time.strftime('%Y%m%d-%H%M%S')}.yaml"
            dump_yaml(saved_cfg, alt)
            logger.warning(
                f"resuming with a different config; kept {config_path.name} and wrote {alt.name}"
            )
    else:
        dump_yaml(saved_cfg, config_path)
    write_json(run_dir / "env.json", environment_info(PROJECT_ROOT))

    if data is None:
        if tokenizer is None and not synthetic:
            tokenizer = get_tokenizer(
                get(cfg, "data.tokenizer", "gpt2"),
                cache_dir=get(cfg, "data.hf_cache_dir"),
            )
        data = build_dataset(cfg, tokenizer=tokenizer, log=logger.info, synthetic=synthetic)

    model = TransformerLM.from_config(cfg, vocab_size=data.vocab_size)
    logger.info(
        f"[model] {cfg['exp_name']} seed={cfg['seed']} device={device} "
        f"params={model.num_parameters(non_embedding=False):,} "
        f"(non-emb {model.num_parameters():,}) "
        f"blocks={get(cfg, 'model.n_layers')} heads={get(cfg, 'model.n_heads')} "
        f"d_model={get(cfg, 'model.d_model')} ctx={data.block_size}"
    )

    training_done = bool(trainer_state.get("completed")) and (run_dir / "best.pt").exists()
    if eval_only or (training_done and not force):
        if not training_done and eval_only:
            raise RuntimeError(
                f"--eval-only requested but {run_dir} has no completed training state"
            )
        wall_seconds = float(trainer_state.get("train_seconds", 0.0))
        logger.info("[skip] training already complete -> evaluating")
    else:
        resume_path = None
        if resume == "auto":
            candidate = run_dir / "last.pt"
            if candidate.exists() and not bool(trainer_state.get("completed")):
                resume_path = candidate
        elif resume not in (None, "never"):
            resume_path = Path(resume)
        trainer = Trainer(cfg, model, data, run_dir, device, logger, resume_from=resume_path)
        t0 = time.time()
        state = trainer.fit()
        wall_seconds = time.time() - t0
        trainer_state = state.to_dict()
        if not state.completed:
            logger.warning(
                f"training stopped early ({state.stop_reason}); "
                "no results.json written -- rerun to resume"
            )
            write_json(run_dir / "partial.json", trainer_state)
            logger.close()
            return {
                "status": "partial",
                "run_dir": _rel(run_dir),
                "run_dir_abs": str(run_dir.resolve()),
                **trainer_state,
            }

    eval_result = evaluate_run(
        cfg, model, data, run_dir, device, logger, collect_attention=True
    )

    history = trainer_state.get("history", [])
    best_val_loss = float(trainer_state.get("best_val_loss", float("nan")))

    result: Dict[str, Any] = {
        "exp_name": cfg["exp_name"],
        "attention": get(cfg, "model.attention_type"),
        "seed": int(cfg["seed"]),
        "run_dir": _rel(run_dir),
        "run_dir_abs": str(run_dir.resolve()),
        "smoke": bool(cfg.get("smoke", False)),
        "synthetic": bool(synthetic),
        "params_total": int(model.num_parameters(non_embedding=False)),
        "params_non_embedding": int(model.num_parameters()),
        "params_by_mechanism": model.num_parameters_by_mechanism(),
        "dataset": data.meta.get("dataset"),
        "tokenizer": data.meta.get("tokenizer"),
        "block_size": data.block_size,
        "batch_size": int(get(cfg, "data.batch_size", 16)),
        "n_train_tokens": data.tokens_per_epoch,
        "config": cfg,
        "train": {
            "epochs_run": int(trainer_state.get("epoch", 0)),
            "epochs_planned": int(get(cfg, "train.epochs", 0)),
            "global_step": int(trainer_state.get("global_step", 0)),
            "tokens_seen": int(trainer_state.get("tokens_seen", 0)),
            "train_seconds": float(trainer_state.get("train_seconds", wall_seconds)),
            "wall_seconds": float(wall_seconds),
            "tokens_per_sec": (
                float(trainer_state.get("tokens_seen", 0))
                / max(float(trainer_state.get("train_seconds", 0.0)), 1e-9)
            ),
            "peak_mem_mb": float(trainer_state.get("peak_mem_mb", 0.0)),
            "nan_events": int(trainer_state.get("nan_events", 0)),
            "skipped_steps": int(trainer_state.get("skipped_steps", 0)),
            "best_epoch": int(trainer_state.get("best_epoch", -1)),
            "final_train_loss": float(history[-1]["train_loss"]) if history else None,
            "stop_reason": trainer_state.get("stop_reason", ""),
            "completed": bool(trainer_state.get("completed", False)),
        },
        "valid": {
            "loss": best_val_loss,
            "ppl": perplexity(best_val_loss) if best_val_loss == best_val_loss else float("inf"),
            "final_loss": float(history[-1]["val_loss"]) if history else None,
        },
        "test": {
            "loss": eval_result["test_loss"],
            "ppl": eval_result["test_ppl"],
            "tokens": eval_result["test_tokens"],
        },
        "efficiency": eval_result["efficiency"],
        "attention_stats": {
            key: value
            for key, value in eval_result["attention"].items()
            if not isinstance(value, (np.ndarray, np.generic))
        },
        "attention_per_layer": {
            str(layer): {
                k: v for k, v in stats.items() if not isinstance(v, (dict, list))
            }
            for layer, stats in eval_result["attention"].get("per_layer", {}).items()
        },
        "temperature": eval_result.get("temperature", {}),
        "stability": stability_summary(run_dir / "metrics.csv"),
        "convergence": eval_result.get("convergence", {}),
        "history": history,
        "environment": environment_info(PROJECT_ROOT),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(results_path, result)
    logger.info(f"[done] wrote {_rel(results_path)}")
    logger.close()

    # several runs may share one process (temperature sweep / run_all):
    # release the GPU cache so the next run starts from a clean allocator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
