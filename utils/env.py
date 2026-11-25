"""Reproducibility, device and mixed-precision helpers."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# seeding
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> int:
    """Seed python / numpy / torch (CPU + CUDA)."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # NOTE: full determinism (*use_deterministic_algorithms*) is available but
        # can make some CUDA kernels error out; it is opt-in via config.
    else:
        torch.backends.cudnn.benchmark = True
    return seed


def get_rng_state() -> Dict[str, Any]:
    """Capture RNG states so a resumed run continues the same random stream."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# --------------------------------------------------------------------------- #
# device / dtype
# --------------------------------------------------------------------------- #
def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto`` to cuda > mps > cpu."""
    requested = (requested or "auto").lower()
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp(device: torch.device, requested: str = "auto") -> Tuple[torch.dtype, bool]:
    """Return ``(autocast_dtype, use_autocast)``.

    * ``auto`` -> bf16 when the GPU supports it, else fp16, else fp32.
    * fp16 on CUDA requires a ``GradScaler`` (handled by the trainer).
    """
    requested = (requested or "auto").lower()
    if device.type != "cuda":
        return torch.float32, False

    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    if requested in ("auto", "bf16"):
        if bf16_ok:
            return torch.bfloat16, True
        if requested == "bf16":
            print("[env] bf16 requested but not supported -> falling back to fp16")
    if requested in ("auto", "fp16"):
        return torch.float16, True
    if requested in ("fp32", "float32", "none"):
        return torch.float32, False
    raise ValueError(f"unknown dtype setting: {requested!r}")


def autocast_context(device: torch.device, amp_dtype: torch.dtype, enabled: bool):
    """Return an autocast context manager (or a no-op context)."""
    if not enabled or amp_dtype == torch.float32:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def make_grad_scaler(device: torch.device, amp_dtype: torch.dtype, enabled: bool):
    """GradScaler is only needed (and only valid) for fp16 CUDA training."""
    use_scaler = bool(enabled and amp_dtype == torch.float16)
    try:  # torch >= 2.4 API
        return torch.amp.GradScaler(device.type, enabled=use_scaler)
    except TypeError:  # pragma: no cover - torch 2.0-2.3 fallback
        return torch.cuda.amp.GradScaler(enabled=use_scaler)


# --------------------------------------------------------------------------- #
# cloud runtimes (Google Colab / Alibaba Cloud PAI-DSW) and persistence
# --------------------------------------------------------------------------- #
COLAB_DRIVE = Path("/content/drive")
# PAI-DSW mounts the instance's working directory (usually a NAS) here; both
# paths are documented as persistent.  /mnt/data_nas is an explicit NAS dataset.
DSW_WORKSPACES = (Path("/mnt/workspace"), Path("/home/admin/workspace"))
DSW_DATA_MOUNTS = (Path("/mnt/data_nas"),)

#: Hugging Face mirror that works from mainland-China clouds (Aliyun DSW).
DEFAULT_HF_MIRROR = "https://hf-mirror.com"


def is_colab() -> bool:
    """True when running on a Google Colab runtime (kernel or subprocess)."""
    try:
        import google.colab  # noqa: F401

        return True
    except Exception:
        return COLAB_DRIVE.exists() and Path("/content").exists()


def is_dsw() -> bool:
    """True when running on an Alibaba Cloud PAI-DSW instance.

    DSW injects ``DSW_*`` environment variables (e.g. ``DSW_REGION``) and, by
    default, uses ``/mnt/workspace`` as the (persistent) working directory.
    """
    if any(os.environ.get(key) for key in ("DSW_REGION", "DSW_INSTANCE_ID", "DSW_USER_ID")):
        return True
    return dsw_workspace() is not None


def cloud_runtime() -> str:
    """One of ``"colab"``, ``"pai-dsw"`` or ``"local"``."""
    if is_colab():
        return "colab"
    if is_dsw():
        return "pai-dsw"
    return "local"


def drive_mounted() -> bool:
    """True when Google Drive is actually mounted (not just the mount point)."""
    return Path("/content/drive/MyDrive").exists()


def dsw_workspace() -> Path | None:
    """The persistent DSW working directory, or ``None`` when not on DSW."""
    for candidate in DSW_WORKSPACES:
        if candidate.is_dir():
            return candidate
    return None


def persistent_roots() -> Tuple[Path, ...]:
    """Directories whose contents survive a stopped/released cloud instance."""
    roots: list[Path] = []
    if is_colab():
        roots.append(COLAB_DRIVE)
    if is_dsw():
        roots.extend(p for p in DSW_WORKSPACES + DSW_DATA_MOUNTS if p.exists())
    return tuple(roots)


def persistent_workdir(fallback: str | Path | None = None) -> Path:
    """A sensible directory for ``runs/`` on this runtime.

    Colab -> the Drive mount, DSW -> ``/mnt/workspace``, otherwise ``fallback``
    (or the current directory).
    """
    runtime = cloud_runtime()
    if runtime == "colab":
        if drive_mounted():
            return Path("/content/drive/MyDrive")
    elif runtime == "pai-dsw":
        workspace = dsw_workspace()
        if workspace is not None:
            return workspace
    return Path(fallback) if fallback is not None else Path.cwd()


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def is_persistent_path(path: str | Path) -> bool:
    """True when ``path`` survives the end of this cloud session.

    On a local machine every path is persistent; on Colab only the Drive mount
    is; on DSW only the workspace / NAS mounts are.
    """
    resolved = Path(path).expanduser().resolve()
    roots = persistent_roots()
    if not roots:
        return cloud_runtime() == "local"
    return any(_is_under(resolved, root.resolve()) for root in roots)


def persistence_warning(output_dir: str | Path) -> str | None:
    """Return a loud warning when outputs would be lost with the cloud VM."""
    runtime = cloud_runtime()
    if runtime == "local":
        return None
    if is_persistent_path(output_dir):
        return None
    if runtime == "colab":
        mounted = "Drive is mounted" if drive_mounted() else "Drive is NOT mounted"
        return (
            f"`{output_dir}` is on the Colab VM's ephemeral disk ({mounted}). "
            "Everything there disappears when the session ends.\n"
            "  -> use --output-dir /content/drive/MyDrive/sigmoid-attention/runs, or\n"
            "  -> add --backup-dir /content/drive/MyDrive/sigmoid-attention/backup "
            "to keep results.json / metrics.csv / figures."
        )
    workspace = dsw_workspace() or Path("/mnt/workspace")
    return (
        f"`{output_dir}` is outside the persistent DSW workspace ({workspace}). "
        "It is lost when the instance is released or replaced.\n"
        f"  -> use --output-dir {workspace}/sigmoid-atten/runs, or\n"
        f"  -> add --backup-dir {workspace}/sigmoid-atten/backup "
        "to keep results.json / metrics.csv / figures."
    )


# --------------------------------------------------------------------------- #
# Hugging Face mirror (mainland-China clouds cannot reach huggingface.co)
# --------------------------------------------------------------------------- #
def configure_hf_mirror(
    endpoint: str | None = None,
    log=None,
) -> str | None:
    """Point ``huggingface_hub`` at a mirror before it is imported.

    Priority: ``endpoint`` argument > an already-set ``$HF_ENDPOINT`` >
    ``$SIGMOID_ATTEN_HF_ENDPOINT`` > :data:`DEFAULT_HF_MIRROR` on PAI-DSW.

    ``huggingface_hub`` reads ``HF_ENDPOINT`` at import time, so call this before
    importing ``transformers`` / ``datasets`` (``data/__init__.py`` does).
    """
    chosen = endpoint or os.environ.get("HF_ENDPOINT")
    if not chosen:
        chosen = os.environ.get("SIGMOID_ATTEN_HF_ENDPOINT")
    if not chosen and is_dsw():
        chosen = DEFAULT_HF_MIRROR
    if not chosen:
        return None
    os.environ["HF_ENDPOINT"] = chosen.rstrip("/")
    if log:
        log(f"[env] HF_ENDPOINT={os.environ['HF_ENDPOINT']} (China mirror)")
    return os.environ["HF_ENDPOINT"]


def configure_hf_home(project_root: str | Path | None = None, log=None) -> str | None:
    """Keep Hugging Face downloads inside the project on PAI-DSW.

    ``/root/.cache`` is wiped when a DSW instance is replaced; putting the
    tokenizer/dataset cache under ``<project>/cache/hf`` makes the one-time
    download survive, just like the tokenised ``.npy`` cache.
    """
    current = os.environ.get("HF_HOME")
    if current:
        return current
    if not is_dsw() or project_root is None:
        return None
    hf_home = Path(project_root).expanduser() / "cache" / "hf"
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    if log:
        log(f"[env] HF_HOME={hf_home} (persistent on DSW)")
    return os.environ["HF_HOME"]


# --------------------------------------------------------------------------- #
# environment reporting
# --------------------------------------------------------------------------- #
def _git_revision(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def environment_info(root: str | Path | None = None) -> Dict[str, Any]:
    """Snapshot of the runtime, saved next to every run for reproducibility."""
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "git_revision": _git_revision(Path(root)) if root else "unknown",
        "runtime": cloud_runtime(),
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
    }
    workspace = dsw_workspace()
    if workspace is not None:
        info["dsw_workspace"] = str(workspace)
    try:
        import transformers  # noqa: WPS433

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    try:
        import datasets  # noqa: WPS433

        info["datasets"] = datasets.__version__
    except Exception:
        info["datasets"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_gb": round(props.total_memory / 2**30, 2),
                "gpu_capability": f"{props.major}.{props.minor}",
                "cudnn": torch.backends.cudnn.version(),
            }
        )
    return info


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=str)
    os.replace(tmp, path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
