"""YAML configuration helpers.

The whole project is driven by a nested ``dict`` config that is assembled from

1. ``configs/base.yaml``            (architecture / optimiser / data defaults)
2. ``configs/experiments/<exp>.yaml`` (optional experiment specific overrides)
3. CLI overrides of the form ``--set train.epochs=2 model.dropout=0.0``
4. CLI conveniences such as ``--epochs`` / ``--batch-size`` / ``--smoke``

Everything is plain YAML so that a run can be reproduced from the saved
``config.yaml`` alone.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# loading / merging
# --------------------------------------------------------------------------- #
def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dict (empty file -> empty dict)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, Mapping):
        raise TypeError(f"{path} must contain a YAML mapping at the top level")
    return dict(data)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


_FLOAT_RE = None


def _parse_value(text: str) -> Any:
    """Parse a CLI value using YAML rules (ints, floats, bools, lists, null).

    PyYAML only accepts floats with a decimal point in scientific notation
    (``1.0e-4``), so plain ``1e-4`` is additionally tried as a float.
    """
    global _FLOAT_RE
    try:
        value = yaml.safe_load(text)
    except Exception:  # pragma: no cover - yaml.safe_load rarely fails
        return text
    if isinstance(value, str):
        if _FLOAT_RE is None:
            import re as _re

            _FLOAT_RE = _re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
        if _FLOAT_RE.match(text.strip()):
            try:
                return float(text)
            except ValueError:  # pragma: no cover
                return text
    return value


def set_in(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set ``cfg[a][b][c] = value`` for ``dotted_key='a.b.c'``."""
    keys = dotted_key.split(".")
    node: Dict[str, Any] = cfg
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[keys[-1]] = value


def get(cfg: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read ``cfg[a][b][c]`` for ``dotted_key='a.b.c'``."""
    node: Any = cfg
    for key in dotted_key.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def set_default(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a value only when the key is missing (or ``None``)."""
    if get(cfg, dotted_key) is None:
        set_in(cfg, dotted_key, value)


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str] | None) -> Dict[str, Any]:
    """Apply ``key.path=value`` strings (as passed through ``--set``)."""
    for raw in overrides or []:
        if "=" not in raw:
            raise ValueError(f"override must look like key.path=value, got {raw!r}")
        key, value = raw.split("=", 1)
        set_in(cfg, key.strip(), _parse_value(value.strip()))
    return cfg


def dump_yaml(cfg: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(to_builtin(cfg), fh, sort_keys=False, allow_unicode=True)


def to_builtin(obj: Any) -> Any:
    """Convert numpy / Path containers into plain python for YAML/JSON dumps."""
    if isinstance(obj, Mapping):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:  # pragma: no cover
            return obj
    return obj


def flatten(cfg: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested config into ``{"a.b.c": value}`` (useful for CSV rows)."""
    flat: Dict[str, Any] = {}
    for key, value in cfg.items():
        full = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten(value, full))
        else:
            flat[full] = value
    return flat


def load_experiment_config(
    config_path: str | Path,
    experiment_yaml: str | Path | None = None,
    overrides: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Load base + optional experiment YAML + CLI overrides."""
    cfg = load_yaml(config_path)
    if experiment_yaml:
        cfg = deep_merge(cfg, load_yaml(experiment_yaml))
    cfg = apply_overrides(cfg, overrides)
    return cfg


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    """Resolve a possibly relative path against the project root."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (Path(root) if root is not None else PROJECT_ROOT) / path
