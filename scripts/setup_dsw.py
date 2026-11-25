#!/usr/bin/env python
"""One-shot bootstrap for an Alibaba Cloud PAI-DSW instance (Aliyun "DSW lab").

What it does
------------
1. reports the runtime (Colab / PAI-DSW / local), GPU, torch and the persistent
   workspace (``/mnt/workspace`` on DSW);
2. ``--install``: installs only the *missing* python packages (never upgrades or
   reinstalls torch -- a DSW GPU image already ships a CUDA build);
3. configures the Hugging Face mirror (``HF_ENDPOINT=https://hf-mirror.com``)
   because ``huggingface.co`` is not reachable from mainland China, and points
   ``HF_HOME`` at the project cache so downloads survive a reboot;
4. ``--download``: downloads the GPT-2 tokenizer + WikiText-2 **once** and writes
   the tokenised ``cache/*.npy`` files, so the 15-run grid starts immediately;
5. creates ``runs/ backup/ results/ cache/`` and prints the exact commands to
   run next.

Usage
-----
    python scripts/setup_dsw.py                 # check only (fast, no network)
    python scripts/setup_dsw.py --install       # pip install missing packages
    python scripts/setup_dsw.py --install --download   # full bootstrap
    python scripts/setup_dsw.py --pip-index https://mirrors.aliyun.com/pypi/simple/

Inside a notebook, run the same file with ``!python scripts/setup_dsw.py ...``,
or just use ``notebooks/dsw_quickstart.ipynb`` which calls it for you.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.env import (  # noqa: E402
    DEFAULT_HF_MIRROR,
    cloud_runtime,
    configure_hf_home,
    configure_hf_mirror,
    dsw_workspace,
    environment_info,
    is_dsw,
    is_persistent_path,
    persistence_warning,
    persistent_workdir,
    resolve_device,
)

#: import name -> pip requirement (torch is deliberately absent)
REQUIRED = {
    "yaml": "PyYAML",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "tqdm": "tqdm",
    "pytest": "pytest",
    "datasets": "datasets",
    "transformers": "transformers",
}
OPTIONAL = {"tensorboard": "tensorboard"}

#: mirrors that work from Aliyun; the internal one is faster inside Aliyun ECS/DSW
PIP_MIRROR_INTERNAL = "https://mirrors.cloud.aliyuncs.com/pypi/simple/"
PIP_MIRROR_PUBLIC = "https://mirrors.aliyun.com/pypi/simple/"


def installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def pip_install(requirements: list[str], index_url: str | None = None) -> bool:
    """pip install with an automatic internal -> public mirror fallback."""
    if not requirements:
        return True
    tried: list[str] = []
    candidates = [index_url] if index_url else []
    if not index_url and is_dsw():
        candidates = [PIP_MIRROR_INTERNAL, PIP_MIRROR_PUBLIC]
    elif not index_url:
        candidates = [PIP_MIRROR_PUBLIC]
    for candidate in [*candidates, None]:
        cmd = [sys.executable, "-m", "pip", "install", "-q", *requirements]
        if candidate:
            host = candidate.split("//", 1)[-1].split("/", 1)[0]
            cmd += ["-i", candidate, "--trusted-host", host]
        print("$", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode == 0:
            return True
        tried.append(candidate or "default PyPI")
    # last resort: `uv pip` works even in venvs created without pip (uv venv)
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, *requirements]
        print("$", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode == 0:
            return True
    print(f"[setup] pip failed with: {', '.join(tried)}")
    return False


def download_data(log=print) -> bool:
    """Download tokenizer + WikiText-2 and pre-tokenise the cache."""
    from data import build_dataset
    from utils.config import load_yaml, resolve_path

    cfg = load_yaml(PROJECT_ROOT / "configs" / "base.yaml")
    cache_dir = resolve_path(cfg.get("project", {}).get("cache_dir", "cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        bundle = build_dataset(cfg, log=log)
    except Exception as exc:
        log(f"[setup] data download failed: {type(exc).__name__}: {exc}")
        return False
    log(f"[setup] data ready: {bundle.describe()}")
    log(f"[setup] token cache: {cache_dir}")
    return True


def print_header() -> None:
    info = environment_info(PROJECT_ROOT)
    print("=" * 72)
    print("Alibaba Cloud PAI-DSW bootstrap" if is_dsw() else "environment bootstrap")
    print("=" * 72)
    print(f"  runtime            {cloud_runtime()}")
    if dsw_workspace() is not None:
        print(f"  DSW workspace      {dsw_workspace()}  (persistent)")
    print(f"  project            {PROJECT_ROOT}")
    print(f"  python             {info.get('python')}")
    print(f"  torch              {info.get('torch')}")
    print(f"  cuda               {info.get('cuda_available')}  (torch cuda {info.get('cuda_version')})")
    if info.get("cuda_available"):
        device = resolve_device("auto")
        print(f"  device             {device}")
        print(
            f"  gpu                {info.get('gpu_name')}  "
            f"{info.get('gpu_total_memory_gb')} GiB  capability {info.get('gpu_capability')}"
        )
        try:
            import torch

            print(f"  bf16 supported     {torch.cuda.is_bf16_supported()}")
        except Exception:  # pragma: no cover
            pass
    warning = persistence_warning(PROJECT_ROOT)
    if warning:
        print("\n" + "!" * 72)
        print("[WARNING] " + warning)
        print("!! Move/copy the project under the persistent workspace before a long run.")
        print("!" * 72 + "\n")
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 2**30
    print(f"  disk free          {free_gb:.1f} GiB")
    print("=" * 72)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--install", action="store_true", help="pip install missing packages")
    parser.add_argument(
        "--download",
        action="store_true",
        help="download tokenizer + WikiText-2 and build the token cache",
    )
    parser.add_argument("--pip-index", default=None, help="custom pip index URL")
    parser.add_argument("--hf-endpoint", default=None, help=f"HF mirror (default {DEFAULT_HF_MIRROR})")
    parser.add_argument(
        "--no-mirror", action="store_true", help="do not switch HF_ENDPOINT to the China mirror"
    )
    args = parser.parse_args(argv)

    # 0) Hugging Face mirror FIRST: huggingface_hub reads HF_ENDPOINT at import
    #    time, and print_header() imports transformers to report versions.
    if args.no_mirror:
        endpoint = os.environ.get("HF_ENDPOINT")
    else:
        endpoint = configure_hf_mirror(args.hf_endpoint, log=print)
    if configure_hf_home(PROJECT_ROOT, log=print) is None and not os.environ.get("HF_HOME"):
        hf_home = PROJECT_ROOT / "cache" / "hf"
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "cache" / "mpl"))

    print_header()

    print(f"  HF_ENDPOINT        {endpoint or 'https://huggingface.co (unset)'}")
    print(f"  HF_HOME            {os.environ.get('HF_HOME')}")
    print("=" * 72)

    # 2) dependencies -------------------------------------------------------
    missing = {module: package for module, package in REQUIRED.items() if not installed(module)}
    if missing:
        print(f"[setup] missing packages: {', '.join(sorted(missing.values()))}")
        if args.install:
            if not pip_install(sorted(set(missing.values())), args.pip_index):
                print("[setup] install failed -- see the pip output above")
                return 2
            print("[setup] dependencies installed")
        else:
            print("[setup] re-run with --install (or `pip install -r requirements.txt`)")
    else:
        print("[setup] all required packages are present")

    if not installed("torch"):
        print(
            "[setup] !! torch is missing. A PAI-DSW GPU image normally ships it; "
            "otherwise install a CUDA build matching the image, e.g.\n"
            "        pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )
        return 2

    # 3) directories --------------------------------------------------------
    for name in ("runs", "runs_smoke", "backup", "results", "cache"):
        (PROJECT_ROOT / name).mkdir(parents=True, exist_ok=True)
    print("[setup] directories ready: runs/ backup/ results/ cache/")

    # 4) optional one-time data download ------------------------------------
    if args.download:
        if missing and not args.install:
            print("[setup] --download needs the missing packages; re-run with --install")
            return 2
        if not download_data():
            return 3

    # 5) next steps ---------------------------------------------------------
    if is_persistent_path(PROJECT_ROOT):
        out_root = PROJECT_ROOT
    else:
        out_root = persistent_workdir() / "sigmoid-atten"
    out_dir = out_root / "runs"
    print("\nNext steps")
    print("-" * 72)
    print("  notebook : open notebooks/dsw_quickstart.ipynb and run the cells top to bottom")
    print("  tests    : python -m pytest tests -q")
    print("  smoke    : python experiments/run_all.py --smoke --seeds 42 --output-dir runs_smoke")
    print(
        "  grid     : python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \\\n"
        f"                 --output-dir {out_dir} --backup-dir {out_root / 'backup'} \\\n"
        "                 --time-budget-min 240"
    )
    print("  figures  : python experiments/collect_results.py --runs <runs> --out results")
    print("             python visualization/make_figures.py --runs <runs> --out results/figures")
    print("-" * 72)
    if not is_dsw():
        print("[setup] note: not running on PAI-DSW; mirrors were applied only when relevant.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
