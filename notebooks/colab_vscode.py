"""
Colab + VS Code quick start, in ``# %%`` cells.

Why this file exists
--------------------
With VS Code connected to a Colab runtime the **kernel runs on the Colab VM**,
while your editor may be looking at local files. Local files are *not* uploaded
automatically, so this script assumes the project lives somewhere the VM can see:

* ``/content/sigmoid-attention``  (git clone in the VM), or
* ``/content/drive/MyDrive/sigmoid-attention`` (uploaded to Google Drive).

Usage
-----
* VS Code: open this file, select the **Colab** kernel (T4), then click
  "Run Cell" above each ``# %%`` marker, top to bottom.
* Terminal / plain script: ``python notebooks/colab_vscode.py`` runs every cell
  in order (full auto). Interrupting is safe: rerunning resumes finished runs.

Everything heavy is idempotent, so after a disconnect just re-run the cells.
"""

# %% [markdown]
# ## 0 · Settings — edit these
#
# | variable | meaning |
# |---|---|
# | `DRIVE_ROOT` | Drive folder used for runs/checkpoints (survives disconnects) |
# | `REPO_URL` | optional: git URL cloned into `/content/sigmoid-attention` |
# | `EPOCHS` | 10–20 per the spec |
# | `SEEDS` | 42 / 123 / 2026 |
# | `TIME_BUDGET_MIN` | stop starting new runs after N minutes; rerun to continue |

# %% 0 · Settings
import os
import subprocess
import sys
from pathlib import Path

USE_DRIVE = True
DRIVE_ROOT = "/content/drive/MyDrive/sigmoid-attention"
REPO_URL = ""                      # e.g. "https://github.com/<you>/sigmoid-attention.git"
EPOCHS = 10
SEEDS = [42, 123, 2026]
TIME_BUDGET_MIN = 220

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("settings loaded")

# %% [markdown]
# ## 0b · Helper used by every command cell
#
# Streams the child process output live (so Colab does not look frozen) and, if it
# fails, prints the **last 60 lines again** plus a pointer to the full log. This is
# what turns an opaque `CalledProcessError` into a readable traceback.

# %% 0b · run_and_stream
def run_and_stream(cmd, log_name):
    """Run a command on the Colab VM, stream it live, surface failures clearly."""
    cmd = [str(part) for part in cmd]
    log_dir = Path("/content") if Path("/content").is_dir() else Path.cwd()
    log_path = log_dir / log_name
    env = dict(os.environ, PYTHONUNBUFFERED="1")

    print("$", " ".join(cmd), flush=True)
    tail = []
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
            tail.append(line)
            if len(tail) > 400:
                del tail[:200]
        proc.wait()

    if proc.returncode != 0:
        print("\n" + "=" * 72)
        print(f"FAILED (exit {proc.returncode}) — last 60 lines:")
        print("".join(tail[-60:]))
        print(f"full log: {log_path}")
        print("=" * 72)
        raise RuntimeError(f"{Path(cmd[1]).name if len(cmd) > 1 else cmd[0]} failed")
    return proc.returncode


# %% [markdown]
# ## 1 · Is the GPU there?
# `Runtime → Change runtime type → T4 GPU` (in the Colab extension: pick a GPU
# runtime when connecting). If this prints `cuda: False`, fix that first.

# %% 1 · GPU check
import torch

print("torch:", torch.__version__)
print("cuda :", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu  : {props.name}  {total / 2**30:.1f} GiB (free {free / 2**30:.1f} GiB)")
    print("bf16 :", torch.cuda.is_bf16_supported(), "(fp16 + GradScaler otherwise)")
else:
    print("!! no GPU: reconnect with a GPU runtime before doing anything else")

# %% [markdown]
# ## 2 · Mount Drive (needed so checkpoints survive the session)
#
# A browser authorisation prompt appears inside the VS Code interactive window /
# notebook cell: open the link, copy the code back. If the cell hangs, re-run it
# with `force_remount=True`.

# %% 2 · Mount Drive
MOUNTED = False
if USE_DRIVE:
    try:
        from google.colab import drive

        drive.mount("/content/drive", force_remount=False)
        MOUNTED = Path("/content/drive/MyDrive").exists()
    except Exception as exc:  # running outside Colab, or auth cancelled
        print("Drive mount failed:", exc)

PERSISTENT = bool(USE_DRIVE and MOUNTED)
DRIVE_DIR = Path(DRIVE_ROOT) if PERSISTENT else Path("/content/sigmoid-attention-drive")
RUNS_DIR = DRIVE_DIR / "runs"
BACKUP_DIR = DRIVE_DIR / "backup"      # small artefacts only
CACHE_DIR = DRIVE_DIR / "cache"
for folder in (RUNS_DIR, BACKUP_DIR, CACHE_DIR, DRIVE_DIR / "results"):
    folder.mkdir(parents=True, exist_ok=True)

print("runs dir  :", RUNS_DIR)
print("backup dir:", BACKUP_DIR)
if PERSISTENT:
    print("=> persistent: survives Colab disconnects")
else:
    print("!" * 72)
    print("!! Drive is NOT mounted: /content is deleted when the session ends.")
    print("!! Re-run this cell and authorise the mount before starting the grid.")
    print("!" * 72)

# %% [markdown]
# ## 3 · Locate the project *on the Colab VM*
#
# Lookup order: current working directory → `/content/sigmoid-attention` →
# `DRIVE_ROOT`. If none of them contains `experiments/run_all.py`, either clone
# it (set `REPO_URL`) or upload the folder to your Drive.

# %% 3 · Locate project
def looks_like_project(path: Path) -> bool:
    return (path / "experiments" / "run_all.py").exists()


candidates = [Path.cwd(), Path("/content/sigmoid-attention"), DRIVE_DIR]
PROJECT_DIR = next((c for c in candidates if looks_like_project(c)), None)

if PROJECT_DIR is None:
    if REPO_URL:
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, "/content/sigmoid-attention"],
            check=True,
        )
        PROJECT_DIR = Path("/content/sigmoid-attention")
    else:
        raise SystemExit(
            "Project not found on the Colab VM.\n"
            "  a) upload the folder to Drive at "
            f"{DRIVE_ROOT}, or\n"
            "  b) set REPO_URL above to clone it, or\n"
            "  c) open a terminal on the VM and copy it to /content/sigmoid-attention."
        )

os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))
print("project:", PROJECT_DIR)
print("files  :", sorted(p.name for p in PROJECT_DIR.iterdir() if not p.name.startswith(".")))

# %% [markdown]
# ## 4 · Dependencies
#
# `torch` / `transformers` are already installed on Colab and satisfy the lower
# bounds, so pip does **not** reinstall them (no CUDA breakage).

# %% 4 · Install
run_and_stream([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], "pip.log")
import datasets
import pandas
import transformers
import yaml

print("deps ok:", f"transformers {transformers.__version__} | datasets {datasets.__version__}")

# %% [markdown]
# ## 5 · Throughput probe + ETA
#
# Prints the expected duration of the whole 5 × 3 grid for *this* runtime.

# %% 5 · Environment / ETA
run_and_stream(
    [sys.executable, "scripts/check_env.py", "--epochs", str(EPOCHS), "--seeds", str(len(SEEDS))],
    "check_env.log",
)

# %% [markdown]
# ## 6 · Unit tests (masking, normalisation, gradients, resume)

# %% 6 · Tests
run_and_stream([sys.executable, "-m", "pytest", "tests", "-q"], "pytest.log")

# %% [markdown]
# ## 7 · Smoke tests
#
# 7a: random tokens, no download (~2 min) — proves the whole chain.
# 7b: the spec's 150-step smoke test on real WikiText-2 (~10 min for 5 mechanisms).

# %% 7a · Pipeline test (synthetic)
run_and_stream(
    [sys.executable, "experiments/run_all.py", "--smoke", "--synthetic",
     "--seeds", "42", "--output-dir", "/content/runs_pipeline"],
    "smoke_synthetic.log",
)

# %% 7b · Smoke test on WikiText-2 (150 steps per mechanism)
run_and_stream(
    [sys.executable, "experiments/run_all.py", "--smoke", "--seeds", "42",
     "--output-dir", "/content/runs_smoke"],
    "smoke_wikitext.log",
)

# %% [markdown]
# ## 8 · Full grid: 5 mechanisms × 3 seeds
#
# Stop condition is the time budget, not completion — re-run this cell in the next
# session and it continues (finished runs are skipped, partial runs resume).

# %% 8 · Full grid
cmd = [
    sys.executable, "experiments/run_all.py",
    "--seeds", *[str(s) for s in SEEDS],
    "--epochs", str(EPOCHS),
    "--output-dir", str(RUNS_DIR),
    "--backup-dir", str(BACKUP_DIR),
    "--time-budget-min", str(TIME_BUDGET_MIN),
]
run_and_stream(cmd, "grid.log")

# %% [markdown]
# ## 9 · Temperature sensitivity sweep (fixed τ = 0.5 / 1.0 / 2.0)

# %% 9 · Temperature sweep
run_and_stream(
    [sys.executable, "experiments/temperature_sweep.py",
     "--seeds", "42", "--taus", "0.5", "1.0", "2.0", "--epochs", str(EPOCHS),
     "--output-dir", str(RUNS_DIR), "--backup-dir", str(BACKUP_DIR)],
    "temperature_sweep.log",
)

# %% [markdown]
# ## 10 · Aggregate to CSV + render the nine figures

# %% 10 · Report
run_and_stream(
    [sys.executable, "experiments/collect_results.py", "--runs", str(RUNS_DIR), "--out", "results"],
    "collect.log",
)
run_and_stream(
    [sys.executable, "visualization/make_figures.py", "--runs", str(RUNS_DIR), "--out", "results/figures"],
    "figures.log",
)


# %% [markdown]
# ## 10b · Backup / verify
#
# `--backup-dir` already copies every run's small artefacts (results.json,
# metrics.csv, attention_maps.npz, configs, logs) right after it finishes. This
# cell re-syncs idempotently (only changed files) and checks that the JSON parses.
# The backup alone is enough to rebuild all tables and figures:
# `make_figures.py --runs <BACKUP_DIR>`.

# %% 10b · Sync to Drive
run_and_stream(
    [sys.executable, "scripts/sync_results.py",
     "--runs", str(RUNS_DIR), "--dest", str(BACKUP_DIR),
     "--results-dir", "results", "--verify"],
    "sync.log",
)

# %% [markdown]
# ## 11 · Run status (use after a disconnect)

# %% 11 · Status
import json

runs = sorted(Path(RUNS_DIR).glob("*/seed*/"))
print(f"{len(runs)} run directories under {RUNS_DIR}\n")
for run in runs:
    result_file = run / "results.json"
    state_file = run / "trainer_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if result_file.exists():
        payload = json.loads(result_file.read_text())
        status = f"DONE  test_ppl={payload['test']['ppl']:.2f}"
    elif state:
        status = (
            f"partial epoch {state.get('epoch')}/{EPOCHS} "
            f"step {state.get('global_step')} ({state.get('stop_reason')})"
        )
    else:
        status = "not started"
    size_mb = sum(f.stat().st_size for f in run.glob("*.pt")) / 2**20
    print(f"{run.parent.name:<22} seed{run.name.replace('seed', ''):<6} {status:<52} ckpt {size_mb:6.0f} MB")
