# Sigmoid Attention vs Softmax — a controlled comparison

A small, fully reproducible PyTorch framework that trains **five causal multi-head
attention mechanisms** in otherwise *identical* decoder-only Transformer language
models on WikiText-2, and reports language-modelling quality, training stability,
computational efficiency and attention-distribution statistics.

Built for a **single 16 GB GPU** — Google Colab Free (T4) or an Alibaba Cloud
**PAI-DSW** GPU instance: mixed precision, ~4 GB peak memory, per-epoch
checkpoints, resumable runs and a `--time-budget-min` switch so a multi-hour
experiment grid can be split across several sessions.

> **No result in this repository is fabricated.** `results/` only ever contains
> artefacts produced by actually running the code. Run the grid first, then the
> figures; the README deliberately does not quote PPL numbers.

---

## 1. The five mechanisms

With `S = Q Kᵀ / √d_k` and an additive causal mask `M` (`0` on/below the diagonal,
`-10000` above it):

| # | `--attention` | weights | notes |
|---|---------------|---------|-------|
| 0 | `softmax` | `A = softmax(S + M)` | baseline |
| 1 | `sigmoid` | `A = sigmoid(S + M)` | **not** normalised — rows do not sum to 1 |
| 2 | `normalized_sigmoid` | `A = G / (Σ_k G + ε)`, `G = sigmoid(S + M)` | normalised over valid causal keys only |
| 3 | `temperature_sigmoid` | `A = sigmoid((S + M)/τ) / (Σ + ε)` | one τ per head; learnable `τ = softplus(w)` (clamped ≥ 0.05) or fixed 0.5 / 1.0 / 2.0 |
| 4 | `gated_sigmoid` | `A` as #3, output `(R ⊙ A) V` | `R = sigmoid(Q W_g + b_g)`, per head, per query position; separate learnable branch |

Because `sigmoid(-10000)` underflows to exactly `0.0` in fp32/fp16/bf16, masked
(future) positions get **exactly zero** weight, and the normaliser automatically
sums over valid positions only. This is asserted in `tests/test_attention.py`
(`torch.equal(..., 0)`), not just `allclose`.

All five share the same `q_proj / k_proj / v_proj / out_proj` layout and the same
builder, so FLOPs/s are comparable. The only extra parameters are `n_heads`
temperatures (Exp 3) and `n_heads × d_head + n_heads` gate parameters (Exp 4) —
printed as `params_by_mechanism` in every `results.json`.

### Architecture (identical for every run)

| item | value |
|---|---|
| layers / heads / d_model / d_head | 4 / 4 / 256 / 64 |
| FFN | 1024, GELU |
| context | 256 tokens |
| dropout (residual, attention, embedding) | 0.1 |
| normalisation | pre-LN (`LayerNorm`, ε = 1e-5) |
| positional encoding | learned (sinusoidal available via config) |
| LM head | tied to the token embedding |
| parameters | 16.1 M total, 3.16 M non-embedding |
| optimiser | AdamW, lr 3e-4, β = (0.9, 0.95), wd 0.01 (no decay on 1-D params) |
| batch / schedule | 16 sequences × 256 tokens, 100-step warmup + cosine decay, grad-clip 1.0 |
| precision | bf16 (T4 → fp16 + `GradScaler`) automatic, TF32 enabled |

---

## 2. Quick start: Google Colab Free / Alibaba Cloud PAI-DSW

### Colab Free

1. Open `notebooks/colab_quickstart.ipynb` in Colab, `Runtime → Change runtime type → T4 GPU`.
2. Upload the project folder to `MyDrive/sigmoid-atten` (or clone it with `REPO_URL`).
3. Run the cells in order. Everything is idempotent: after a disconnect, re-run the
   same cell and finished runs are skipped, interrupted runs resume from `last.pt`.

The notebook runs: GPU check → deps → env/throughput probe → unit tests →
synthetic pipeline test → 150-step real-data smoke test → full grid →
temperature sweep → CSV + figures.

### VS Code connected to a Colab runtime

With VS Code + the Google **Colab** extension the *kernel runs on the Colab VM*,
but your editor may be looking at local files. The cell source is sent to the VM,
so any file-system path / `!` command / `subprocess` call executes **on the VM** —
local files are not uploaded automatically. Therefore the project must exist on
the VM, in one of these places:

* `/content/sigmoid-attention` — cloned on the VM (`git clone`, set `REPO_URL`), or
* `/content/drive/MyDrive/sigmoid-attention` — the Drive copy (Drive for Desktop
  keeps it in sync with your Mac while you edit), or
* the folder VS Code has open **if** it is a remote folder of the VM.

Use [`notebooks/colab_vscode.py`](notebooks/colab_vscode.py): open it in VS Code,
pick the Colab kernel (GPU runtime), and run the `# %%` cells top to bottom. It
does mount → locate project → pip → throughput/ETA → tests → smoke → grid →
sweep → figures → status, using `os.chdir` + `subprocess` (no IPython magics), so
the same file also works as a plain script (`python notebooks/colab_vscode.py`).

Practical notes:

* Authorise the Drive mount in the interactive window; if it hangs, re-run with
  `force_remount=True`.
* A Colab runtime is disposable: after reconnecting, re-run cells 1–5 (mount, path,
  pip) and then the grid cell — it resumes automatically.
* Keep artifacts out of a mirrored Drive folder if you use "Mirror" mode for
  Desktop sync: set `DRIVE_ROOT` to a separate Drive directory (e.g.
  `MyDrive/colab-runs`) so 4 GB of checkpoints are not downloaded to your Mac, or
  use Drive's "Stream files" mode.
* If the cells report "Project not found on the Colab VM", the code is only on
  your Mac — clone it or copy it to Drive first.

### Alibaba Cloud PAI-DSW (阿里云 DSW Lab)

DSW gives you a JupyterLab IDE at
`https://dsw-gateway-<region>.data.aliyun.com/dsw-<id>/lab`; the instance's
working directory `/mnt/workspace` is **persistent** (it survives a stop/restart
of the instance), and there is no Google Drive to mount. Everything below runs
from JupyterLab's Terminal or from notebook cells.

1. **Put the project under `/mnt/workspace`** (upload the zip in JupyterLab's file
   browser, then in a terminal):

   ```bash
   cd /mnt/workspace
   unzip sigmoid-atten-dsw.zip          # -> /mnt/workspace/sigmoid-atten
   cd sigmoid-atten
   ```

2. **Open `notebooks/dsw_quickstart.ipynb`** and run the cells top to bottom. It
   checks the GPU, installs only the missing packages, switches Hugging Face to
   the `hf-mirror.com` mirror, pre-downloads and pre-tokenises WikiText-2, runs
   the tests/smoke tests, then the 15-run grid with a resumable time budget.

3. **Or from a shell** (same steps, explicit):

   ```bash
   cd /mnt/workspace/sigmoid-atten
   python scripts/setup_dsw.py --install --download     # deps + mirror + token cache

   python -m pytest tests -q
   python experiments/run_all.py --smoke --seeds 42 --output-dir runs_smoke

   python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \
       --output-dir /mnt/workspace/sigmoid-atten/runs \
       --backup-dir /mnt/workspace/sigmoid-atten/backup \
       --time-budget-min 240

   python experiments/collect_results.py --runs runs --out results
   python visualization/make_figures.py --runs runs --out results/figures
   ```

DSW-specific notes:

* **GPU is auto-detected** (`bf16` → `fp16` + `GradScaler` → `fp32`); pick a GPU
  spec in the DSW console if `torch.cuda.is_available()` is `False`.
* **Network:** `huggingface.co` is unreachable from mainland China. On DSW the
  code sets `HF_ENDPOINT=https://hf-mirror.com` automatically (override with
  `--hf-endpoint`); pip uses the Aliyun mirror, `--pip-index` to override.
  `HF_HOME` points at `<project>/cache/hf`, so the tokenizer/dataset download
  happens once and is reused after a restart.
* **Persistence:** keep `--output-dir` and `--backup-dir` under `/mnt/workspace`.
  Every entry point warns (`utils.env.persistence_warning`) when a path is
  outside it; `--backup-dir` copies the small report-critical artefacts after
  every run, so tables/figures can be rebuilt even if checkpoints are lost.
* **Session budget:** DSW instances also stop; `--time-budget-min` stops cleanly
  between runs and a re-run resumes from `last.pt`.
* Checkpoints are ~260 MB/run ⇒ ~4 GB for the whole grid; `DONE` runs can drop
  `last.pt`.

### Or from a shell

```bash
pip install -r requirements.txt
python -m pytest tests -q                        # ~20 s on CPU

# fast plumbing test (random tokens, no download)
python experiments/run_all.py --smoke --synthetic --seeds 42 --output-dir runs_pipeline

# official smoke test: 150 optimizer steps per mechanism on WikiText-2
python experiments/run_all.py --smoke --seeds 42 --output-dir runs_smoke

# full grid, 5 mechanisms x 3 seeds, 10 epochs
python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \
    --output-dir /content/drive/MyDrive/sigmoid-atten/runs --time-budget-min 220

python experiments/temperature_sweep.py --seeds 42 --taus 0.5 1.0 2.0 --epochs 10 \
    --output-dir /content/drive/MyDrive/sigmoid-atten/runs

python experiments/collect_results.py --runs runs --out results
python visualization/make_figures.py --runs runs --out results/figures
```

Phase 8 (WikiText-103 scalability, 1 epoch on a 20 M-token subset, 1 seed):

```bash
python experiments/run_all.py --experiment-config configs/experiments/wikitext103.yaml \
    --seeds 42 --epochs 1 --output-dir runs_wt103 --time-budget-min 240
```

The tokeniser stops after `data.max_train_tokens`, so the 100 M-token WikiText-103
corpus is never fully materialised in RAM (the raw download is still ~0.5 GB).

Single run, any mechanism, any seed:

```bash
python experiments/run_experiment.py --attention normalized_sigmoid --seed 123
python experiments/run_experiment.py --attention gated_sigmoid --seed 123 --epochs 2
python experiments/run_experiment.py --attention softmax --set train.lr=1e-4 --set model.dropout=0.0
python experiments/run_experiment.py --attention temperature_sigmoid \
    --set model.attn.learnable_temperature=false --set model.attn.temperature=0.5
python experiments/run_experiment.py --attention softmax --eval-only      # re-do evaluation only
```

### Runtime on a free T4

| stage | time |
|---|---|
| one run (10 epochs ≈ 5.9 k steps, 24 M tokens) | ~8–15 min |
| 15-run grid (5 × 3 seeds) | ~2.5–4 h (**1–2 sessions**) |
| 150-step smoke test × 5 mechanisms | ~10 min |
| temperature sweep (3 τ × 1 seed) | ~30–45 min |
| disk per run | `last.pt` 195 MB + `best.pt` 65 MB (≈ 4 GB for the grid) |

Measure your own numbers with `python scripts/check_env.py` (prints the runtime,
persistence status, tokens/s and an ETA for the whole grid).

---

## 3. Layout

```
configs/                base.yaml + per-experiment YAMLs (softmax, sigmoid, ...)
  experiments/
data/                   WikiText download, GPT-2 tokenisation, packing, batching
  wikitext.py           cache → uint16 token arrays → [n, block_size+1] blocks
  batching.py           deterministic epoch shuffling, x/y shift, no padding
  synthetic.py          random tokens for pipeline tests
models/
  attention.py          BaseCausalSelfAttention + the five variants, registry
  transformer.py        pre-LN block, MLP, positional encodings, TransformerLM
training/
  trainer.py            AMP, grad accumulation/clip, eval, checkpoints, resume
  schedulers.py         AdamW param groups, warmup + cosine
  checkpoint.py         atomic save/load (weights-only "best.pt" option)
evaluation/
  metrics.py            token-weighted CE, perplexity
  evaluate_run.py       test loss, efficiency, attention stats, convergence step
  attention_stats.py    entropy / sparsity / row mass / head diversity
  efficiency.py         forward & backward latency, tokens/s, peak memory (CUDA events)
experiments/
  run_experiment.py     one (mechanism, seed)
  run_all.py            the 5 × 3 grid, idempotent + time budget
  temperature_sweep.py  fixed τ ∈ {0.5, 1, 2}
  collect_results.py    results.json → runs.csv / summary.csv / summary.md
  runner.py             shared config assembly + run orchestration
visualization/
  plots.py              the nine figures
  make_figures.py       CLI
notebooks/
  colab_quickstart.ipynb  Google Colab (Drive mount)
  dsw_quickstart.ipynb    Aliyun PAI-DSW (/mnt/workspace, HF mirror, one-shot setup)
scripts/
  setup_dsw.py          DSW bootstrap: missing packages, mirrors, token cache, dirs
  check_env.py          environment + persistence + throughput + ETA probe
  sync_results.py       idempotent copy of small artefacts to a persistent dir
tests/                  pytest suite (masking, gradients, packing, resume, env, ...)
```

> Note: the spec's `datasets/` directory is called `data/` here so the local
> package can never shadow the Hugging Face `datasets` library on `sys.path`.

---

## 4. Data pipeline

* `datasets.load_dataset("Salesforce/wikitext", name="wikitext-2-raw-v1")`, official
  `train` / `validation` / `test` splits, never mixed.
* GPT-2 BPE tokenizer (`transformers`, tokenizer only — **no pretrained weights**);
  `<|endoftext|>` appended after every document.
* Tokenised splits are cached as `uint16` `.npy` under `data.cache_dir`
  (2.4 M / 0.25 M / 0.29 M tokens for WikiText-2), keyed by
  `(dataset, tokenizer, eos, token-limit)`.
* **Packing:** the flat stream becomes overlapping blocks of `block_size + 1`
  tokens (stride = `block_size`), so `x = block[:-1]`, `y = block[1:]`; every token
  is a target exactly once, no padding, no cross-split leakage, no gaps at block
  borders.
* **Epochs** are well defined: one pass = one permutation of all blocks, seeded by
  `seed` + epoch index, so data order is reproducible and identical across the five
  mechanisms for a given seed.

---

## 5. Checkpoints, resume, and the cloud session budget

Every run directory (`<runs>/<exp_name>/seed<seed>/`) contains:

| file | content |
|---|---|
| `config.yaml` | resolved config (the only thing needed to reproduce) |
| `env.json` | python/torch/CUDA/GPU versions, git revision |
| `train.log` | human-readable log |
| `metrics.csv` | per-log-step train metrics + per-epoch validation |
| `trainer_state.json` | epoch, global step, best val, history, timings, NaN counters |
| `last.pt` | model + AdamW + scheduler + scaler + RNG (resume point) |
| `best.pt` | weights-only best-validation checkpoint (evaluation source) |
| `eval.json` | test/efficiency/attention results for the best checkpoint |
| `attention_maps.npz` | heatmaps `[layers, heads, T, T]` + token strings |
| `results.json` | everything above, flattened for aggregation |

* Saves are atomic (`tmp` + `os.replace`), so a killed session cannot corrupt a checkpoint.
* `--resume auto` (default) resumes from `last.pt`; `--resume never` starts fresh;
  `--resume <path>` uses an explicit file.
* `train.max_seconds` (set automatically by `--time-budget-min`) stops training
  **between steps**, writes `last.pt`, marks the run `completed=false`, and does not
  write `results.json` — the next invocation resumes it.
* `train.max_steps` (used by `--smoke`) is a deliberate budget and *does* count as
  completed.
* `train.checkpoint_every_epochs: 1` (default) writes `last.pt` each epoch; raise it
  to 2–3 if Drive writes are slow.

---

### 5b. Backups that survive a disconnect

If the runs directory is on the ephemeral VM disk (`/content` on Colab, anything
outside `/mnt/workspace` on DSW), stopping/releasing the instance takes the
checkpoints **and** the results with it. Two mechanisms protect you:

* every entry point prints a loud warning when the output directory is not under
  the persistent root (`utils.env.persistence_warning`: Drive on Colab,
  `/mnt/workspace` on DSW);
* `--backup-dir DIR` copies the small, report-critical files of **every run right
  after it finishes**:

```
results.json  eval.json  config.yaml  env.json  metrics.csv
trainer_state.json  train.log  attention_maps.npz      (~0.3 MB per run)
```

  The 200 MB `last.pt` is not copied (use `scripts/sync_results.py
  --include-checkpoints` if you really want it). Resuming training still needs
  the checkpoint, so keep `RUNS_DIR` on the persistent volume (Drive / `/mnt/workspace`)
  as well.

Because `results.json`, `metrics.csv` and `attention_maps.npz` are enough for the
tables and all nine figures, a backup alone can rebuild the report:

```bash
python experiments/collect_results.py --runs /path/to/backup --out results_restored
python visualization/make_figures.py  --runs /path/to/backup --out results_restored/figures
```

`load_results()` always uses the directory it actually found `results.json` in, so
this works for a copied/restored tree, not just the original location.

## 6. Metrics

**Quality** — token-weighted cross-entropy on the validation split (model selection)
and on the test split (reported once, at the end, from `best.pt`):
`ppl = exp(loss)`.

**Stability** — pre-clipping gradient norm at every log step, count of non-finite
loss batches (`nan_events`), count of skipped optimizer steps (`skipped_steps`, the
`GradScaler` path), loss fluctuation (`train_loss_std`, `train_loss_max_jump`,
`train_loss_cv`, plus mean/P95/max gradient norm from `metrics.csv`), per-epoch loss
history, convergence epoch (first epoch within 1 % of the best validation loss), and
seed-to-seed variance of test PPL. The aggregated block is written as
`results.json → stability` and flattened into `runs.csv`.

**Efficiency** — training wall-clock and tokens/s, peak GPU memory during training,
plus a clean benchmark of the trained model: forward latency, forward+backward
latency, backward latency (difference), tokens/s and peak memory, measured with CUDA
events after warm-up (median of N iterations). All three latency numbers are measured
with gradients **enabled** (`torch.enable_grad()`), so they describe the same execution
mode and the difference is a meaningful backward cost; the peak-memory probe performs a
real `loss.backward()` on every device (CUDA and CPU) and asserts that the loss carries
a graph before differentiating.

**Attention statistics** (over 8 test batches, all heads and layers):

| metric | definition |
|---|---|
| `row_mass` | `Σ_k w` per query. **1** for softmax/normalised variants, ≠ 1 for raw sigmoid — this is the honest signature of "not normalised" |
| `entropy` | Shannon entropy (nats) of `p = w / Σw`. For raw sigmoid it uses the equivalent normalised distribution (an unnormalised map has no entropy otherwise) |
| `entropy_frac` | `entropy / log(T)` (≈ 0 = one-hot, ≈ 1 = uniform) |
| `weight_mean`, `weight_var` | moments of the **raw** weights over valid causal entries |
| `sparsity` | fraction of valid causal weights `< 1e-3` |
| `top1_mass` | mean largest probability per query |
| `diag_mass` | mean weight on the query's own position (locality) |
| `head_diversity` | `1 − mean pairwise cosine similarity` between the heads' flattened attention maps within a layer (0 = identical heads) |

---

## 7. Figures and tables

`visualization/make_figures.py` writes PNGs to `results/figures/`:

1. `fig1_training_loss.png` — train loss vs step, mean ± std across seeds
2. `fig2_validation_loss.png` — validation loss vs epoch
3. `fig3_perplexity.png` — test + best-validation perplexity, with per-seed points
4. `fig4_training_time.png` — wall-clock time and tokens/s
5. `fig5_gpu_memory.png` — peak training memory + benchmark memory
6. `fig6_attention_entropy.png` — entropy, sparsity, row mass
7. `fig7_attention_heatmaps_layer{0,-1}.png` — per-head causal heatmaps
8. `fig8_temperature_sensitivity.png` — fixed τ vs learnable τ, learned τ distribution
9. `fig9_seed_variance.png` — per-seed test PPL and val-curve spread

`experiments/collect_results.py` writes `results/runs.csv` (one row per run, 45+ columns),
`results/summary.csv` (mean/std per mechanism), `results/summary.md` (markdown table for
the report) and `results/temp_sweep.csv`.

---

## 8. Protocol / reproducibility

* Seeds **42, 123, 2026**; every run gets all three.
* A run is identified by `(attention, seed)`; its `config.yaml` is written before
  training starts and never modified.
* Same data order, same batch size, same schedule, same epoch count for every mechanism.
* Hyperparameters were fixed before the comparison; the test split is not used for any
  tuning. Changing a hyperparameter means re-running the whole grid (the config diff is
  visible in `config.yaml` / `runs.csv`).
* Report `mean ± std` over the three seeds. A single seed is a smoke test, not a result.
* `results.json` records the GPU, torch/CUDA versions and the measured timings, so
  efficiency numbers can be sanity-checked for run-to-run drift.

---

## 9. Tests

```bash
python -m pytest tests -q
```

* `test_attention.py` — every formula compared against an independent re-implementation
  (projections, mask, τ, gate), exact-zero masked weights, causality (future tokens
  cannot change earlier outputs), row sums = 1 only for normalised variants,
  parameter-count parity, finite gradients for every parameter, learnable τ gradient,
  numerical robustness with large inputs.
* `test_model.py` — ties, parameter accounting, loss equals manual CE, generation,
  sequence-length guard.
* `test_data.py` — packing continuity (no gaps/duplicates/padding), shift correctness,
  deterministic epoch shuffling, full coverage of blocks.
* `test_training.py` — loss actually decreases, artefacts written, resume restores
  model/optimizer/step/history and continues one more epoch, checkpoint round-trip,
  early stopping.
* `test_evaluation.py` — token-weighted loss on a uniform model equals `log(V)`,
  `max_batches`, mode restoration, attention-statistic ranges, convergence step.
* `test_env.py` — cloud-runtime detection (Colab / PAI-DSW / local), persistent
  path checks, the DSW "outside /mnt/workspace" warning, and HF-mirror precedence.

---

## 9b. Deviations from the original spec (and why)

Everything in the spec is implemented; these are the deliberate, documented
differences:

| spec | implementation | why |
|---|---|---|
| `datasets/` directory | `data/` | a local `datasets/` package would shadow the Hugging Face `datasets` library on `sys.path` |
| Exp 4: `G = sigmoid(S / tau)` | `G = sigmoid((S + M) / tau)` | without the causal mask the gated variant would leak future tokens; masking is applied in all five mechanisms |
| Exp 3 "fixed 0.5 / 1.0 / 2.0" | main run = learnable τ; the three fixed τ are produced by `temperature_sweep.py` | keeps the headline comparison at exactly 5 mechanisms while still implementing (and measuring) every fixed τ |
| weight decay 0.01 | applied to matrices/embeddings only, not to biases / LayerNorm / τ | standard AdamW practice (decaying 1-D params hurts optimisation and would confound the comparison) |
| early stopping | supported, default `early_stop_patience: 0` (off); best-checkpoint selection is always on | the spec allows "early stopping *or* best-checkpoint"; fixed epoch budgets make the 5 mechanisms comparable |
| TensorBoard | supported via `--tensorboard`, off by default | writing TB event files to Drive is slow on the free tier; CSV logs are always written |
| gate / temperature parameters | Exp 3 adds `n_heads` τ per layer, Exp 4 adds `n_heads·d_head + n_heads` | the spec asks for these branches; the trunk stays identical, and `params_by_mechanism` reports the difference |
| development order | all nine phases implemented together | the phases are a work plan, not a runtime constraint; the smoke test still runs first |
| WikiText-103 | config + command shipped (`configs/experiments/wikitext103.yaml`), not executed here | Phase 8 says "after the primary experiments"; it needs a free-tier session of its own |

## 10. Limitations

* **WikiText-2 is tiny** (2.4 M tokens). At 10 epochs a 16 M-parameter model is far from
  compute-optimal; differences of a few PPL points are within seed noise. Three seeds
  are the minimum for an error bar, not a significance test.
* **Perplexity is not comparable across attention types in one strict sense** for the
  raw sigmoid variant: its attention output is scaled by a row mass that grows with
  context length, so the model relies on the residual/LayerNorm to compensate. That is
  exactly the effect the `row_mass` metric documents; judging raw sigmoid only by PPL
  would be misleading.
* **Timing noise** on shared Colab GPUs is substantial (thermal state, other tenants).
  Latency figures are medians of many iterations; treat ±10 % as noise.
* The gate adds `n_heads·d_head + n_heads` parameters per layer; the comparison is
  "same trunk", not "same total parameter count".
* Temperature is learnable per head but shares one scale per head across all queries;
  query-dependent temperature is out of scope.
* WikiText-103 (`configs/experiments/wikitext103.yaml`, 20 M-token subset, 1 epoch) is a
  scalability check, not a full replication — the free tier cannot afford more.
* Mixed precision uses fp16 on T4; tiny loss-scale underflows are retried by the
  `GradScaler` and counted in `skipped_steps` rather than silently ignored.

---

## 11. Troubleshooting

| symptom | fix |
|---|---|
| `CUDA out of memory` | needs ~3 GB; lower `data.batch_size` (must be equal for all runs), or `eval.batch_size` |
| Colab disconnected | re-run the same command; runs resume from `last.pt` |
| `time budget` stop | expected; run again to continue (`results.json` only appears for finished runs) |
| Drive slow / full | `--set train.checkpoint_every_epochs=2`; delete `last.pt` of DONE runs; or train to `/content/runs` and copy `results/` |
| outputs vanish after reconnect | the run dir was on `/content` (see the warning at start-up). Keep `--output-dir` under `/content/drive/...`; results can be recovered from `--backup-dir` even if checkpoints are gone |
| tokenizer / WikiText download blocked | `python scripts/setup_dsw.py --download` (sets `HF_ENDPOINT=https://hf-mirror.com`), or set `HF_HOME` to a persistent dir and retry |
| DSW: `cuda: False` | pick a GPU spec for the instance in the DSW console, restart, re-run cell 1 |
| DSW: outputs vanished after the instance was released | they were outside `/mnt/workspace`; see the start-up warning and re-run with `--output-dir /mnt/workspace/sigmoid-atten/runs` |
| DSW: pip very slow | `export PIP_INDEX_URL=https://mirrors.cloud.aliyuncs.com/pypi/simple/` (internal, fastest) and re-run `setup_dsw.py --install` |
| NaN loss at the very start | check `nan_events`; the trainer skips non-finite batches and continues |
| GPU not used | `--device cuda`; verify with `python scripts/check_env.py` |
