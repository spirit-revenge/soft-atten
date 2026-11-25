# Sigmoid Attention — A Controlled Comparison · Project Summary

> Repository: `sigmoid-atten` · Generated: 2026-11-25 · English version (中文版: [PROJECT_SUMMARY.zh.md](PROJECT_SUMMARY.zh.md))
> Methodology and reproduction: [README.md](README.md); original specification: [reaserch.md](reaserch.md).

---

## At a Glance

| Item | Value |
|---|---|
| Project | `sigmoid-attention-study`: a controlled comparison of five causal multi-head attention mechanisms |
| Task | Autoregressive language modelling on WikiText-2 (next-token prediction) |
| Model | 4-layer / 4-head decoder-only Transformer, 16.09 M parameters (3.16 M non-embedding) |
| Data | WikiText-2 raw v1 + GPT-2 BPE, 2.42 M tokens, block size 256 |
| Mechanisms | softmax, sigmoid, normalized_sigmoid, temperature_sigmoid, gated_sigmoid |
| Runs | 5 mechanisms × 3 seeds × 10 epochs + 3 fixed-temperature sweeps = **18 completed training runs** |
| Hardware | NVIDIA A10 22 GB (pai-dsw), PyTorch 2.13 / CUDA 13 / Python 3.12 |
| Code | ~6,600 lines of Python, 7 packages, 57 pytest cases |
| Headline | softmax 203.9 PPL; normalised sigmoid 206–207 PPL; raw sigmoid 262.7 PPL |
| Artefacts | `runs.csv`, `summary.csv`, `summary.md`, `temp_sweep.csv` + 10 PNGs (9 originals + fig8) |
| Status | Main grid and temperature sweep complete; WikiText-103 config shipped but not run |

**How to read**

- For the conclusions → sections 1, 8, 9.
- To reproduce → section 11 + the README quick start.
- To change code → section 12; start at `models/attention.py` and `experiments/runner.py`.

---

## 1. What the project is

`sigmoid-attention-study` is a self-contained, reproducible PyTorch framework for one question: **can sigmoid-based attention replace softmax in decoder-only Transformer language models?**

Five causal multi-head attention variants are trained inside an otherwise *identical* trunk — same depth, heads, width, FFN, positional encoding, initialisation, data order, optimiser and schedule. The only variable is how attention weights are computed. Models are trained from scratch on WikiText-2 for 10 epochs and compared along four axes:

1. **Language-modelling quality** — train / validation / test loss and perplexity;
2. **Training stability** — gradient norms, NaN/Inf, loss fluctuation, convergence epoch, seed variance;
3. **Computational efficiency** — wall-clock, tokens/s, peak memory, forward/backward latency;
4. **Attention structure** — entropy, sparsity, row mass, top-1 mass, diagonal mass, head diversity.

The code depends only on PyTorch and the Hugging Face tokenizer/dataset — **no pretrained weights** are used. Every number in the repository comes from a real run: all aggregate tables trace back to the 18 `results.json` files under `backup/`.

## 2. Research questions and protocol

- **Q1 Quality** — does normalised sigmoid match softmax perplexity?
- **Q2 Stability** — is sigmoid more prone to NaN, exploding gradients or loss spikes?
- **Q3 Efficiency** — does dropping the softmax reduction buy speed or memory?
- **Q4 Structure** — are there measurable differences in the learned attention maps?

Protocol: three seeds (42 / 123 / 2026) per mechanism, reported as `mean ± std`; the test split is evaluated **once** at the end from `best.pt` and never used for tuning; hyperparameters are fixed before the comparison, and any change requires re-running the whole grid (the diff is recorded in each run's `config.yaml`).

## 3. The five mechanisms

With `S = QKᵀ / √d_k` and an additive causal mask `M` (0 on/below the diagonal, `-10000` above):

| # | `--attention` | Weights | Normalised | Extra params per layer |
|---|---|---|---|---|
| 0 | `softmax` | `A = softmax(S + M)` | ✓ | — |
| 1 | `sigmoid` | `A = sigmoid(S + M)` | ✗ | — |
| 2 | `normalized_sigmoid` | `A = G / (Σ_k G + ε)`, `G = sigmoid(S + M)` | ✓ | — |
| 3 | `temperature_sigmoid` | `A = sigmoid((S + M)/τ) / (Σ + ε)` | ✓ | 4 τ (one per head) |
| 4 | `gated_sigmoid` | `A` as #3, output `(R ⊙ A)V`, `R = sigmoid(Q W_g + b_g)` | ✓ | 4 τ + 4×64 + 4 = 264 |

Implementation notes:

- `sigmoid(-10000)` underflows to **exactly 0** in fp32/fp16/bf16, so masked (future) positions get zero weight and the normaliser automatically sums over valid causal keys only. Tests assert this with `torch.equal(..., 0)`, not `allclose`.
- τ is kept positive by `softplus(w)`, clamped below at 0.05, initialised to 1.0 (so #3 starts exactly at #2's behaviour). Temperature is **one scalar per head**, not per query.
- The gate `R` is one scalar per head and query position; `W_g` is `[n_heads, d_head]` and `b_g = 0` starts the gate at 0.5.
- All five variants share the same `q_proj / k_proj / v_proj / out_proj`, so FLOPs and memory are comparable; the only parameter differences are the τ and gate branches.
- Logits use fp16/bf16 matmul while sigmoid and normalisation run in fp32 — which is why the unnormalised variant also trains stably.

## 4. Shared model and training setup

| Item | Value |
|---|---|
| Layers / heads / d_model / d_head | 4 / 4 / 256 / 64 |
| FFN | 1024, GELU |
| Context | 256 tokens |
| Normalisation | pre-LN (LayerNorm, ε = 1e-5) |
| Positional encoding | learned (sinusoidal available) |
| Dropout | 0.1 (residual / attention / embedding) |
| LM head | tied to token embedding |
| Parameters | 16.09 M total / 3.16 M non-embedding |
| Optimiser | AdamW, lr 3e-4, β = (0.9, 0.95), wd 0.01 (matrices and embeddings only) |
| Batch / schedule | 16 × 256 = 4096 tokens/step; 100-step warmup + cosine; grad clip 1.0 |
| Precision | bf16; falls back to fp16 + `GradScaler`, TF32 enabled |
| Budget | 10 epochs = 5,890 optimizer steps = 24.16 M tokens |

## 5. Data pipeline

- Official `Salesforce/wikitext` (`wikitext-2-raw-v1`) train / validation / test splits, never mixed.
- GPT-2 BPE tokenizer (tokenizer only, no weights); `<|endoftext|>` appended after every document.
- Tokenised splits cached as `uint16` `.npy`, keyed by `(dataset, tokenizer, eos, token-limit)` — safe to delete and rebuild.
- **Packing**: the flat stream becomes overlapping blocks of `block_size + 1 = 257` (stride 256), with `x = block[:-1]`, `y = block[1:]`; every token is a target exactly once, with no padding, no cross-split leakage and no gaps at block borders.
- **Epochs are well defined**: one pass = one permutation of all blocks, seeded by `seed` + epoch index, so all five mechanisms see the same data order for a given seed.
- `max_train_tokens` allows truncation, which is how the WikiText-103 config avoids materialising the full corpus in RAM.

## 6. Engineering and reproducibility

The framework is explicitly designed around the constraint that a **free Colab (T4, 16 GB) session will disconnect**:

- **Config-driven**: `configs/base.yaml` + per-experiment YAML + `--set a.b=c` overrides; attention types resolve through `ATTENTION_REGISTRY`, so a new mechanism is one subclass plus one registration.
- **Idempotent grid**: `run_all.py` skips runs that already have `results.json`, resumes interrupted ones from `last.pt`, and only re-runs with `--force`.
- **Time budget**: `--time-budget-min` stops cleanly *between* runs without writing `results.json`, so a multi-hour grid can be split across free sessions and resumed by re-issuing the same command.
- **Atomic checkpoints**: `tmp` + `os.replace`, so a killed session cannot corrupt a file; `last.pt` holds model/optimizer/scheduler/scaler/RNG, `best.pt` holds weights only (the evaluation source).
- **Backup after every run**: `--backup-dir` copies the small, report-critical artefacts (`results.json`, `metrics.csv`, `config.yaml`, ...; ~0.3 MB per run) that are enough to rebuild every table and figure; the 200 MB `last.pt` is deliberately not copied.
- **Environment probes**: `scripts/check_env.py` prints GPU, versions, tokens/s and a grid ETA; a loud warning fires when the output directory is not under `/content/drive/`.
- **One-command aggregation and plotting**: `collect_results.py` writes `runs.csv` / `summary.csv` / `summary.md` / `temp_sweep.csv`; `make_figures.py` writes 10 figures (fig7 is one per first/last layer).
- **57 pytest cases** covering every attention formula against an independent re-implementation, exact-zero masking, causality (future tokens cannot change earlier outputs), finite gradients for all parameters, learnable-τ gradients, parameter counts, packing continuity, resume state restoration, evaluation metrics and the memory probe.

## 7. What was actually run

| Item | Value |
|---|---|
| Main grid | 5 mechanisms × 3 seeds = 15 runs |
| Temperature sweep | τ ∈ {0.5, 1.0, 2.0}, seed 42 = 3 runs |
| Per run | 10 epochs / 5,890 steps / 24.16 M tokens |
| Completion | 18/18 (`stop_reason = epochs`) |
| Per-run training | 208–244 s (A10) |
| Total GPU training | ≈ 1.13 h (main grid 0.94 h) |
| NaN / skipped steps | 0 / 0 across all 18 runs |
| Best validation epoch | 7–8 of 10 |
| Peak training memory | 3,384 MB (batch 16 × 256) |

Caveat: the README targets Colab T4, but these results were produced on an **NVIDIA A10 22 GB (pai-dsw, torch 2.13 + CUDA 13)**, so per-run times are far below the README's T4 estimate (8–15 min).

## 8. Results

Numbers below come from `results/summary.md` / `summary.csv`, mean ± std over three seeds (n = 1 for sweep entries).

### 8.1 Language-modelling quality

| Mechanism | Test loss | Test PPL | Val PPL | vs softmax |
|---|---|---|---|---|
| softmax | 5.3177 | **203.92 ± 1.21** | 199.80 ± 0.81 | — |
| sigmoid (raw) | 5.5708 | 262.67 ± 4.78 | 257.15 ± 3.92 | +28.8 % |
| normalized_sigmoid | 5.3328 | 207.01 ± 1.17 | 202.89 ± 0.91 | +1.5 % |
| temperature_sigmoid | 5.3316 | 206.76 ± 1.13 | 202.62 ± 0.87 | +1.4 % |
| gated_sigmoid | 5.3288 | **206.19 ± 0.99** | 201.77 ± 0.69 | +1.1 % |

- Softmax still wins. The three normalised variants are within 0.8 PPL of each other — below the seed standard deviation (1.0–1.2) — so **they cannot be ranked statistically**.
- The gated variant is the best sigmoid-family model (+1.1 %), at the cost of 1,056 extra parameters and the slowest training.
- Raw sigmoid is ~29 % worse, which is explained by its attention output being scaled up (see row mass in 8.4).

![Test and validation perplexity by mechanism](docs/figures/fig3_perplexity.png)

### 8.2 Training stability

| Mechanism | Pre-clip grad-norm mean | Grad-norm max | NaN events | Skipped steps |
|---|---|---|---|---|
| softmax | 1.160 ± 0.003 | 1.79 | 0 | 0 |
| sigmoid | 1.314 ± 0.043 | 2.24 | 0 | 0 |
| normalized_sigmoid | 1.170 ± 0.016 | 1.62 | 0 | 0 |
| temperature_sigmoid | 1.170 ± 0.016 | 1.63 | 0 | 0 |
| gated_sigmoid | 1.165 ± 0.003 | 1.56 | 0 | 0 |

No non-finite loss and no skipped optimizer step in any of the 18 runs. Raw sigmoid has a slightly higher gradient norm (1.31 vs 1.16) and maximum (2.24), but stays well inside the clipping threshold — it is not unstable. Training curves run parallel after ~1,000 steps, with raw sigmoid consistently one tier above the rest.

![Training-loss curves](docs/figures/fig1_training_loss.png)

### 8.3 Computational efficiency

Latencies are medians of CUDA-event measurements on the A10 (10 warm-up, 50 iterations, gradients enabled for backward):

| Mechanism | Train (s) | Train tokens/s | Fwd (ms) | Fwd+bwd (ms) | Bwd (ms) | Train peak (MB) | Bench peak (MB) |
|---|---|---|---|---|---|---|---|
| softmax | 211.4 | 114,127 | 6.87 | 30.75 | 23.88 | 3,384 | 2,914 |
| sigmoid | 208.4 | 115,779 | 6.86 | 30.27 | 23.42 | 3,384 | 2,914 |
| normalized_sigmoid | 224.4 | 107,511 | 7.33 | 32.73 | 25.40 | 3,384 | 2,914 |
| temperature_sigmoid | 237.1 | 101,740 | 7.66 | 35.10 | 27.44 | 3,384 | 2,979 |
| gated_sigmoid | 243.8 | 98,968 | 8.07 | 36.11 | 28.03 | 3,384 | 3,019 |

- Raw sigmoid is marginally *faster* than softmax (no softmax reduction), but **every normalised sigmoid is slower**: +6 % (normalized), +12 % (temperature), +15 % (gated) training time; forward latency +7 % / +11 % / +17 %.
- Cause: in this naive implementation the sigmoid and division are unfused elementwise ops, costing more than the removed softmax reduction; the gate adds another `[B,H,T,1]` tensor.
- Peak training memory is identical (3,384 MB); benchmark peak is slightly higher only for τ/gate variants (+65 / +105 MB).
- Important caveat: sigmoid attention's efficiency story in the literature relies on **kernelised / linear attention**, which this project does not implement — the O(T²) naive path cannot show that benefit.

### 8.4 Attention statistics

Over 8 test batches, all layers and heads:

| Mechanism | Row mass | Entropy (nats) | Sparsity | Top-1 mass | Diag mass | Head diversity |
|---|---|---|---|---|---|---|
| softmax | 1.000 | 3.315 ± 0.036 | 0.446 | 0.193 | 0.053 | 0.452 |
| sigmoid | **9.618 ± 0.544** | 3.202 ± 0.099 | 0.491 | 0.201 | 0.057 | 0.475 |
| normalized_sigmoid | 0.9996 | 3.441 ± 0.036 | 0.430 | 0.160 | 0.051 | 0.400 |
| temperature_sigmoid | 0.9996 | 3.426 ± 0.036 | 0.435 | 0.162 | 0.051 | 0.404 |
| gated_sigmoid | 0.9994 | 3.401 ± 0.015 | 0.420 | 0.172 | 0.056 | 0.393 |

- **Row mass is the honest signature of "unnormalised" raw sigmoid**: each row sums to ~9.6 instead of 1, which directly explains its worse perplexity — the attention output is ~10× too large and must be compensated by the residual stream and LayerNorm.
- Normalised variants have higher entropy (3.40–3.44 vs 3.315) and lower top-1 mass (0.16–0.17 vs 0.19): flatter, more diffuse attention. Softmax and raw sigmoid are more peaked.
- Head diversity is highest for softmax (0.452) and raw sigmoid (0.475); the normalised variants sit at 0.39–0.40, i.e. their heads are more alike.
- Diagonal mass is ~0.05 everywhere: no meaningful locality difference.

![Attention entropy, sparsity and row mass](docs/figures/fig6_attention_entropy.png)

### 8.5 Temperature sensitivity

- Learnable τ starts at 1.0 and ends at per-layer means of **0.84–0.98**, overall ≈ **0.91** (≈ 0.94 for gated): the network does prefer a sharper distribution, but only moves a little.
- Fixed-τ sweep (seed 42, one seed): τ = 0.5 → **203.58**, τ = 1.0 → 206.03, τ = 2.0 → 209.91 — monotone, smaller τ is better, and τ = 0.5 essentially matches softmax's 203.92.
- Yet learnable τ stops at ~0.91 rather than 0.5, so the current parameterisation/optimisation does not find the sweep's optimum (or the single sweep seed is optimistic). **This is the most promising lead in the project, but the evidence is not conclusive.**

## 9. Conclusions

1. **Normalised sigmoid is usable but not better**: all three variants trail softmax by 1.1–1.5 %, a gap comparable to seed noise; at 16 M parameters / WikiText-2 / 10 epochs there is no evidence that sigmoid wins.
2. **Raw unnormalised sigmoid is clearly worse** (+29 %), and row mass ≈ 9.6 is the direct cause. It is still stable — "not normalised" hurts quality, not stability.
3. **Gating and temperature buy nothing measurable at this scale**: gated's +1.1 % is indistinguishable from normalized's +1.5 %, while costing parameters and latency; the temperature mechanism does not beat plain normalised sigmoid either.
4. **In the naive implementation, every sigmoid variant is slower** (6–15 %). Demonstrating sigmoid's efficiency advantage requires a kernelised/linear implementation that this codebase does not contain.
5. **Temperature is the one promising knob**: fixed τ = 0.5 matched softmax on a single seed, but the learnable version does not exploit it — a good follow-up.

One-sentence version: *in this small, controlled setup sigmoid attention trains, converges and is only slightly behind softmax — but it does not beat it; realising its advantage would require linear-time kernels and a better temperature parameterisation.*

## 10. Limitations

- **WikiText-2 is tiny** (2.4 M tokens); a 16 M-parameter model at 10 epochs is far from compute-optimal, and a few PPL points can sit inside seed noise. Three seeds give an error bar, not a significance test.
- **Raw sigmoid's perplexity is not strictly comparable** to softmax: its output is scaled by a row mass that grows with context length, so the model compensates via residual/LayerNorm. The `row_mass` metric exists precisely to document this.
- **10 epochs is short**: best validation lands at epoch 7–8 and the last two epochs do not improve, so the ranking could shift with longer training.
- **Efficiency results apply only to the naive O(T²) implementation**; timing noise on a shared GPU is roughly ±10 %, and latencies are medians of many iterations.
- **This is a "same trunk" comparison, not "same total parameters"**: the gate adds 1,056 parameters and temperature adds 16.
- **Temperature is one scalar per head**, shared across all queries; query-dependent temperature is out of scope.
- **The temperature sweep has a single seed**; treat it as a trend only.
- **WikiText-103 was not run**: `configs/experiments/wikitext103.yaml` (20 M-token subset, 1 epoch) is only a scalability entry point, scheduled after the primary experiments and currently without results.

## 11. How to reproduce

```bash
pip install -r requirements.txt
python -m pytest tests -q                        # 57 tests, ~20 s on CPU

# pipeline self-test: random tokens, no download
python experiments/run_all.py --smoke --synthetic --seeds 42 --output-dir runs_pipeline

# official smoke test: 150 steps per mechanism on WikiText-2
python experiments/run_all.py --smoke --seeds 42 --output-dir runs_smoke

# full grid: 5 mechanisms x 3 seeds x 10 epochs
python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \
    --output-dir runs --time-budget-min 220 --backup-dir backup

# fixed-temperature sweep
python experiments/temperature_sweep.py --seeds 42 --taus 0.5 1.0 2.0 --epochs 10 \
    --output-dir runs

# aggregate and plot
python experiments/collect_results.py --runs runs --out results
python visualization/make_figures.py  --runs runs --out results/figures
```

Single run, any mechanism:

```bash
python experiments/run_experiment.py --attention normalized_sigmoid --seed 123
python experiments/run_experiment.py --attention gated_sigmoid --seed 123 --epochs 2
python experiments/run_experiment.py --attention softmax --eval-only   # re-evaluate only
```

About 1.1 h for all 18 runs on the A10 (0.94 h for the 15-run grid); 2.5–4 h on a free T4 according to the README (1–2 Colab sessions).

## 12. Repository map

| Path | Responsibility |
|---|---|
| `models/attention.py` | base class, five mechanisms, registry, `build_attention` |
| `models/transformer.py` | pre-LN block, MLP, positional encodings, `TransformerLM`, generation |
| `data/wikitext.py` | download, GPT-2 tokenisation, `uint16` cache, packing |
| `data/batching.py` | deterministic epoch shuffling, x/y shift, padding-free batches |
| `training/trainer.py` | AMP, grad accumulation/clip, validation, checkpoints, resume |
| `training/schedulers.py` | AdamW param groups (no decay on 1-D), warmup + cosine |
| `training/checkpoint.py` | atomic save/load, weights-only `best.pt` |
| `evaluation/` | token-weighted CE/PPL, stability, efficiency, attention stats, per-run evaluation |
| `experiments/` | single run, 5×3 grid, temperature sweep, aggregation, shared runner |
| `visualization/` | the 10 figures and their CLI |
| `utils/` | config merging, environment probe, logging, backup, persistence warning |
| `configs/` | `base.yaml` + per-experiment YAMLs (incl. WikiText-103) |
| `notebooks/` | Colab notebook and `colab_vscode.py` (runs as a plain script too) |
| `tests/` | 57 cases over attention/model/data/training/evaluation/efficiency/backup |
| `results/` | aggregate CSV/Markdown and 9 PNGs |
| `backup/` | small artefacts of 18 runs (`results.json`, `metrics.csv`, `config.yaml`, ...) |

> Note: the spec's `datasets/` directory is called `data/` here so the local package cannot shadow the Hugging Face `datasets` library on `sys.path`.

## 13. Repository state and known gaps

- The working tree's remote is `sigmiod-atten` (a single `first commit`); this document, `docs/` and the `visualization/plots.py` fix are not committed yet.
- `results/figures/` is excluded by `.gitignore`, so generated PNGs never enter git. The three figures embedded here live in `docs/figures/` and were extracted directly from the outputs of `notebooks/dsw_quickstart.ipynb` (byte-identical to `backup/results/figures/`), so GitHub renders them after committing.
- The notebook embeds 9 figures (fig1–fig7, fig9) and no fig8; `results/figures/` now has 10, with fig8 regenerated after fixing a bug where `_dig(..., 1.0)` passed the default value as a path key.
- `backup/` holds 18 completed runs (5 mechanisms × 3 seeds + 3 fixed-τ sweeps); the local `runs/` has only 7 completed (sigmoid / normalized each missing seed123, all three temperature runs partial, gated unfinished), so `--runs runs` aggregates only 7 rows — use `--runs backup` for the full tables.
- `README.md` now documents the Alibaba Cloud PAI-DSW workflow; this result set was still produced on an A10.
- `reaserch.md` is a filename typo (research); it holds the original project specification and is kept as the requirements record.
- Every reported result is a genuine artefact of running the code; nothing was hand-written or fabricated.
