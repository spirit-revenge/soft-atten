# Project: Sigmoid-Based Multi-Head Attention for Transformer Language Models

## 1. Project Objective

Develop a PyTorch-based experimental framework to compare five Multi-Head Attention mechanisms in Decoder-only Transformer language models.

The five experiments are:

1. Baseline: Standard Softmax Attention.
2. Exp 1: Direct Sigmoid Attention.
3. Exp 2: Normalized Sigmoid Attention.
4. Exp 3: Temperature-based Normalized Sigmoid Attention.
5. Exp 4: Gated Normalized Sigmoid Attention.

The objective is to investigate whether Sigmoid-based attention can replace Softmax while maintaining language modeling performance, training stability, and computational efficiency.

## 2. Development Environment

- Python 3.10+
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Matplotlib
- Pandas
- TensorBoard
- Google Colab Free GPU runtime

The implementation must work with limited GPU memory and support checkpoint recovery.

## 3. Dataset

Primary dataset:

WikiText-2 (raw version)

Hugging Face:
https://huggingface.co/datasets/Salesforce/wikitext

Configuration:
wikitext-2-raw-v1

Use the official train, validation, and test splits.

Tokenizer:
GPT-2 Tokenizer

Secondary dataset:

WikiText-103

Use it for additional scalability experiments after the primary experiments are completed.

Do not mix training, validation, and test data.

## 4. Transformer Architecture

Implement a small Decoder-only Transformer.

Initial configuration:

- Number of layers: 4
- Number of attention heads: 4
- Embedding dimension: 256
- Head dimension: 64
- FFN dimension: 1024
- Context length: 256
- Dropout: 0.1
- Batch size: 16
- Optimizer: AdamW
- Learning rate: 3e-4
- Weight decay: 0.01
- Gradient clipping: 1.0
- Training epochs: 10–20

Use identical architecture and training settings across all five experiments.

Implement causal attention masking correctly.

Use next-token prediction with cross-entropy loss.

## 5. Attention Implementations

Let:

S = QK^T / sqrt(d_k)

### Baseline: Softmax

A = Softmax(S + M)

Output = A @ V

### Exp 1: Sigmoid

A = Sigmoid(S + M)

Output = A @ V

Do not normalize attention weights.

Ensure masked positions have zero weights.

### Exp 2: Normalized Sigmoid

G = Sigmoid(S + M)

A = G / (sum(G, dim=-1) + epsilon)

Output = A @ V

Normalization must only include valid causal positions.

### Exp 3: Temperature Sigmoid

G = Sigmoid((S + M) / tau)

A = G / (sum(G, dim=-1) + epsilon)

Output = A @ V

Implement:

- Fixed temperature: 0.5, 1.0, 2.0.
- Learnable temperature: one parameter per attention head.
- Positive temperature constraint using Softplus.

### Exp 4: Gated Sigmoid

G = Sigmoid(S / tau)

A = Normalize(G)

R = Sigmoid(Q @ W_g + b_g)

Output = (R * A) @ V

Implement a separate learnable query-side gating branch.

Use the same temperature initialization as Exp 3.

The gate must be applied consistently to the attention output.

## 6. Implementation Requirements

Create a unified attention interface.

All five attention mechanisms must share the same Q/K/V projections and output projection structure.

Implement:

- Multi-Head Attention
- Causal Mask
- Attention Dropout
- Residual Connections
- Layer Normalization
- Feed Forward Network
- Positional Encoding
- Language Modeling Head

Use PyTorch automatic differentiation.

Support FP16/BF16 mixed precision when available.

Do not use pretrained model weights.

Train all five models from scratch.

## 7. Training Pipeline

Implement:

- Dataset loading and preprocessing.
- Tokenization.
- Sequence packing.
- Batch generation.
- Training loop.
- Validation loop.
- Early stopping or best-checkpoint selection.
- Gradient clipping.
- Learning rate scheduling.
- Automatic checkpoint saving.
- Checkpoint resumption.

Save checkpoints periodically to Google Drive.

All experiments must use identical training and evaluation procedures.

Support configurable random seeds: 42, 123, 2026.

First perform a 100–200-step smoke test.

Then run full experiments.

## 8. Evaluation Metrics

Model performance:

- Training Loss
- Validation Loss
- Test Loss
- Perplexity

Training stability:

- Gradient Norm
- NaN/Inf occurrence
- Loss fluctuations
- Convergence steps
- Random seed variance

Computational efficiency:

- Training time
- Tokens per second
- GPU peak memory
- Forward latency
- Backward latency

Attention analysis:

- Attention Entropy
- Attention Weight Mean
- Attention Weight Variance
- Attention Sparsity
- Head diversity
- Attention distribution visualization

Use appropriate definitions for normalized and non-normalized attention distributions.

## 9. Visualization

Generate the following figures:

1. Training Loss Comparison.
2. Validation Loss Comparison.
3. Perplexity Comparison.
4. Training Time Comparison.
5. GPU Memory Comparison.
6. Attention Entropy Comparison.
7. Attention Heatmaps for Different Heads.
8. Temperature Sensitivity Analysis.
9. Random Seed Variance.

Export figures as PNG.

Export experimental results as CSV.

## 10. Project Structure

Use modular Python files:

models/
datasets/
training/
evaluation/
experiments/
visualization/
configs/
notebooks/

The main entry point should support selecting an attention type through configuration.

Example:

python experiments/run_experiment.py --attention normalized_sigmoid

Also support:

python experiments/run_all.py

## 11. Reproducibility

Each experiment must save:

- Configuration YAML
- Random seed
- Training logs
- Validation results
- Test results
- Model checkpoint
- Runtime statistics

Do not silently change hyperparameters between experiments.

Do not use test data for hyperparameter tuning.

Report mean and standard deviation across three seeds.

## 12. Development Order

Implement in the following order:

Phase 1: Transformer architecture and Softmax baseline.

Phase 2: Implement four alternative attention mechanisms.

Phase 3: Unit tests for masking, normalization, numerical stability, and gradients.

Phase 4: WikiText-2 preprocessing.

Phase 5: Smoke tests.

Phase 6: Full training and checkpoint recovery.

Phase 7: Evaluation and visualization.

Phase 8: WikiText-103 scalability experiments.

Phase 9: Write a comprehensive README documenting methodology, results, limitations, and reproduction instructions.

Prioritize correctness, reproducibility, modularity, and compatibility with Google Colab Free GPU.

Do not fabricate experimental results. All reported results must come from actual training and evaluation.
