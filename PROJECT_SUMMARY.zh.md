# Sigmoid Attention 受控对比实验 · 项目总结

> 仓库：`sigmoid-atten` · 生成日期：2026-11-25 · 中文版（English version: [PROJECT_SUMMARY.en.md](PROJECT_SUMMARY.en.md)）
> 完整方法论与复现说明见 [README.md](README.md)；原始需求规格见 [reaserch.md](reaserch.md)。

---

## 速览

| 项目 | 内容 |
|---|---|
| 项目 | `sigmoid-attention-study`：五种因果多头注意力的受控对比 |
| 任务 | WikiText-2 上的自回归语言建模（next-token prediction） |
| 模型 | 4 层 × 4 头 decoder-only Transformer，16.09 M 参数（3.16 M 非嵌入） |
| 数据 | WikiText-2 raw v1 + GPT-2 BPE，2.42 M token，块长 256 |
| 机制 | softmax、sigmoid、normalized_sigmoid、temperature_sigmoid、gated_sigmoid |
| 实验 | 5 机制 × 3 seeds × 10 epochs + 3 组固定温度扫描 = **18 次完整训练** |
| 硬件 | NVIDIA A10 22 GB（pai-dsw），PyTorch 2.13 / CUDA 13 / Python 3.12 |
| 代码 | 约 6,600 行 Python，7 个功能包，57 个 pytest 用例 |
| 核心结果 | softmax 203.9 PPL；归一化 sigmoid 206–207 PPL；原始 sigmoid 262.7 PPL |
| 产物 | `runs.csv`、`summary.csv`、`summary.md`、`temp_sweep.csv` + 10 张 PNG（9 张原始图 + fig8） |
| 状态 | 主实验与温度扫描已完成；WikiText-103 仅有配置，尚未运行 |

**如何阅读**

- 想快速了解结论 → 第 1、8、9 节。
- 想复现实验 → 第 11 节 + README 的 Quick start。
- 想改代码 → 第 12 节目录导览，入口是 `models/attention.py` 与 `experiments/runner.py`。

---

## 1. 项目是什么

这是一个自包含、可复现的 PyTorch 实验框架，用来回答一个具体问题：**在 decoder-only Transformer 语言模型中，sigmoid 系注意力能否替代 softmax？**

它把五种因果多头注意力放进**完全相同的主干**里——层数、头数、维度、FFN、位置编码、初始化、数据顺序、优化器、学习率计划全部一致，唯一的变量就是注意力权重的算法。模型在 WikiText-2 上从零训练 10 个 epoch，然后从四个维度比较：

1. **语言建模质量**：train / validation / test loss 与 perplexity；
2. **训练稳定性**：梯度范数、NaN/Inf、loss 抖动、收敛轮次、seed 方差；
3. **计算效率**：训练时长、tokens/s、显存峰值、前向/反向延迟；
4. **注意力分布**：熵、稀疏度、行权重和（row mass）、top-1 质量、对角质量、头多样性。

代码只依赖 PyTorch 与 Hugging Face 的 tokenizer / dataset，**不使用任何预训练权重**。仓库里的每个数字都来自真实训练：所有聚合表都能追溯到 `backup/` 下 18 份 `results.json`。

## 2. 研究问题与判定标准

- **Q1 质量**：归一化 sigmoid 能否达到 softmax 的 perplexity 水平？
- **Q2 稳定性**：sigmoid 是否更容易出现 NaN、梯度爆炸或 loss 抖动？
- **Q3 效率**：去掉 softmax 的归一化指数，是否换来更快或更省显存？
- **Q4 结构**：不同机制学到的注意力图有什么可测量的差异？

判定标准：每个机制跑 3 个 seed（42 / 123 / 2026），报告 `mean ± std`；test split 只在最后用 `best.pt` 评估一次，绝不参与调参；超参数在对比开始前固定，改动任何一个都要重跑整个网格，且配置差异会记录在每个 run 的 `config.yaml` 里。

## 3. 五种机制

记 `S = QKᵀ / √d_k`，`M` 为加性因果掩码（对角线及以下为 0，以上为 `-10000`）：

| # | `--attention` | 权重公式 | 归一化 | 每层额外参数 |
|---|---|---|---|---|
| 0 | `softmax` | `A = softmax(S + M)` | ✓ | — |
| 1 | `sigmoid` | `A = sigmoid(S + M)` | ✗ | — |
| 2 | `normalized_sigmoid` | `A = G / (Σ_k G + ε)`，`G = sigmoid(S + M)` | ✓ | — |
| 3 | `temperature_sigmoid` | `A = sigmoid((S + M)/τ) / (Σ + ε)` | ✓ | 4 个 τ（每头一个） |
| 4 | `gated_sigmoid` | 同 #3 的 `A`，输出 `(R ⊙ A)V`，`R = sigmoid(Q W_g + b_g)` | ✓ | 4 τ + 4×64 + 4 = 264 |

关键实现细节：

- `sigmoid(-10000)` 在 fp32/fp16/bf16 下**精确下溢为 0**，所以被掩码的未来位置权重严格为零，归一化分母天然只统计合法的因果位置。测试用 `torch.equal(..., 0)` 断言，而不是 `allclose`。
- τ 通过 `softplus(w)` 保证为正，下界裁剪到 0.05，初值 1.0（此时 #3 的起始行为等价于 #2）。温度是**每头一个标量**，不是每个 query 一个。
- 门控 `R` 是每头、每个 query 位置一个标量，`W_g` 形状为 `[n_heads, d_head]`，初始 `b_g = 0` 使门从 0.5 开始。
- 五个机制共享同一套 `q_proj / k_proj / v_proj / out_proj`，所以 FLOPs 与显存可直接比较；参数差异只有 τ 和门控分支（见表）。
- 注意力 logits 用 fp16/bf16 matmul，sigmoid 与归一化在 fp32 下完成——这正是未归一化变体也能稳定训练的原因。

## 4. 统一的模型与训练配置

| 项目 | 值 |
|---|---|
| 层数 / 头数 / d_model / d_head | 4 / 4 / 256 / 64 |
| FFN | 1024，GELU |
| 上下文长度 | 256 token |
| 归一化 | pre-LN（LayerNorm，ε = 1e-5） |
| 位置编码 | learned（可切换 sinusoidal） |
| Dropout | 0.1（残差 / 注意力 / embedding） |
| LM head | 与 token embedding 绑定（tied） |
| 参数量 | 16.09 M 总 / 3.16 M 非嵌入 |
| 优化器 | AdamW，lr 3e-4，β = (0.9, 0.95)，wd 0.01（仅矩阵与嵌入） |
| 批与计划 | 16 × 256 = 4096 token/step；100 步 warmup + cosine 衰减；grad clip 1.0 |
| 精度 | bf16；不支持时自动退化为 fp16 + `GradScaler`，并启用 TF32 |
| 训练量 | 10 epoch = 5,890 optimizer step = 24.16 M token |

## 5. 数据管线

- 官方 `Salesforce/wikitext`（`wikitext-2-raw-v1`）的 train / validation / test 三段，严格不混用。
- GPT-2 BPE tokenizer（**只加载 tokenizer**，不加载权重）；每篇文档末尾追加 `<|endoftext|>`。
- 分词结果缓存为 `uint16` 的 `.npy`，键为 `(dataset, tokenizer, eos, token-limit)`，可安全删除重建。
- **Packing**：把扁平 token 流切成 `block_size + 1 = 257` 的重叠块（stride = 256），`x = block[:-1]`、`y = block[1:]`；每个 token 恰好作为 target 出现一次，无 padding、无跨段泄漏、块边界无空隙。
- **Epoch 定义明确**：一轮 = 全部 block 的一个置换，随机源由 `seed` + epoch 索引决定，因此同一 seed 下五个机制看到的数据顺序完全一致。
- 支持 `max_train_tokens` 截断，为 WikiText-103 这种大数据集留了不把全量载入内存的入口。

## 6. 工程实现与可复现性

这是项目最扎实的部分——它是按 **Colab Free（T4，16 GB）会掉线**这个约束设计的：

- **配置驱动**：`configs/base.yaml` + 每实验 YAML + `--set a.b=c` 覆盖；`attention` 由注册表 `ATTENTION_REGISTRY` 解析，新增机制只需实现子类并注册。
- **幂等网格**：`run_all.py` 跳过已有 `results.json` 的 run，被打断的 run 自动从 `last.pt` 续训；`--force` 才重跑。
- **时间预算**：`--time-budget-min` 在两次 run 之间优雅停止，不写 `results.json`，下次调用继续——一次多小时的网格可以拆成多个免费 session。
- **原子 checkpoint**：`tmp` + `os.replace`，session 被杀也不会写坏文件；`last.pt` 含模型/优化器/调度器/scaler/RNG，`best.pt` 只存权重（评估来源）。
- **掉线备份**：`--backup-dir` 在每个 run 结束后只复制一组报告必需的小文件（`results.json`、`metrics.csv`、`config.yaml` 等，合计约 0.3 MB/run），足够重建所有表格与图；200 MB 的 `last.pt` 不复制。
- **环境探测**：`scripts/check_env.py` 打印 GPU、版本、tokens/s 与整网 ETA；输出目录不在 `/content/drive/` 下时会大声警告。
- **一键聚合与出图**：`collect_results.py` 生成 `runs.csv` / `summary.csv` / `summary.md` / `temp_sweep.csv`；`make_figures.py` 生成 10 张图（fig7 按首/末层各一张）。
- **57 个 pytest 用例**：注意力公式逐一对照独立实现、掩码权重严格为 0、因果性（未来 token 不改变过去输出）、每个参数的有限梯度、可学习 τ 的梯度、参数计数、packing 连续性、resume 状态恢复、评估指标与显存探测等。

## 7. 实际执行情况

| 项目 | 值 |
|---|---|
| 主实验 | 5 机制 × 3 seeds = 15 次 |
| 温度扫描 | τ ∈ {0.5, 1.0, 2.0}，seed 42，共 3 次 |
| 每次训练 | 10 epoch / 5,890 step / 24.16 M token |
| 完成状态 | 18/18 完成（`stop_reason = epochs`） |
| 单次训练耗时 | 208–244 s（A10） |
| 总 GPU 训练时间 | 约 1.13 h（主网格 0.94 h） |
| NaN / 跳过步数 | 0 / 0（全部 18 次） |
| 最优验证轮次 | 第 7–8 轮（共 10 轮） |
| 训练峰值显存 | 3,384 MB（batch 16 × 256） |

需要说明：README 是按 Colab T4 写的，但仓库里这批结果实际产生于 **NVIDIA A10 22 GB（pai-dsw，torch 2.13 + CUDA 13）**，所以单次耗时远低于 README 给的 T4 估计（8–15 min）。

## 8. 结果

以下数字来自 `results/summary.md` / `summary.csv`，mean ± std 跨 3 个 seed（扫描项 n=1）。

### 8.1 语言建模质量

| 机制 | test loss | test PPL | val PPL | 相对 softmax |
|---|---|---|---|---|
| softmax | 5.3177 | **203.92 ± 1.21** | 199.80 ± 0.81 | — |
| sigmoid（原始） | 5.5708 | 262.67 ± 4.78 | 257.15 ± 3.92 | +28.8 % |
| normalized_sigmoid | 5.3328 | 207.01 ± 1.17 | 202.89 ± 0.91 | +1.5 % |
| temperature_sigmoid | 5.3316 | 206.76 ± 1.13 | 202.62 ± 0.87 | +1.4 % |
| gated_sigmoid | 5.3288 | **206.19 ± 0.99** | 201.77 ± 0.69 | +1.1 % |

- softmax 仍然最好；三个归一化 sigmoid 变体彼此最多只差 0.8 PPL，小于单个 seed 的波动（1.0–1.2），因此**无法在统计上给它们排序**。
- 门控版是 sigmoid 家族里最好的（+1.1 %），但代价是额外 1,056 个参数与最慢的训练速度。
- 原始 sigmoid 落后近 29 %，与它的注意力输出被放大有关（见 8.4 的 row mass）。

![不同机制的测试/验证困惑度](docs/figures/fig3_perplexity.png)

### 8.2 训练稳定性

| 机制 | 裁剪前梯度范数均值 | 梯度范数最大值 | NaN 事件 | 跳过的优化步 |
|---|---|---|---|---|
| softmax | 1.160 ± 0.003 | 1.79 | 0 | 0 |
| sigmoid | 1.314 ± 0.043 | 2.24 | 0 | 0 |
| normalized_sigmoid | 1.170 ± 0.016 | 1.62 | 0 | 0 |
| temperature_sigmoid | 1.170 ± 0.016 | 1.63 | 0 | 0 |
| gated_sigmoid | 1.165 ± 0.003 | 1.56 | 0 | 0 |

全部 18 次训练没有任何非有限 loss、没有跳过任何优化步。原始 sigmoid 的梯度范数略高（1.31 vs 1.16）且最大值更大（2.24），但仍在裁剪阈值之内，不构成不稳定。训练曲线在约 1,000 步后基本平行，原始 sigmoid 始终高出一档：

![训练损失曲线](docs/figures/fig1_training_loss.png)

### 8.3 计算效率

延迟为 A10 上用 CUDA event 测得的中位数（warm-up 10 次、50 次迭代，反向测量时开启梯度）：

| 机制 | 训练耗时 (s) | 训练吞吐 (tok/s) | 前向 (ms) | 前向+反向 (ms) | 反向 (ms) | 训练峰值 (MB) | 基准峰值 (MB) |
|---|---|---|---|---|---|---|---|
| softmax | 211.4 | 114,127 | 6.87 | 30.75 | 23.88 | 3,384 | 2,914 |
| sigmoid | 208.4 | 115,779 | 6.86 | 30.27 | 23.42 | 3,384 | 2,914 |
| normalized_sigmoid | 224.4 | 107,511 | 7.33 | 32.73 | 25.40 | 3,384 | 2,914 |
| temperature_sigmoid | 237.1 | 101,740 | 7.66 | 35.10 | 27.44 | 3,384 | 2,979 |
| gated_sigmoid | 243.8 | 98,968 | 8.07 | 36.11 | 28.03 | 3,384 | 3,019 |

- 原始 sigmoid 比 softmax 还略快（少了 softmax 的归约），但**所有归一化 sigmoid 都更慢**：normalized +6 %、temperature +12 %、gated +15 %（训练耗时），前向延迟分别 +7 % / +11 % / +17 %。
- 原因是朴素实现里 sigmoid 与除法是逐元素非融合操作，额外的 elementwise 开销超过了省掉的 softmax 归约；门控还多一个 `[B,H,T,1]` 张量。
- 训练的峰值显存完全一致（3,384 MB）；基准测试的峰值只有带 τ / 门控的变体略高（+65 / +105 MB）。
- 重要限定：sigmoid 注意力在文献中的效率卖点来自**核技巧 / 线性注意力**，本项目实现的是 O(T²) 的朴素版本，因此这里测不到那部分收益。

### 8.4 注意力分布统计

统计覆盖 8 个 test batch、所有层与头：

| 机制 | row mass | 熵（nats） | 稀疏度 | top-1 质量 | 对角质量 | 头多样性 |
|---|---|---|---|---|---|---|
| softmax | 1.000 | 3.315 ± 0.036 | 0.446 | 0.193 | 0.053 | 0.452 |
| sigmoid | **9.618 ± 0.544** | 3.202 ± 0.099 | 0.491 | 0.201 | 0.057 | 0.475 |
| normalized_sigmoid | 0.9996 | 3.441 ± 0.036 | 0.430 | 0.160 | 0.051 | 0.400 |
| temperature_sigmoid | 0.9996 | 3.426 ± 0.036 | 0.435 | 0.162 | 0.051 | 0.404 |
| gated_sigmoid | 0.9994 | 3.401 ± 0.015 | 0.420 | 0.172 | 0.056 | 0.393 |

- **row mass 是原始 sigmoid"未归一化"最诚实的签名**：每行权重和平均约 9.6，而不是 1。这直接解释了它为什么 PPL 更差——输出被放大约一个数量级，只能靠残差与 LayerNorm 补偿。
- 归一化变体的熵更高（3.40–3.44 vs softmax 3.315）、top-1 质量更低（0.16–0.17 vs 0.19），说明分布更平、更"弥散"；softmax 与原始 sigmoid 更尖锐。
- 头多样性：softmax 0.452 与原始 sigmoid 0.475 最高，三个归一化变体只有 0.39–0.40——它们的头之间更相似。
- 对角质量都在 0.05 左右，没有明显的位置局部性差异。

![注意力熵、稀疏度与 row mass](docs/figures/fig6_attention_entropy.png)

### 8.5 温度敏感性

- 可学习 τ 从 1.0 出发，训练后各层均值落在 **0.84–0.98**，整体平均约 **0.91**（gated 约 0.94）——网络确实倾向于更小的温度（更尖锐的分布），但只走了一小步。
- 固定 τ 扫描（seed 42，单 seed）：τ = 0.5 → **203.58**，τ = 1.0 → 206.03，τ = 2.0 → 209.91——随 τ 减小单调变好，且 τ = 0.5 已经与 softmax 的 203.92 打平。
- 但可学习 τ 停在 0.91 而不是 0.5，说明当前参数化/优化没有找到扫描揭示的最优点；也可能是扫描的单 seed 偏乐观。**这是本项目里最值得继续追的线索，但现有证据不足以定论。**

## 9. 结论

1. **归一化 sigmoid "可用但无优势"**：三种归一化变体落后 softmax 1.1–1.5 %，差距与 seed 噪声同量级；在这套 16 M 参数 / WikiText-2 / 10 epoch 的设置下，无法证明 sigmoid 更好。
2. **原始不归一化 sigmoid 明显更差**（+29 %），row mass ≈ 9.6 是直接原因；但它训练依然稳定，没有 NaN 或发散——"不归一化"损害的是质量，不是稳定性。
3. **门控与温度在这个规模下没有可测收益**：gated 的 +1.1 % 与 normalized 的 +1.5 % 不可区分，却多付了参数和延迟；温度机制也没有超过归一化 sigmoid。
4. **朴素实现下 sigmoid 系全部更慢**（6–15 %）。要验证 sigmoid 的效率优势，必须实现 kernelized / linear attention，这超出了当前代码范围。
5. **温度是唯一显示出潜力的旋钮**：固定 τ = 0.5 单 seed 追平 softmax，但可学习温度没有利用好，值得作为后续工作。

一句话版：*在这套小规模受控实验里，sigmoid 注意力能训练、能收敛、不掉点太多，但没有超过 softmax；它的优势需要线性实现和更好的温度参数化才可能兑现。*

## 10. 局限与注意事项

- **WikiText-2 很小**（2.4 M token），16 M 参数模型在 10 epoch 内远未 compute-optimal；几个 PPL 的差异可能落在 seed 噪声内，3 个 seed 只能给误差棒，不是显著性检验。
- **原始 sigmoid 的 PPL 严格来说不可与 softmax 直接比**：它的输出被 row mass 缩放，比较的其实是"带补偿的模型"。`row_mass` 指标就是为记录这一点而存在的。
- **10 epoch 偏短**：最优轮次集中在第 7–8 轮，最后两轮不再提升，说明基本到平台，但也意味着换更长训练后排序可能变化。
- **效率结论只适用于朴素 O(T²) 实现**；共享 GPU 上的计时噪声约 ±10 %，延迟取的是多次迭代中位数。
- **比较是"同主干"而非"同总参数量"**：门控多 1,056 个参数，温度多 16 个。
- **温度是每头一个标量**，不随 query 变化；query-dependent 温度不在范围内。
- **温度扫描只有 1 个 seed**，只能当趋势看。
- **WikiText-103 未运行**：`configs/experiments/wikitext103.yaml`（20 M token 子集、1 epoch）只是可扩展性检查的入口，主实验之后才做，目前没有结果。

## 11. 如何复现

```bash
pip install -r requirements.txt
python -m pytest tests -q                        # 57 个用例，CPU 约 20 s

# 管道自检：随机 token，不下载数据
python experiments/run_all.py --smoke --synthetic --seeds 42 --output-dir runs_pipeline

# 正式 smoke：每个机制 150 步，WikiText-2
python experiments/run_all.py --smoke --seeds 42 --output-dir runs_smoke

# 主网格：5 机制 × 3 seeds × 10 epochs
python experiments/run_all.py --seeds 42 123 2026 --epochs 10 \
    --output-dir runs --time-budget-min 220 --backup-dir backup

# 固定温度扫描
python experiments/temperature_sweep.py --seeds 42 --taus 0.5 1.0 2.0 --epochs 10 \
    --output-dir runs

# 聚合与出图
python experiments/collect_results.py --runs runs --out results
python visualization/make_figures.py  --runs runs --out results/figures
```

单次 run、任意机制：

```bash
python experiments/run_experiment.py --attention normalized_sigmoid --seed 123
python experiments/run_experiment.py --attention gated_sigmoid --seed 123 --epochs 2
python experiments/run_experiment.py --attention softmax --eval-only   # 只重跑评估
```

在 A10 上全部 18 次约 1.1 h（主网格 0.94 h）；按 README 的 T4 估计约 2.5–4 h（可拆成 1–2 个 Colab session）。

## 12. 目录导览

| 路径 | 职责 |
|---|---|
| `models/attention.py` | 基类 + 五种机制 + 注册表 + `build_attention` |
| `models/transformer.py` | pre-LN block、MLP、位置编码、`TransformerLM`、生成 |
| `data/wikitext.py` | 下载、GPT-2 分词、`uint16` 缓存、packing |
| `data/batching.py` | 确定性 epoch 打乱、x/y 位移、无 padding 批 |
| `training/trainer.py` | AMP、梯度累积/裁剪、验证、checkpoint、resume |
| `training/schedulers.py` | AdamW 参数分组（1-D 不衰减）、warmup + cosine |
| `training/checkpoint.py` | 原子保存/加载、weights-only `best.pt` |
| `evaluation/` | token 加权 CE/PPL、稳定性、效率、注意力统计、单 run 评估 |
| `experiments/` | 单 run、5×3 网格、温度扫描、结果聚合、共享 runner |
| `visualization/` | 10 张图的实现与 CLI |
| `utils/` | 配置合并、环境探测、日志、备份、持久化警告 |
| `configs/` | `base.yaml` + 每实验 YAML（含 WikiText-103） |
| `notebooks/` | Colab Notebook 与可直接运行的 `colab_vscode.py` |
| `tests/` | 57 个用例，覆盖注意力/模型/数据/训练/评估/效率/备份 |
| `results/` | 聚合 CSV/Markdown 与 10 张 PNG（含 fig8） |
| `backup/` | 18 份 run 的小产物（`results.json`、`metrics.csv`、`config.yaml` 等） |

> 注意：规格里的 `datasets/` 在这里叫 `data/`，避免本地包在 `sys.path` 上遮蔽 Hugging Face 的 `datasets` 库。

## 13. 仓库状态与已知问题

- 当前工作区的远端仓库是 `sigmiod-atten`（只有一个 `first commit`），本文档、`docs/` 与 `visualization/plots.py` 的修复都还未提交。
- `results/figures/` 被 `.gitignore` 排除，生成的 PNG 不会进入 git；本文嵌入的 3 张图放在 `docs/figures/`，是从 `notebooks/dsw_quickstart.ipynb` 的输出里直接抽出的原始 PNG（与 `backup/results/figures/` 逐字节一致），提交后 GitHub 可直接显示。
- notebook 内嵌 9 张图（fig1–fig7、fig9），没有 fig8；`results/figures/` 现在共 10 张，fig8 是修复 `_dig(..., 1.0)` 把默认值误当路径 key 的 bug 后重新生成的。
- `backup/` 保存了 18 次完整 run（5 机制 × 3 seed + 3 组温度扫描）；本地 `runs/` 只有 7 次完整（sigmoid / normalized 各缺 seed123，temperature 3 次均为 partial，gated 未完成），所以 `--runs runs` 聚合只会得到 7 行——完整表格请用 `--runs backup`。
- `README.md` 已增加阿里云 PAI-DSW 的完整流程；本批结果仍是在 A10 上产生的。
- `reaserch.md` 文件名是笔误（应为 research），内容是最初的项目规格，保留作为需求依据。
- 所有结果均为真实运行产物，没有手工填写或构造的数字。
