# 实验协议与可追溯性

## 研究问题与预先假设

**问题**：在课程规模的 PneumoniaMNIST 二分类上，BSCE-GRA 是否比 CE 和
Focal 在准确率/排序不大幅下降的同时改善概率校准，并是否带来更好的低置信度
转人工风险—覆盖表现？

- H1：BSCE-GRA 有望降低 ECE、NLL 或 Brier，而 AUROC/准确率不显著下降。
- H2：用官方 val 拟合的单一温度缩放可改善 CE/Focal 的 NLL；对于已经较
  校准的 BSCE-GRA 改善可能较小。温度绝不用官方 test 拟合。
- H3：更好 ECE 不必然等于更好 AUGRC，因此同时报告可靠性、AUROC 和
  AURC/AUGRC。
- H4：去掉 stop-gradient 会改变梯度权重；其效果是观察性消融，不预设方向。

以上假设在运行主实验前写入本文件；结论按实际观测报告，不因负结果改口径。

## 实验矩阵（12 次独立 run）

| 组别 | 损失 | 种子 | 数量 | 说明 |
|---|---|---:|---:|---|
| 主对照 | CE | 0,1,2 | 3 | 基线 |
| 主对照 | Focal (`gamma=2`) | 0,1,2 | 3 | 校准相关基线 |
| 主方法 | BSCE-GRA (p=2, gamma=2) | 0,1,2 | 3 | 权重 stop-gradient |
| 关键消融 | BSCE-GRA 无 stop-gradient | 0,1,2 | 3 | 仅去掉权重 detach |

## 固定控制变量

- 数据：PneumoniaMNIST 28×28 灰度，双线性 64×64；官方 train 内层 90/10
  stratified 切分（split seed 2026）；无增强。
- 模型：3 个 Conv-BN-ReLU-MaxPool 块（16/32/64），GAP，dropout 0.2，
  Linear(64→2)；23,538 个可训练参数。
- 优化：AdamW，lr=0.001，weight_decay=0.0001，batch=64，最多 30 epoch，
  patience=8；目标损失是唯一的因变量。
- 模型选择：inner-val 交叉熵最小；相同 patience 规则；所有种子都报告。
- 校准：官方 val（524 张）仅拟合标量 T；官方 test（624 张）最终一次性评估。
- 任务指标：Accuracy、AUROC、Macro-F1、sensitivity、specificity。
- 校准：NLL、Brier（两类概率平方误差之和）、ECE（15 等宽分箱）、
  adaptive ECE、可靠性图（含每箱样本数）。
- 选择性预测：按 max softmax 降序，报告 80%/90%/100% coverage 的 selective
  risk，以及 AURC 与 AUGRC。AUGRC 的 generalized risk 为
  (1/N)Σ 1[error_i]1[confidence_i≥τ]。
- 效率：参数量、训练总耗时、CPU 推理 ms/样本（warm-up 2 遍、计时 3 遍）。

## 运行编号与追溯字段

Run 名为 `{loss}_seed{seed}`，例如 `bsce_gra_seed1`。每个 run 目录保存：

| 文件 | 内容 |
|---|---|
| `config_resolved.json` | 完整有效配置 |
| `history.csv` | 每 epoch 目标、val NLL/Acc/AUROC、耗时 |
| `metrics.json` | 全部标量、分箱表、风险曲线、温度 T、效率 |
| `predictions.csv` | 每测试样本的 index/logits/概率/置信度/预测 |

汇总文件 `results/summary/seed_metrics.csv`（逐种子）、`summary.csv`（长表
均值±标准差）、`summary.json` 均由 `summarize` 脚本重算。

## 原始运行命令

```powershell
python -m calibration_medmnist.cli suite --config configs/default.yaml --output results/raw --checkpoint-dir artifacts/checkpoints --force
python -m calibration_medmnist.cli summarize --results results/raw --output results/summary
python -m calibration_medmnist.cli figures --results results/raw --summary results/summary/summary.json --output results/figures --data-root data/raw
```

## 实际环境

- Windows 10 (10.0.19045), Intel Core i7-1185G7 4 核 8 逻辑线程, 16 GB RAM。
- Python 3.12.14；PyTorch 2.15.0+cpu；CUDA 不可用（未用 GPU）。
- torchvision 0.29.2+cpu, NumPy 2.3.5, pandas 3.0.1, scikit-learn 1.10.0,
  SciPy 1.18.1, matplotlib 3.11.2, MedMNIST 3.0.2。
- 与指导书建议的 3.10/3.11 不同，本项目使用已配置的 3.12.14 并在 README
  声明；所有依赖和测试在该环境实测通过。
