# 架构与设计不变量

## 模块边界

| 模块 | 责任 | 不负责 |
|---|---|---|
| `config.py` | 读取 YAML、校验并冻结实验参数 | 训练、写文件 |
| `data.py` | 下载、加载、分层划分、重采样、归一化 | 模型与训练 |
| `model.py` | 定义共享的 SmallCNN 与参数统计 | 选择损失或数据 |
| `losses.py` | CE、Focal、BSCE-GRA 与 stop-gradient 消融 | 反向传播、优化器 |
| `metrics.py` | 任务/校准/风险覆盖统计与温度拟合 | 访问测试集或训练 |
| `train.py` | 训练循环、inner-val 选择、一次性测试评估 | 生成报告 |
| `summarize.py` | 从原始 `metrics.json` 聚合均值/标准差 | 手填主表数字 |
| `plots.py` | 从保存的预测和指标生成图表 | 改变实验结果 |
| `cli.py` | 参数解析与命令编排 | 隐藏超参数 |

## 数据流与泄漏防线

1. `build_datasets` 用 `split_seed=2026` 对官方 train 分层切出 10% 做
   inner-val；归一化均值和标准差只由 inner-train 估计。
2. 每个 (loss, seed) 独立初始化模型，用 inner-val NLL 选最佳 epoch。
3. 训练结束后才读取官方 val，拟合只有一个参数的 temperature T。
4. 官方 test 只在此之后进入 `classification_metrics`，不存在用 test 反选
   epoch、损失、温度或阈值的路径。
5. `predictions.csv` 保存每个测试样本的索引、标签、logits、概率、预测和
   置信度，所有表格都能追溯到具体 run。

## 三种损失的最小差异

- CE：`CrossEntropyLoss`。
- Focal：`-(1-p_t)^2 log p_t`，`gamma=2`。
- BSCE-GRA：`-stopgrad(u) log p_t`，其中
  `u = ||softmax(z) - onehot(y)||_2^2`（标准 Brier 形式）。
- 消融 `bsce_gra_no_sg`：去掉 `stopgrad` 的同一权重，其他设置完全相同。

只有权重是否 detach 不同，因此消融控制变量清晰。梯度正确性与 detach 差异
由 `tests/test_losses.py` 自动检查。

## 可复现性设计

- 种子同时固定 Python `random`、NumPy 和 PyTorch；每个 run 独立设置种子。
- 训练/验证/校准/测试的 DataLoader 构造与 batch size 写入配置。
- 每个结果目录包含 `metrics.json`、`history.csv`、`predictions.csv`、
  `config_resolved.json`；权重仅放被忽略的 `artifacts/checkpoints`。
- `results/summary/seed_metrics.csv` 和 `summary.csv` 由脚本从原始结果
  生成，均值与标准差不是手抄。
- CPU 上受线程调度影响的 wall-clock 时间会有波动，但预测与指标由固定种子
  和小规模数据决定；报告只报告观测均值和标准差，不做显著性夸大。

## 目录

```text
configs/      版本化实验配置
data/         数据说明（原始 npz 被忽略）
docs/         架构、实验协议、结果与复现说明
results/      raw 运行记录、summary 聚合表、figures 图表
scripts/      下载与一键复现入口
src/          可安装的 calibration_medmnist 包
tests/        单元与合成数据端到端冒烟测试
.github/      CI 与 Pull Request 模板
```
