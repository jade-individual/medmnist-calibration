# calibration-medmnist

课程规模复现 **BSCE-GRA: Uncertainty Weighted Gradients for Model
Calibration**（CVPR 2025），在 PneumoniaMNIST 上比较 CE、Focal 与
BSCE-GRA，并把概率校准与选择性预测放在同一套可审计的评测流程里。

项目为《深度学习》课程期末项目 4（医疗图像分类的校准与选择性预测）。
所有结论来自本仓库实际运行，不复制论文的 ImageNet/CIFAR 数字。

## 结果摘要

主实验为 CE / Focal (γ=2) / BSCE-GRA（β=γ=2）三种损失 × 3 个随机种子，
另做 3 个 BSCE-GRA 去掉 stop-gradient 的消融运行，共 12 个 run。
测试集为官方 PneumoniaMNIST test（624 张），只在模型与温度冻结后使用。

| 指标（3 种子均值 ± SD） | CE | Focal | BSCE-GRA |
|---|---:|---:|---:|
| Accuracy ↑ | **0.8488 ± 0.0138** | 0.8312 ± 0.0131 | 0.8333 ± 0.0032 |
| AUROC ↑ | 0.9547 ± 0.0085 | 0.9556 ± 0.0051 | **0.9589 ± 0.0054** |
| ECE（缩放前）↓ | 0.0545 ± 0.0159 | 0.0320 ± 0.0036 | **0.0306 ± 0.0060** |
| AUGRC ↓ | **0.0340 ± 0.0035** | 0.0410 ± 0.0055 | 0.0397 ± 0.0025 |

关键结论：BSCE-GRA 的 ECE 最低，但 CE 的任务性能和选择性风险（AUGRC）
更好；用官方 val 拟合的温度 T 在官方 test 上反而使 ECE/NLL 变差，说明
校准拟合没有跨分布迁移。全部数字、可靠性图与逐种子记录见
[docs/results.md](docs/results.md) 和 [results/summary](results/summary/)。
这些是课程规模的描述性结果，不宣称统计显著，也不能用于临床诊断。

## 数据与实验边界

- 数据：PneumoniaMNIST（MedMNIST v2，CC BY 4.0），官方 train/val/test
  分别为 4708/524/624 张 28×28 灰度图；不提交原始数据，下载后 SHA-256
  为 `e1792d3f...50cd8`。
- 训练/验证/测试角色：
  - 官方 train 分层切为 **inner-train 4237 / inner-val 471**；
  - **官方 val 524** 只拟合一个标量温度 T；
  - **官方 test 624** 只在模型选择与温度冻结后评估一次。
- 预处理：双线性 64×64；归一化统计只在 inner-train 上估计；无增强。
- 模型：三个 Conv–BN–ReLU–MaxPool 块（16/32/64）+ GAP + dropout 0.2 +
  Linear(64→2)，共 **23,538** 个可训练参数。
- 训练：AdamW，lr=1e-3，weight decay=1e-4，batch 64，最多 30 epoch，
  patience 8；用 inner-val NLL 选最佳 epoch，三种损失共用同一预算。
- 硬件：CPU-only（Intel i7-1185G7，8 逻辑线程，16 GB RAM，无 CUDA）。
  12 个 run 约 40 分钟；不需要 GPU。

完整协议、研究假设与固定控制变量见
[docs/experiments.md](docs/experiments.md)；架构与数据流见
[docs/architecture.md](docs/architecture.md)。

## 快速开始

在仓库根目录运行（Windows PowerShell；其他系统换用对应激活脚本）。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
python -m calibration_medmnist.cli download --root data/raw
```

### 一键复现

```powershell
python scripts/reproduce.py --config configs/default.yaml --force
```

在 CPU 上约 40 分钟，会写入 `results/raw`、`results/summary` 和
`results/figures`。如果只想验证流程，使用约几十秒的轻量冒烟配置：

```powershell
python -m calibration_medmnist.cli suite --config configs/smoke.yaml --output artifacts/smoke/raw --checkpoint-dir artifacts/smoke/checkpoints --force
python -m calibration_medmnist.cli summarize --results artifacts/smoke/raw --output artifacts/smoke/summary
```

预期输出：4 个 `{loss}_seed0` run，`summary.json` 的 `n_runs=4`，
`pytest` 19 项通过。

### 单 run、汇总与图

```powershell
python -m calibration_medmnist.cli train-one --config configs/default.yaml --loss bsce_gra --seed 0 --output results/raw --checkpoint-dir artifacts/checkpoints --force
python -m calibration_medmnist.cli summarize --results results/raw --output results/summary
python -m calibration_medmnist.cli figures --results results/raw --summary results/summary/summary.json --output results/figures --data-root data/raw
```

## 仓库结构

```text
src/calibration_medmnist/   可安装的业务包（数据、损失、模型、训练、指标、绘图）
tests/                     单元与合成数据端到端冒烟测试（19 项）
configs/                   default.yaml（完整实验）与 smoke.yaml（快速冒烟）
data/                       数据来源/许可证/划分/校验值说明（原始 npz 被忽略）
docs/                       架构、协议、结果、复现说明
scripts/                    下载与一键复现入口
results/raw/                12 个 run 的指标、历史、逐样本预测与有效配置
results/summary/            由脚本生成的逐种子与均值±标准差表
results/figures/            报告图（训练、可靠性、风险覆盖、错误图等）
.github/                    CI 质量门禁与 PR 模板
```

核心实现：`src/calibration_medmnist/losses.py` 的 `BSCEGRALoss` 使用
`-stop_gradient(u) * CE`，其中 `u = ||softmax(z) - y_onehot||_2^2`；
消融 `bsce_gra_no_sg` 仅把 `detach` 去掉。梯度正确性、detach 前后的
梯度差异、ECE/风险曲线、数据防泄漏均有测试。

## 验证

```powershell
ruff format --check .
ruff check .
pytest
```

本地结果：**19 passed**，Ruff 格式/静态检查通过；`.github/workflows/ci.yml`
在 GitHub push/PR 时运行同一组检查（Actions 固定到 commit SHA）。
换机复现步骤见 [docs/reproducibility.md](docs/reproducibility.md)。


## 已知限制

- 只复现了课程规模的单一 PneumoniaMNIST 子集；没有 CIFAR/ImageNet，也没有
  预训练权重，绝对数值不能与 BSCE-GRA 原论文对比。
- 官方 test 的阳性比例和 train/val 不同，导致 val 拟合的温度与 test 不
  迁移；报告把该失败作为分析结果如实呈现，并未用 test 反调 T。
- 3 个种子只用于均值±SD 描述，不做显著性或因果推断；没有独立临床验证。
- 温度缩放没有在 test 上改善校准；不能据此说“温度缩放一般无效”。

## 数据与学术规范

- 数据集：MedMNIST v2 PneumoniaMNIST，CC BY 4.0；
  引用 Yang et al., *Scientific Data* 10, 41 (2023)，DOI
  [10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)。
  原始数据来源与校验见 [data/README.md](data/README.md)。
- 主方法：Lin, Tao, Dong, Xu，*Uncertainty Weighted Gradients for Model
  Calibration*，CVPR 2025，DOI 10.1109/CVPR52734.2025.01444；官方实现
  `https://github.com/Jinxu-Lin/BSCE-GRA`（MIT），本地审计版本
  `659f0dcc0b30205a3cbfaec5f7fb0fd025c60de8`。本项目按论文公式独立实现，
  未整体复制官方代码；超参数与课程设置差异见报告第 4 节。
- 项目的代码、图表与文字使用生成式 AI 辅助起草/调试；所有实验指标由
  本地脚本生成并可追溯到 `results/raw`，提交前应由提交者独立复跑与核对。
- 本项目不收集新的医疗数据，不用于医疗诊断；详见 [SECURITY.md](SECURITY.md)
  和报告“局限与伦理”。

## 许可证

本仓库代码使用 [MIT License](LICENSE)。数据、校徽与引用文献的许可归各自
权利人。
