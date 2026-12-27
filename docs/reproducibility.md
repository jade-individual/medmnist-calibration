# 复现与本机交接说明

## 已验证环境

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 10 专业版 10.0.19045 |
| CPU | Intel Core i7-1185G7，4 核 8 逻辑线程 |
| 内存 | 16 GB |
| Python | 3.12.14 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| CUDA | 不可用（使用 CPU；驱动的 MX450 仅 2 GB，不参与训练） |
| 依赖锁定 | `requirements.lock`（2026-12-22 实测） |

指导书建议 Python 3.10/3.11；本机已配置 Python 3.12.14，因此按实际环境
运行，并在 `pyproject.toml` 中声明支持范围 `>=3.10,<3.13`。如果换机，
使用 Python 3.12 和锁定的 CPU 依赖即可，不必安装 CUDA。

## 从零复现

```powershell
cd <repo-root>
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
python -m calibration_medmnist.cli download --root data/raw
python scripts/reproduce.py --config configs/default.yaml --force
```

一次运行会下载/校验数据、训练 4 个损失（含消融）×3 个种子、生成汇总表与
报告用图。若已完成某些 run，可以不加 `--force` 继续；删除单个 run 目录
可只重算那个 run。不会自动下载预训练权重（项目从随机初始化学起）。

## 在另一台机器上只续跑

1. 复制仓库（不含 `data/raw` 与 `artifacts/` 也能继续）。
2. 按上面的命令安装依赖。
3. 若已有 `results/raw`，可以运行 `python -m calibration_medmnist.cli summarize`
   与 `figures` 而复用结果；若要重新训练：
   `python -m calibration_medmnist.cli suite --config configs/default.yaml --force`。
4. 预期完整运行约 1–2 小时（CPU），数据仅约 4 MB，无需 GPU。
5. 验收命令：`ruff check .`、`ruff format --check .`、`pytest`。

## 避免破坏可复现性

- 不要修改 `results/raw/` 下的 JSON/CSV；如需改表，改汇总脚本。
- 不要在 test 上重新选 epoch、温度或阈值。温度只从官方 val 拟合。
- 不要把 `data/raw/pneumoniamnist.npz` 或 `artifacts/` 加入 Git。
- 变换 CPU/GPU 或线程数后，wall-clock 时间会变；固定种子下预测应仅在
  浮点并行累加误差范围内波动。
- 新机器若无法使用 `python` 命令，可替换为对应虚拟环境的绝对解释器路径。

## 常见问题

- `FileNotFoundError: ...pneumoniamnist.npz`：先运行 `download` 命令。
- `ModuleNotFoundError: calibration_medmnist`：在仓库根目录执行
  `python -m pip install -e . --no-deps`；或设置 `PYTHONPATH=src`。
- 中文字体不足只影响本地绘图标题；图中的文字为英文，报告为独立 PDF，
  不会影响结果。
- 若只需快速验证流程，使用 `configs/smoke.yaml`，约几十秒，不用于报告数字。
