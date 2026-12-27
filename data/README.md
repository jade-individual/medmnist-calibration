# 数据说明：PneumoniaMNIST

## 来源与许可证

- 数据集：MedMNIST v2 的 PneumoniaMNIST 子集，二分类（0 = normal，1 = pneumonia）。
- 官方入口：<https://medmnist.com/>。
- 下载地址：<https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1>。
- 许可：Creative Commons Attribution 4.0 International（CC BY 4.0）。
- 下载日期：2026-12-22。
- 原始文件：`data/raw/pneumoniamnist.npz`（不提交到 Git）。
- 文件大小：4,170,669 字节；MD5：`28209eda62fecd6e6a2d98b1501bb15f`；
  SHA-256：`e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8`。

MedMNIST v2 将 Kermany 等公开的 5,856 张儿童胸部 X 光片整理为固定
28×28 灰度数组。本项目仅做公开基准上的算法实验，不构成临床验证，也不能
用于医疗诊断。数据文件只包含图像和标签，不包含额外个人身份信息。

## 数组与划分

`pneumoniamnist.npz` 含 `train_images`、`val_images`、`test_images`
（形状为 (N, 28, 28)，uint8）及对应 `*_labels`（形状 (N, 1)）。

| 官方划分 | 图像数 | normal | pneumonia | 本项目用途 |
|---|---:|---:|---:|---|
| train | 4708 | 1214 | 3494 | 再分层划为 inner-train / inner-val |
| val | 524 | 135 | 389 | 仅拟合温度 T（calibration） |
| test | 624 | 234 | 390 | 方案冻结后只评估一次 |

官方 train 用分层随机划分（`split_seed=2026`、10% 验证）得到 inner-train
4237 张和 inner-val 471 张。inner-val 只用于选择最佳 epoch；官方 val
不参与模型选择，只用于拟合一个标量温度；官方 test 不用于训练、早停、阈值
或温度拟合。划分索引和归一化参数写入
`results/splits/split_seed2026.json`，供独立复核。

## 预处理

1. 将 uint8 像素除以 255，转为单通道 float32。
2. 双线性插值到 64×64（与损失无关，所有方法相同）。
3. 用 inner-train 的均值 0.5720、标准差 0.1650 做 z-score；该统计量不来自
   官方 val/test。
4. 本项目不使用数据增强、类别权重或 Mixup，以保持三种损失比较公平。

## 复现下载

```powershell
python -m calibration_medmnist.cli download --root data/raw
```

下载后应核对上面的 SHA-256。原始数据不进入 Git；缺少压缩包时运行下载命令
即可重建，不提交数据集副本。

## 引用

1. Yang J, Shi R, Wei D, et al. MedMNIST v2 — A large-scale lightweight
   benchmark for 2D and 3D biomedical image classification. Scientific Data,
   2023, 10: 41. <https://doi.org/10.1038/s41597-022-01721-8>.
2. Kermany D S, Goldbaum M, Cai W, et al. Identifying medical diagnoses and
   treatable diseases by image-based deep learning. Cell, 2018, 172(5):
   1122–1131. <https://doi.org/10.1016/j.cell.2018.02.010>.
