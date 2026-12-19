# Wave 6 报告 — Module ④ 闭环自进化（Polyp）+ 跨模态满血验证（ISIC / BUSI）

- 数据：Polyp / ISIC / BUSI 1%，`data_v3`，seed 42；评价口径沿用 `eval_baselines`（bicubic 1024，GT>127，Dice/IoU 原图，HD95/ASD@224）
- 选型纪律：所有 `(lambda, alpha)` 只在各自 val 集上选择，测试集只做一次性验证

## 1. Part A — Module ④ L2 锚定 AlignCue 闭环自进化（Polyp）

- 伪标签：13 张 GT + 646 张高置信无标注图（Top-50%，TTA 软标签）

### 1.1 Polyp_val 选型（145 张，`dense_top1`）

| 候选（theta） | val Dice |
|---|---|
| lam5.0_a0.25 | 89.96 **← 选中** |
| lam5.0_a1.0 | 89.96 |
| lam5.0_a0.5 | 89.91 |
| lam1.0_a0.25 | 89.89 |
| lam0.1_a0.25 | 89.88 |
| theta0 | 89.86 |
| lam0.1_a0.5 | 89.82 |
| lam1.0_a0.5 | 89.78 |
| lam1.0_a1.0 | 84.67 |
| lam0.1_a1.0 | 82.35 |

### 1.2 一次性测试集结果（798 张，5 域）

| 变体 | Dice | IoU | HD95-224 | Δ vs 83.34 |
|---|---|---|---|---|
| theta0_dense_top1_512 | 83.34 | 77.07 | 20.71 | +0.00 |
| theta0_dense_top1_dual | 83.17 | 76.88 | 20.82 | -0.17 |
| co_dense_top1_512 | 83.20 | 76.92 | 20.71 | -0.13 |
| co_dense_only_512 | 82.40 | 75.91 | 22.41 | -0.94 |

| 域 | n | theta0 dense_top1 | 双尺度 512+768 | 闭环 dense_top1 | 闭环 dense_only |
|---|---|---|---|---|---|
| Kvasir| 100| 90.21| 89.68| 89.51| 90.33 |
| CVC-ClinicDB| 62| 81.64| 81.42| 81.63| 81.01 |
| CVC-ColonDB| 380| 78.41| 77.93| 78.06| 78.06 |
| CVC-300| 60| 91.59| 91.62| 91.65| 90.59 |
| ETIS-LaribPolypDB| 196| 74.84| 75.19| 75.16| 71.99 |

### 1.3 5 域 top-1 命中率

| 域 | theta0 | theta_co | Δ |
|---|---|---|---|
| Kvasir | 99.00% | 99.00% | +0.00 |
| CVC-ClinicDB | 93.55% | 93.55% | +0.00 |
| CVC-ColonDB | 89.21% | 88.95% | -0.26 |
| CVC-300 | 100.00% | 100.00% | +0.00 |
| ETIS-LaribPolypDB | 83.67% | 83.67% | +0.00 |

## 2. Part B — 跨模态满血验证

### 2.1 ISIC 1%（1000 张）

| 方案 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| Control | 87.47 | 87.99 | 88.00 | 88.04 | 88.10 |
| Exp6A（无 Bug 满血） | 89.22 | 88.93 | 89.28 | 88.99 | 89.25 |
| Exp6A + 闭环（theta0） | — | — | — | 88.99 | 89.25 |

### 2.2 BUSI 1%（130 张）

| 方案 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| Control | 68.04 | 41.60 | 80.78 | 65.63 | 69.73 |
| Exp6B（无 Bug 满血） | 68.14 | 64.71 | 70.46 | 68.84 | 70.20 |
| Exp6B + 闭环（a1.0） | — | — | — | 70.21 | 71.06 |

### 2.3 逐轮验证曲线

| epoch | ISIC IoU | ISIC F1 | BUSI IoU | BUSI F1 |
|---|---|---|---|---|
| 0 | 0.6803 | 0.7849 | 0.5363 | 0.6310 |
| 1 | 0.8197 | 0.8910 | 0.5571 | 0.6532 |
| 2 | 0.8311 | 0.8998 | 0.5876 | 0.6818 |
| 3 | 0.8166 | 0.8881 | 0.6140 | 0.7126 |
| 4 | 0.8096 | 0.8842 | 0.5910 | 0.6855 |
| 5 | 0.8205 | 0.8909 | 0.5944 | 0.6870 |
| 6 | 0.8230 | 0.8922 | 0.5775 | 0.6736 |
| 7 | 0.8283 | 0.8966 | 0.6009 | 0.6891 |
| 8 | 0.8250 | 0.8941 | 0.5969 | 0.6902 |
| 9 | 0.8201 | 0.8897 | 0.5839 | 0.6774 |
| 10 | 0.8229 | 0.8922 | 0.6080 | 0.6979 |
| 11 | 0.8271 | 0.8950 | 0.5909 | 0.6851 |
| 12 | 0.8282 | 0.8958 | 0.5927 | 0.6842 |
| 13 | 0.8317 | 0.8974 | 0.6043 | 0.7007 |
| 14 | 0.8315 | 0.8974 | 0.5941 | 0.6865 |
| 15 | 0.8336 | 0.8987 | 0.6196 | 0.7103 |
| 16 | 0.8280 | 0.8953 | 0.6109 | 0.7017 |
| 17 | 0.8293 | 0.8957 | 0.5957 | 0.6883 |
| 18 | 0.8290 | 0.8958 | 0.6014 | 0.6936 |
| 19 | 0.8308 | 0.8970 | 0.6071 | 0.7000 |
| 20 | 0.8307 | 0.8969 | 0.6070 | 0.6998 |

## 3. 七测试集总览（Dice）

| 测试集 | n | Control | 新方法（最佳可部署） | Δ |
|---|---|---|---|---|
| Kvasir | 100 | 87.46 | 90.21（Exp5Fix_A dense_top1） | +2.75 |
| CVC-ClinicDB | 62 | 78.52 | 81.64（Exp5Fix_A dense_top1） | +3.11 |
| CVC-ColonDB | 380 | 76.27 | 78.41（Exp5Fix_A dense_top1） | +2.14 |
| CVC-300 | 60 | 90.53 | 91.59（Exp5Fix_A dense_top1） | +1.06 |
| ETIS-LaribPolypDB | 196 | 74.66 | 74.84（Exp5Fix_A dense_top1） | +0.18 |
| ISIC | 1000 | 87.47 | 89.25（Exp6A dense_top1） | +1.78 |
| BUSI | 130 | 68.04 | 70.20（Exp6B dense_top1） | +2.16 |

## 4. 结论

1. **双尺度**：512+768 -0.17 pp（相对 512 单尺度）。
2. **闭环 AlignCue**：val 选中 `lam5.0_a0.25`，测试集 `dense_top1` -0.13 pp。
3. **ISIC 满血**：最佳可部署 89.25，Control 87.47。
4. **BUSI 满血**：最佳可部署 70.20，Control 68.04。

> 单 seed；闭环部分为不重训 SAM2 的推理头自进化，收益应解读为提示质量而非表征变化。

## 5. 产物

| 路径 | 内容 |
|---|---|
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/partA/summary.json` | 闭环选型、测试结果、命中率 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/exp6a_isic_fullfix/best_model.pth` | Exp6A 权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/exp6b_busi_fullfix/best_model.pth` | Exp6B 权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/eval_exp6a/summary_w5f.json` | ISIC 5 模式 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/eval_exp6b/summary_w5f.json` | BUSI 5 模式 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/closed_isic/summary.json` | ISIC 闭环结果 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave6_20261213/closed_busi/summary.json` | BUSI 闭环结果 |
