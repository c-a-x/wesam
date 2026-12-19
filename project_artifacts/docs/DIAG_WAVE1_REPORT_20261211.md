# Wave-1 数据与推理误差诊断报告（2026-12-11）

- **对象**：Polyp 1%（13 张标注）对照组，`anchor_pilot_20261210/control/Polyp_1pct/seed42/best_model.pth`
- **约束**：全程只读。未修改 DuetSAM 任何源码；未覆盖任何已有实验目录；所有新脚本与输出均在
  `experiments/semi_supervised/benchmark/diag_wave1_20261211/`
- **结论摘要**：
  1. **数据侧没有问题**：7 组 mask 全部是严格二值 `{0,255}`，`>0` 与 `>127` 在 798 张测试图上**逐像素完全一致**；训练日志中**没有任何一次**实例截断（>50）。
  2. **推理侧的主要误差不是模型分割能力，而是提示定位**：IFP 点落在 GT 外时平均 Dice 只有 **4.41%**，落在 GT 内时 **86.55%**；ETIS 命中率仅 83.67%，32 张未命中图平均 Dice 0.54，仅这一项就解释了 ETIS 与其它域的全部差距。
  3. **单点提示是硬瓶颈**：同一个网络、同一权重，把提示换成 GT 内部单点 → 均值 Dice **+5.27pp**（86.76）；换成 GT 外接框 → **+9.43pp**（90.92）；完全去掉提示 → 21.21。
  4. **多连通域病灶被系统性低估**：GT 含 ≥2 个连通域的样本（全局 5.26%）平均 Dice 66.32，单连通域 79.20；Kvasir 23% 的图是多连通域（71.65 vs 92.18）。
  5. **SAM 自带 IoU 头选 mask 不可用**：3 候选里 oracle 选最优可达 85.39（+3.90pp），而按 SAM IoU 头选只有 81.36（比单 mask 解码还低 0.13pp）——候选里有好 mask，选择器选不出来。
  6. 训练/评测预处理不一致（训练=等比缩放+补边，评测=直接压成 1024²）在 20 张/集抽样上**没有系统性影响**（82.68 vs 82.75），不是主因。

---

## 1. 评测口径核对（`sam_baselines_data/eval_baselines.py`）

### 1.1 关键事实

| 项目 | 实际实现 |
|---|---|
| 图像预处理（duetsam） | `PIL` 读 RGB → 直接 `resize((1024,1024), BICUBIC)` → `/255`（**不保持长宽比、无 padding**） |
| GT 读取 | `Image.open(...).convert("L") > 127`（原图分辨率） |
| 预测二值化 | `sigmoid(logits) > 0.5`（1024 网格） |
| Dice / IoU | 预测先 `NEAREST` 缩放回 **GT 原图尺寸**，与 `GT>127` 计算 |
| HD95 / ASD | 预测与 GT 都 `NEAREST` 缩放到 **224×224**，`medpy.metric.binary.hd95/asd`，`voxelspacing=1` |
| 空集规则 | GT 与预测都空 → Dice=IoU=1、距离=0；只有一方空 → Dice=IoU=0、距离=NaN |
| 汇总 | 逐图求均值；HD95/ASD 用 `nanmean` |

### 1.2 核心代码摘录

```python
def resize_mask(mask, size, nearest=True):
    array = Image.fromarray(mask.astype(np.uint8) * 255)
    array = array.resize(size, Image.NEAREST if nearest else Image.BILINEAR)
    return (np.asarray(array) > 127).astype(np.uint8)

def metrics(pred, gt, spacing=1.0, distance=True):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0, 1.0, 0.0, 0.0
    if not gt.any() or not pred.any():
        return 0.0, 0.0, float("nan"), float("nan")
    inter = np.logical_and(pred, gt).sum()
    dice = 2.0 * inter / (pred.sum() + gt.sum())
    iou = inter / np.logical_or(pred, gt).sum()
    if not distance:
        return float(dice), float(iou), float("nan"), float("nan")
    from medpy.metric.binary import hd95, asd
    return float(dice), float(iou), float(hd95(pred, gt, voxelspacing=spacing)),
           float(asd(pred, gt, voxelspacing=spacing))
```

```python
# 主循环
image = load_rgb(Path(image_path), evaluator.image_mode, evaluator.input_size)  # 1024 方形
gt = np.asarray(Image.open(gt_path).convert("L")) > 127
pred = evaluator.predict(image)                      # sigmoid>0.5 @1024
pred_full = resize_mask(pred, (gt.shape[1], gt.shape[0]))
pred_224 = resize_mask(pred, (SIZE, SIZE))
gt_224 = resize_mask(gt.astype(np.uint8), (SIZE, SIZE))
dice_o, iou_o, _, _ = metrics(pred_full, gt, distance=False)
dice_2, iou_2, hd_2, asd_2 = metrics(pred_224, gt_224)
```

---

## 2. 任务 1：Mask 灰度与实例截断排查

### 2.1 训练日志中的实例截断

- 扫描 `$CTRL/run.log` 全部 **7410 行**，用正则 `^\s*\d+\s*$` 匹配 `adaptation.py:165` 的 `print(num_insts)` 输出。
- 结果：**0 次**。本次训练从未触发 `num_insts > 50` 的 `reduce_instances`。
- 数值范围：不适用（无样本）。

### 2.2 GT 灰度统计（7 组）

| 组 | n | 唯一灰度>2 的图 | 非零灰度种类>50 的图 | 最大唯一灰度数 | 严格 {0,255} | 面积差(>0 − >127) 均值 | 面积差最大 |
|---|---|---|---|---|---|---|---|
| Polyp_train | 1305 | 0 | 0 | 2 | 1305 | 0.0 px | 0 |
| Polyp_val | 145 | 0 | 0 | 2 | 145 | 0.0 px | 0 |
| Kvasir | 100 | 0 | 0 | 2 | 100 | 0.0 px | 0 |
| CVC-ClinicDB | 62 | 0 | 0 | 2 | 62 | 0.0 px | 0 |
| CVC-ColonDB | 380 | 0 | 0 | 2 | 380 | 0.0 px | 0 |
| CVC-300 | 60 | 0 | 0 | 2 | 60 | 0.0 px | 0 |
| ETIS-LaribPolypDB | 196 | 0 | 0 | 2 | 196 | 0.0 px | 0 |

> 每一组的 `max_unique_example` 都形如 `[<文件名>, 2, [0, 255]]`，即仅 0 与 255 两种灰度。

### 2.3 `>0` vs `>127` 的严格等价性

- 对 5 个测试集 **798 张** GT 逐像素做 `np.array_equal(mask > 0, mask > 127)`：
  **798 / 798 完全一致**。
- 因此「用 `>0` 与 `>127` 重算 5 域 Dice/IoU/HD95」的差异在数学上恒为 **0.000**（无需重新推理即可判定；面积差表也全部为 0）。
- 结论：**不存在非二值 GT 导致的指标口径风险**，此前对 mask 灰度的怀疑可以排除。

---

## 3. 任务 2：零训练权重推理诊断

- 权重：`$CTRL/best_model.pth`（第 6 轮，验证 IoU 0.8240）+ `$CTRL/ifp_alignment/ifp_medical_foreground_best.pt`
- 全部 5 个测试集 **798 张**，单卡推理总耗时 **472.9 s**
- 所有变体均使用同一图像预处理、同一 `sigmoid>0.5`、同一指标代码（直接 import `eval_baselines`）

### 3.1 硬性自检（IFP top-1，必须与已有 summary 一致）

| 测试集 | 本次 Dice | summary Dice | Δ | 本次 IoU | summary IoU | Δ | 本次 HD95 | summary HD95 | Δ |
|---|---|---|---|---|---|---|---|---|---|
| Kvasir | 87.46 | 87.46 | 0.00 | 80.98 | 80.98 | 0.00 | 24.13 | 24.13 | 0.00 |
| CVC-ClinicDB | 78.52 | 78.52 | 0.00 | 72.03 | 72.03 | 0.00 | 25.15 | 25.15 | 0.00 |
| CVC-ColonDB | 76.27 | 76.27 | 0.00 | 69.22 | 69.22 | 0.00 | 26.59 | 26.59 | 0.00 |
| CVC-300 | 90.53 | 90.53 | 0.00 | 84.08 | 84.08 | 0.00 | 6.68 | 6.68 | 0.00 |
| ETIS-LaribPolypDB | 74.66 | 74.66 | 0.00 | 68.63 | 68.63 | 0.00 | 31.19 | 31.19 | 0.00 |
| **均值** | **81.49** | **81.49** | **0.00** | 74.99 | 74.99 | 0.00 | 22.75 | 22.75 | 0.00 |

> 最大绝对偏差 **0.00**（阈值要求 0.05）。脚本口径与正式评测完全一致，后续结论可信。

### 3.2 (A) 逐图失败分析（IFP top-1，GT 以 `>127` 为准）

命中定义：把 1024 空间的提示点按 `x·W/1024, y·H/1024` 映射回原图最近像素，判断该像素 `GT>127`。

| 测试集 | n | 命中率 | 命中 Dice | 未命中 Dice | 未命中数 | Dice<0.3 占比 | 0.3–0.7 占比 | ≥0.7 占比 | 多连通域占比 | 多连通域 Dice | 单连通域 Dice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kvasir | 100 | 99.0% | 88.34 | 0.00 | 1 | 2.0% | 13.0% | 85.0% | 23.0% | 71.65 | 92.18 |
| CVC-ClinicDB | 62 | 93.55% | 83.94 | 0.51 | 4 | 9.68% | 14.52% | 75.81% | 16.13% | 54.75 | 83.10 |
| CVC-ColonDB | 380 | 89.21% | 84.53 | 7.98 | 41 | 12.11% | 11.05% | 76.84% | 0.79% | 69.55 | 76.32 |
| CVC-300 | 60 | 100.0% | 90.53 | — | 0 | 0.00% | 6.67% | 93.33% | 0.00% | — | 90.53 |
| ETIS-LaribPolypDB | 196 | 83.67% | 89.12 | 0.54 | 32 | 16.84% | 5.61% | 77.55% | 3.06% | 63.53 | 75.01 |
| **全体** | **798** | **90.23%** | **86.55** | **4.41** | **78** | 10.90% | 9.90% | 79.20% | 5.26% | **66.32** | **79.20** |

> 连通域用 8 邻接 `scipy.ndimage.label`。命中/未命中分组差 ≈ **82 个百分点**。
> 逐集恒等式校验：命中率×命中 Dice + (1−命中率)×未命中 Dice 与表 3.1 的 mean Dice 完全吻合（如 ETIS：0.8367×89.12 + 0.1633×0.54 = 74.66）。

### 3.3 (B) 同权重七种提示方案

**Dice（%）**

| 方案 | Kvasir | CVC-ClinicDB | CVC-ColonDB | CVC-300 | ETIS-LaribPolypDB | 均值 |
|---|---|---|---|---|---|---|
| ifp_top1（基线） | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | 81.49 |
| ifp_top3 | 87.58 | 79.22 | 77.08 | 90.37 | 74.50 | 81.75 |
| ifp_top1_mm_iou | 87.58 | 77.74 | 76.34 | 90.52 | 74.61 | 81.36 |
| ifp_top1_mm_oracle | 91.17 | 84.76 | 81.29 | 92.57 | 77.16 | 85.39 |
| gt_point | 87.90 | 84.41 | 84.25 | 90.36 | 86.87 | 86.76 |
| gt_bbox | 84.05 | 91.84 | 91.79 | 93.61 | 93.33 | 90.92 |
| no_prompt | 31.39 | 26.93 | 17.55 | 22.71 | 7.45 | 21.21 |

**IoU（%）**

| 方案 | Kvasir | CVC-ClinicDB | CVC-ColonDB | CVC-300 | ETIS-LaribPolypDB | 均值 |
|---|---|---|---|---|---|---|
| ifp_top1 | 80.98 | 72.03 | 69.22 | 84.08 | 68.63 | 74.99 |
| ifp_top3 | 81.16 | 72.70 | 69.84 | 83.81 | 68.29 | 75.16 |
| ifp_top1_mm_iou | 81.33 | 71.14 | 69.28 | 83.95 | 68.65 | 74.87 |
| ifp_top1_mm_oracle | 86.10 | 78.85 | 74.82 | 86.85 | 71.82 | 79.69 |
| gt_point | 81.61 | 77.46 | 76.37 | 83.86 | 79.63 | 79.79 |
| gt_bbox | 79.90 | 85.83 | 85.32 | 88.22 | 87.72 | 85.40 |
| no_prompt | 24.71 | 19.89 | 13.04 | 15.48 | 5.17 | 15.66 |

**HD95-224（越小越好）**

| 方案 | Kvasir | CVC-ClinicDB | CVC-ColonDB | CVC-300 | ETIS-LaribPolypDB | 均值 |
|---|---|---|---|---|---|---|
| ifp_top1 | 24.13 | 25.15 | 26.59 | 6.68 | 31.19 | 22.75 |
| ifp_top3 | 24.03 | 25.59 | 26.34 | 6.67 | 33.12 | 23.15 |
| ifp_top1_mm_iou | 24.11 | 26.43 | 26.69 | 6.40 | 31.03 | 22.93 |
| ifp_top1_mm_oracle | 19.22 | 19.57 | 21.61 | 4.27 | 29.68 | 18.87 |
| gt_point | 21.03 | 18.12 | 15.35 | 7.00 | 14.20 | 15.14 |
| gt_bbox | 17.38 | 7.71 | 6.12 | 3.18 | 4.65 | 7.81 |
| no_prompt | 82.14 | 91.45 | 117.51 | 121.28 | 142.06 | 110.89 |

**ASD-224（越小越好）**

| 方案 | Kvasir | CVC-ClinicDB | CVC-ColonDB | CVC-300 | ETIS-LaribPolypDB | 均值 |
|---|---|---|---|---|---|---|
| ifp_top1 | 4.25 | 7.78 | 12.74 | 2.93 | 15.33 | 8.61 |
| ifp_top3 | 4.37 | 7.87 | 12.42 | 3.01 | 16.14 | 8.76 |
| ifp_top1_mm_iou | 4.02 | 7.68 | 12.52 | 2.84 | 15.44 | 8.50 |
| ifp_top1_mm_oracle | 3.94 | 7.46 | 11.03 | 1.82 | 15.02 | 7.85 |
| gt_point | 4.28 | 5.59 | 6.27 | 3.00 | 4.53 | 4.74 |
| gt_bbox | 6.65 | 2.47 | 2.34 | 1.32 | 1.34 | 2.83 |
| no_prompt | 38.50 | 45.78 | 65.07 | 71.31 | 76.47 | 59.43 |

空预测：所有变体、所有测试集均为 **0**。

### 3.4 派生量（逐图统计）

| 指标 | 数值 |
|---|---|
| multimask oracle 相对 IoU 头选择的逐图平均增益 | **+4.13pp** Dice |
| oracle 增益 >5pp 的图片占比 | **15.4%** |
| 按 IoU 头选择劣于单 mask 解码（全体均值） | −0.13pp Dice |
| gt_bbox 劣于 ifp_top1 的图片数 | 224 / 798（28.1%） |
| gt_point 劣于 ifp_top1 的图片数 | 323 / 798（40.5%） |
| 点命中 vs 未命中 Dice | 86.55 vs 4.41 |
| 多连通域 vs 单连通域 Dice | 66.32 vs 79.20 |

### 3.5 附加：训练/评测预处理一致性（抽样，n=20/集）

| 测试集 | 评测式方形缩放 Dice | 训练式缩放+补边 Dice | Δ |
|---|---|---|---|
| Kvasir | 85.31 | 84.18 | −1.13 |
| CVC-ClinicDB | 72.56 | 79.07 | +6.51 |
| CVC-ColonDB | 84.85 | 80.70 | −4.15 |
| CVC-300 | 85.97 | 86.07 | +0.10 |
| ETIS-LaribPolypDB | 84.69 | 83.76 | −0.93 |
| **合计** | **82.68** | **82.75** | **+0.07** |

> 仅取每个测试集的前 20 张（固定、非随机），样本偏差大（如 CVC-300 抽样均值 85.97 明显低于全集 90.53），只能作定性判断：**预处理不一致没有系统性方向**，不是主要误差源。

---

## 4. 任务 3：目录与记录盘点

### 4.1 `data_v3/lists/Polyp/`

| 文件 | 行数 |
|---|---|
| `Polyp_split.json` | 44 |
| `test.txt` | 100 |
| `train_1pct.txt` | 13 |
| `train_all.txt` | 1305 |
| `val.txt` | 145 |

- **没有** `train_10pct.txt`；`train_all.txt` 即 100% 训练清单。
- `test.txt` 只有 100 行（Kvasir 测试集），其余 4 个测试集通过 `manifests/Polyp_test_sets.json` 指定。

### 4.2 是否已有 Polyp Full（100%）或 nnUNet / PraNet / Polyp-PVT 记录

- 在 `benchmark/` 全目录检索 `nnunet | pranet | pra_net | polyp-pvt | polyp_pvt`：**无任何命中**。
- `results_v2_20261105/runs` 与 `results_v3_1pct_20261109/runs` 下只有 1% 的任务目录（v3 的 660 个作业全部为 `*_1pct_*`，队列状态文件可证），**没有 data_v3 上的 100% 标注评测**。
- 历史遗留（**非 data_v3 布局，仅作参考**）：
  `DuetSAM/output_current/point_pvt(ifp)/Polyp/full_gt/`，`labeled_count=1305`、`labeled_ratio=1.0`、seed 1337，测试集计数与 data_v3 相同（100/62/380/60/196），但其划分来自旧目录 `lists/test_*.csv`。
  其逐图 `prediction_metrics.csv` 汇总（Dice = F1）：

| 测试集 | n | IoU | Dice |
|---|---|---|---|
| Kvasir | 100 | 82.97 | 88.99 |
| CVC-ClinicDB | 62 | 73.21 | 79.84 |
| CVC-ColonDB | 380 | 71.72 | 79.41 |
| CVC-300 | 60 | 81.44 | 88.63 |
| ETIS-LaribPolypDB | 196 | 66.71 | 73.67 |
| **均值** | — | — | **82.10** |

> 该结果 **不能** 与 data_v3 的 81.49 直接比较（旧管线、旧划分、无相同对齐头/训练配置），仅说明"历史上 100% 标注大约在同一水位"。

---

## 5. 关键发现与建议（供下一步决策）

1. **瓶颈排序**：提示定位 ≫ 多病灶覆盖 > 候选 mask 选择 ≫ 预处理 > GT 灰度（已排除）。
   - GT 单点相对 IFP 点 +5.27pp；GT 框 +9.43pp；说明 **IFP 的点选得不够准**，而不是 SAM 分不动。
2. **命中即高分、未命中即归零**：78 张未命中图（9.8%）贡献了绝大部分损失。任何提升命中率的改动（多点、区域提示、box 回退）都可能带来数 pp 收益。
3. **单点无法覆盖多连通域**：多连通域样本 Kvasir 23%、ClinicDB 16%，其 Dice 比单连通域低 20–28pp。top-3 点整体只 +0.26pp，说明 3 个点仍主要落在同一病灶上（相似度峰值集中），需要空间分散约束（NMS/最小距离）。
4. **SAM IoU 头不可用作候选选择器**：oracle 可选到 85.39，但 IoU 头只选到 81.36。若要利用候选，需要一个在训练折上学习的轻量重排器，而不是直接 argmax IoU。
5. **bbox 在 Kvasir 上反而更差**（84.05 vs 87.46），说明"框大、目标小"时框提示会引入背景；框/点混合策略需按目标尺度决定。
6. **不建议再在 mask 灰度、实例截断上投入时间**：两项均已排除。

**限制**：单权重、单 seed、测试集仅用于探索性诊断（ISIC/息肉测试集在项目内已标记为 exploratory），不得据此做确认性结论；ACDC 冻结测试集未被访问。

---

## 6. 复现与产物

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
OUT=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave1_20261211

# 任务1.2 GT 灰度
python3 $OUT/task1_gt_grayscale.py

# 任务2 全量推理诊断（798 张 × 7 变体，约 8 分钟）
CUDA_VISIBLE_DEVICES=0 $PY -u $OUT/infer_diag.py

# 附加：预处理一致性抽样
CUDA_VISIBLE_DEVICES=0 $PY -u $OUT/preproc_check.py
```

| 产物 | 路径 |
|---|---|
| 逐图原始数据（7 变体 × 5 指标 + 命中/连通域） | `diag_wave1_20261211/infer/per_image.csv` |
| 变体汇总 + 逐图诊断 | `diag_wave1_20261211/infer/summary.json` |
| 推理日志（含逐集进度） | `diag_wave1_20261211/infer/run.log` |
| GT 灰度统计 | `diag_wave1_20261211/task1_gt_grayscale.json` |
| 预处理对比逐图 | `diag_wave1_20261211/preproc/per_image.csv` |
| 诊断脚本 | `infer_diag.py` / `task1_gt_grayscale.py` / `preproc_check.py` |

> 说明：`infer/summary.json` 中的 `elapsed_seconds=472.9`；首次冒烟（`DIAG_LIMIT=2`，10 张）写在 `smoke/`。
