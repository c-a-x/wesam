# Wave 2 机制验证报告（2026-12-11）

- **对象**：Polyp 1% 半监督对照组权重 `anchor_pilot_20261210/control/Polyp_1pct/seed42/best_model.pth`（未重训 SAM2 的 Part A），以及两组新训练的受控对照（Part B）
- **协议**：
  - **5 域宏平均（Macro Mean）= 每个数据集内部先算均值，再对 5 个数据集取平均**，本报告所有"宏平均"列均为此口径；凡出现 798 图逐图合并（pooled / micro）的地方都单独标注"合并"，不与宏平均混比。
  - **严禁测试集参与选参**：Part A 的所有自由选择（去噪方式、特征归一化、原型打分形式、重排公式、dense prompt 的 scale 与点模式）全部在**训练集内部的跨源留一验证（LOO）**上完成，5 个测试集各只跑 **1 次**。
  - LOO 构造：13 张支持图中 8 张来自 Kvasir、5 张来自 CVC-ClinicDB；从 `Polyp_train.json` 中剔除这 13 张后，各取 120 张作为留出集（**均为训练划分，非测试集**）。Fold-K：用 Kvasir 支持图建原型 → 在 ClinicDB 留出集上评；Fold-C：用 ClinicDB 支持图建原型 → 在 Kvasir 留出集上评；报告值为两折宏平均。
- **产物目录**：`experiments/semi_supervised/benchmark/diag_wave2_20261211/`
- **结论摘要**：
  1. **Wave 1.5 存在口径混用**：报告里的 "B2 oracle 80.33" 是 **798 图微平均**，同一份数据的宏平均是 **84.14**；被对比的 "C 80.41" 是宏平均。因此"B2 点把 oracle 从 85.39 打到 80.33、损失 5pp"是错的，真实差距只有 **1.25pp**。
  2. **A1 去噪假设被否定**：78 张未命中样本**没有一张**落在 32×32 最外圈（平均距边界 7.59 个 patch），屏蔽边缘 1~2 圈后指标**逐位不变**；平滑反而掉分（81.49 → 80.90 / 80.37）。未命中不是反光/黑边噪点。
  3. **A2 免训练原型匹配打不过 AlignCue**：最好的 `imagenet + 融合` 宏平均 **81.08**（−0.41），LOO 上也只有 83.80（基线 84.71）。ImageNet 归一化在 LOO 上一致更好（同形式 +0.26~+0.80），但改变不了结论。
  4. **A3 重排无净收益且选择不可迁移**：LOO 选出的 `contrast` 在测试集只有 **80.62**；测试集上最好的是 `blend`（81.55，+0.06）。`mm_oracle` 宏平均 **85.39**（与 Wave 1 完全一致），说明**候选上限仍是 85.39，任何重排都捞不到**。
  5. **A4 是唯一有正向信号的零训练改动**：`masks=S_256 + 单点` 使宏平均 **81.93（+0.44）**、HD95 **22.38（s=5.0，−0.37）/ 22.15（s=2.0，−0.60）**，LOO 同向（85.30 vs 84.71）。但这是**长尾救援**：14 张图 +20pp 以上、3 张 −20pp 以上，中位数 −0.05pp；纯 dense 不给点会崩到 75.24/66.88。
  6. **Part B 两组都小幅超过基线**：Exp2B（非对称提示去噪）**81.81（+0.32）**、Exp2A（解冻 decoder）**81.72（+0.23）**。Exp2B 最突出的不是 Dice 而是 **`no_prompt` 从 21.21 涨到 77.57（+56.36pp）**，证明提示 dropout 真正教会了模型"没有提示也能分割"。

---

## 1. Wave 1.5 口径核实

用 Wave 1.5 自己的逐图文件 `eval_test_per_image.csv`（798 行）重算两种平均：

| 指标 | 宏平均（5 域先均再均） | 微平均（798 图合并） |
|---|---|---|
| mm_oracle Dice（B2 点，Wave 1.5） | **84.14** | **80.33** |
| mm_iou Dice（B2 点，Wave 1.5） | 80.28 | 76.87 |
| C（重排）Dice | 80.41 | 76.95 |
| B2 单 mask Dice | 80.47 | 77.00 |

同一套脚本在 Wave 1 的逐图文件上重算：

| 指标 | 宏平均 | 微平均 |
|---|---|---|
| mm_oracle Dice（**原 AlignCue 点**） | **85.39** | 82.63 |
| mm_iou Dice（原 AlignCue 点） | 81.36 | 78.50 |

**结论**：Wave 1.5 原文把 `f.MM_oracle_dice.mean()`（798 图逐图均值 = 80.33）与 C 的**域均值再平均**（80.41）并列比较，属于微/宏混用。统一到宏平均后：

- B2 点 oracle = **84.14**，原 AlignCue 点 oracle = **85.39** → 差距 **1.25pp**（而非 5.06pp）；
- 这也解释了为什么 Wave 1.5 的"候选上限被提示点锁死"结论被高估：B2 点的候选上限仍有 84.14，只是略低于 85.39。

本报告后续所有 Part A/B 表格的主指标一律为宏平均。

---

## 2. Part A 协议与环境

| 项 | 值 |
|---|---|
| 解释器 | `CPAC-SAM/venv/bin/py3v`（未使用 `python`，argv 中无 `cuda` 字样） |
| 权重 | `$CTRL/best_model.pth` + `$CTRL/ifp_alignment/ifp_medical_foreground_best.pt` |
| 图像预处理 | 与原评测完全一致：RGB → bicubic resize 1024 → `[0,1]` |
| GT | `>127`；Dice/IoU 在原图分辨率，HD95/ASD 在 224×224（复用 `eval_baselines.metrics`） |
| 主源码 | **未修改**（Part A 只新建脚本，全部 import 现有 `Model` / `IFPPointPromptGenerator` / `eval_baselines`） |
| 基线自检 | `a1_raw` 复现 CVC-300 90.53 / ClinicDB 78.52 / ColonDB 76.27 / ETIS 74.66 / Kvasir 87.46，宏平均 **81.49**；命中率 99.00/93.55/89.21/100/83.67（合并 90.23）——与 `$CTRL/eval_attempt_1/summary.json` 及 Wave 1 逐位一致 |
| 耗时 | 测试集全量 798 图 412 s；LOO 240 图 496 s |
| 脚本 | `wave2_probe.py`（探测）、`wave2_aggregate.py`（汇总）、`wave2_tables.py`（出表） |

> 说明：A3/A4 的 "命中率" 列显示 "—"，因为这些变体沿用 A1 的点，命中率与 `a1_raw` 完全相同（99.00/93.55/89.21/100/83.67）。

### 2.0 LOO 跨源选型记录（选参只用训练划分）

| 组 | 候选 | LOO 宏平均 Dice | 是否选中 |
|---|---|---|---|
| A1 | `a1_raw` | **84.71** | ✅ |
| A1 | `a1_edge1` / `a1_edge2` | 84.71 / 84.71 | 与 raw 逐位相同，取最简单的 raw |
| A1 | `a1_gauss1` | 84.41 | ❌ |
| A1 | `a1_smooth3` / `a1_edge1_smooth3` | 84.20 / 84.20 | ❌ |
| A2 | `imagenet + fuse` | **83.80** | ✅（归一化：imagenet；形式：fuse） |
| A2 | `raw + fuse` | 83.54 | ❌ |
| A2 | `imagenet + global` / `raw + global` | 83.00 / 82.20 | ❌ |
| A2 | `imagenet + knn` / `raw + knn` | 81.02 / 80.60 | ❌ |
| A3 | `contrast` | **85.32** | ✅（但测试集反转为 80.62，见 2.3） |
| A3 | `iou` / `blend` / `proto` | 84.69 / 84.56 / 82.06 | ❌ |
| A4 | `AlignCue raw + s5.0 + top1` | **85.30** | ✅ |
| A4 | `AlignCue raw + s2.0 + top1` | 85.18 | 与 s5.0 在测试集上完全同分 |
| A4 | `edge1_smooth3 + s5.0/s2.0 + top1` | 84.47 / 84.38 | ❌ |
| A4 | `raw + s2.0 + none` | 81.89 | ❌ |
| A4 | `raw + s5.0 + none` | 77.12 | ❌ |
| A4 | `edge1_smooth3 + s* + none` | 53.10 / 48.86 | ❌ |
| 参照 | `a1_raw` 单 mask（基线） | 84.71 | — |
| 参照 | `mm_oracle` | 90.39 | — |

完整记录见 `selection.json` / `loo_summary.json` / `per_image_loo.csv`。

### 2.1 A1 — 原 AlignCue 32×32 相似度图的空间去噪

| 方案 | 命中率(域均值) | 命中率(合并) | Dice 宏平均 | IoU 宏平均 | HD95-224 | 多连通域 Dice | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `a1_raw`（原始 argmax） | 93.09 | 90.23 | **81.49** | 74.99 | 22.75 | 64.87 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 |
| `a1_smooth3`（3×3 均值） | 92.31 | 88.97 | 80.90 | 74.43 | 23.94 | 67.82 | 87.38 | 79.36 | 74.88 | 90.15 | 72.72 |
| `a1_gauss1`（σ=1 高斯） | 91.39 | 88.22 | 80.37 | 73.91 | 24.96 | 67.99 | 87.48 | 79.32 | 75.02 | 88.06 | 71.97 |
| `a1_edge1`（屏蔽最外 1 圈） | 93.09 | 90.23 | 81.49 | 74.99 | 22.75 | 64.87 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 |
| `a1_edge2`（屏蔽最外 2 圈） | 93.09 | 90.23 | 81.49 | 74.99 | 22.75 | 64.87 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 |
| `a1_edge1_smooth3` | 92.31 | 88.97 | 80.90 | 74.43 | 23.94 | 67.82 | 87.38 | 79.36 | 74.88 | 90.15 | 72.72 |

**78 张未命中的空间归因**（逐图 `a1_raw_idx`）：

| 组 | n | 落在最外 1 圈 | 距边界 ≤1 patch | 距边界 ≤2 patch | 平均距边界(patch) | 分布 |
|---|---|---|---|---|---|---|
| 命中 | 720 | 0 | 0 | 0 | 9.94 | Kvasir 99 / ClinicDB 58 / ColonDB 339 / CVC-300 60 / ETIS 164 |
| 未命中 | 78 | **0** | **0** | 2 | **7.59** | Kvasir 1 / ClinicDB 4 / **ColonDB 41** / **ETIS 32** |

- 平滑只能救回 **3/78** 个未命中（且同时破坏其他命中，净 −0.59pp）。
- 屏蔽边缘 1~2 圈后结果**逐位不变**，说明 argmax 从来没有落在最外圈。
- **结论**：78 张未命中不是孤立反光/黑边噪点，而是**语义层面的定位失败**（集中在 ColonDB/ETIS 两个跨中心域）。ETIS 83.67%、ColonDB 89.21% 无法通过空间后处理提升。

### 2.2 A2 — 免训练 DINOv3 patch 原型匹配

原型库：13 张支持图，前景 patch **1543** 个，背景 patch 随机取 **2000** 个；patch 标签 = GT 面积下采样到 32×32 后 ≥0.5（无前景时退回覆盖率最高 patch）。

| 方案 | 命中率(域均值) | 命中率(合并) | Dice 宏平均 | IoU 宏平均 | HD95-224 | 多连通域 Dice | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `a2_raw_global` | 91.84 | 87.97 | 80.40 | 74.06 | 24.21 | 61.37 | 86.90 | 76.94 | 73.96 | 90.49 | 73.71 |
| `a2_raw_knn` | 88.70 | 84.71 | 78.63 | 72.42 | 27.71 | 67.54 | 86.22 | 76.94 | 73.82 | 91.50 | 64.69 |
| `a2_raw_fuse` | 92.43 | 88.72 | 80.97 | 74.42 | 24.61 | 68.43 | 87.33 | 79.87 | 74.93 | 90.73 | 72.00 |
| `a2_imagenet_global` | 90.28 | 86.97 | 79.71 | 73.49 | 25.35 | 64.41 | 86.89 | 76.67 | 73.10 | 88.82 | 73.07 |
| `a2_imagenet_knn` | 88.81 | 84.09 | 78.88 | 72.60 | 28.16 | 67.43 | 87.12 | 77.34 | 73.63 | 91.41 | 64.92 |
| `a2_imagenet_fuse` | 92.36 | 88.97 | **81.08** | 74.56 | 24.01 | 68.49 | 87.35 | 79.09 | 75.25 | 90.74 | 72.97 |
| 基线 `a1_raw` | 93.09 | 90.23 | 81.49 | 74.99 | 22.75 | 64.87 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 |

- **ImageNet 归一化在跨源 LOO 上确实更好**（fuse 83.80 vs 83.54、global 83.00 vs 82.20、knn 81.02 vs 80.60，同形式 +0.26~+0.80），但到测试集上方向不一致（fuse +0.11、knn +0.25、global −0.69，|Δ|≤0.69pp）。
- 原型匹配单独使用（global/knn）明显弱于 AlignCue；**融合**（z-score 后等权相加 + 3×3 平滑）能追到 81.08，但仍 **−0.41pp**，且只能救回 7/78 个未命中。
- **结论**：用 13 张图做"免训练原型"仍不足以跨中心泛化；它最大的价值是**把多连通域 Dice 从 64.87 拉到 68.49**（+3.62），但主指标下降。

### 2.3 A3 — 原 AlignCue 点上的三候选语义重排

固定原 AlignCue top-1 点，`multimask_output=True` 得 3 个候选。

| 方案 | Dice 宏平均 | IoU 宏平均 | HD95-224 | 多连通域 Dice | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS |
|---|---|---|---|---|---|---|---|---|---|
| `a3_iou`（SAM2 IoU 头 argmax，基线） | 81.36 | 74.87 | 22.93 | 64.39 | 87.58 | 77.74 | 76.34 | 90.52 | 74.61 |
| `a3_proto`（区域原型相似度） | 79.41 | 72.45 | 23.89 | 57.56 | 83.08 | 77.20 | 73.47 | 90.48 | 72.80 |
| `a3_contrast`（z-score 图内外对比度） | 80.62 | 74.02 | 22.46 | 60.74 | 86.17 | 77.47 | 75.38 | 90.48 | 73.62 |
| `a3_blend`（0.5·z(iou)+0.5·z(语义)） | **81.55** | 75.07 | 22.56 | 64.43 | 87.19 | 77.66 | 76.69 | 91.51 | 74.72 |
| `mm_oracle`（同口径上界） | **85.39** | 79.69 | 16.22 | — | 91.17 | 84.76 | 81.29 | 92.57 | 77.16 |

| mm_oracle 明细 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 宏平均 |
|---|---|---|---|---|---|---|
| Dice | 91.17 | 84.76 | 81.29 | 92.57 | 77.16 | **85.39** |
| IoU | 86.10 | 78.85 | 74.82 | 86.85 | 71.82 | 79.69 |
| HD95-224 | 16.67 | 17.27 | 19.50 | 4.25 | 23.40 | 16.22 |

- `a3_iou` 精确复现 Wave 1 的 **81.36**，`mm_oracle` 精确复现 **85.39** → 评测链路一致。
- **LOO 选择的 `contrast` 在测试集上失效**（LOO +0.63 → 测试 −0.74）：同域源验证给出的排序不能迁移到 ColonDB/ETIS。这正是 Wave 1.5 已经暴露过的"选型失效"问题，本轮在**跨源**协议下依然存在。
- 测试集上唯一为正的是 `blend`（+0.06pp，噪声级），**远低于 3.90pp 的理论空间**。原因不是选择器不够好，而是**候选本身的上限锁死在 85.39，而基线单 mask 已 81.49**，可捞空间只有 3.90pp，且 `blend` 只捞到 0.06。

### 2.4 A4 — SAM2 原生 dense mask prompt 通道

把 `min-max 归一化` 的 32×32 定位图双线性插值到 **256×256**（`sam_prompt_encoder.mask_input_size`），乘 `scale` 后作为 `masks=` 传入 `sam_prompt_encoder`；分别测 `points=None` 与 `points=top1`。

| 方案 | Dice 宏平均 | IoU 宏平均 | HD95-224 | 多连通域 Dice | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS |
|---|---|---|---|---|---|---|---|---|---|
| `a4_raw_s2.0_none`（纯密集） | 75.24 | 66.12 | 54.27 | 81.55 | 86.19 | 74.99 | 71.00 | 82.48 | 61.53 |
| `a4_raw_s2.0_top1` | 81.93 | 75.47 | **22.15** | 66.27 | 88.85 | 78.50 | 77.65 | 90.05 | 74.58 |
| `a4_raw_s5.0_none` | 66.88 | 56.99 | 68.73 | 78.53 | 81.82 | 64.64 | 64.25 | 69.28 | 54.41 |
| **`a4_raw_s5.0_top1`（LOO 选中）** | **81.93** | 75.44 | 22.38 | 67.09 | 88.93 | 78.51 | 77.75 | 90.19 | 74.25 |
| `a4_edge1_smooth3_s2.0_none` | 35.18 | 25.17 | 102.35 | 60.13 | 50.64 | 35.19 | 29.17 | 34.17 | 26.70 |
| `a4_edge1_smooth3_s2.0_top1` | 80.83 | 74.28 | 24.54 | 67.58 | 88.12 | 78.59 | 75.08 | 89.87 | 72.50 |
| `a4_edge1_smooth3_s5.0_none` | 37.62 | 27.63 | 104.43 | 61.99 | 56.41 | 42.18 | 31.37 | 33.24 | 24.90 |
| `a4_edge1_smooth3_s5.0_top1` | 80.76 | 74.19 | 24.46 | 68.61 | 87.80 | 78.60 | 75.34 | 89.96 | 72.11 |
| 基线 `a1_raw` | 81.49 | 74.99 | 22.75 | 64.87 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 |

**增益来源拆解（`a4_raw_s5.0_top1` vs 基线，798 图）**：

| 分组 | n | 基线 Dice | dense+top1 Dice | Δ |
|---|---|---|---|---|
| 原命中 | 720 | 86.55 | 87.32 | **+0.77** |
| 原未命中 | 78 | 4.41 | 5.08 | +0.66 |

| 尾部 | 数量 |
|---|---|
| 单图 +20pp 以上 | 14 |
| 单图 +10pp 以上 | 27 |
| 单图 −20pp 以上 | 3 |
| 单图 −10pp 以上 | 4 |
| 正向增益总和 / 负向损失总和 | +1179.2pp / −572.1pp |
| 中位数 Δ | −0.05pp |

- 分域 HD95 变化：Kvasir −1.06、ColonDB −2.10、ClinicDB +0.02、ETIS +0.85、CVC-300 +0.43。
- **纯密集提示（无点）完全不可用**：s=2.0 只有 75.24（HD95 54.27），s=5.0 崩到 66.88。SAM2 的 `mask_downscaling` 通道单独无法定位，**必须保留点**。
- **scale 方向反直觉**：纯密集时 scale 越大越差（75.24 → 66.88），带点时 s=2.0 与 s=5.0 在测试集上完全同分（81.93），LOO 仅差 0.12。说明 s=5.0 的"选中"没有实际信息量。
- **结论**：dense prompt 可以作为**长尾救援**（+0.44pp 宏平均、HD95 −0.37（s=5.0）/ −0.60（s=2.0）），但不是稳定提升（191 张改善 >0.5pp，228 张变差 >0.5pp）。它把 Kvasir/ColonDB 的多连通域样本拉到 75.93/71.57（基线 71.65/69.55），代价是 CVC-300/ETIS 轻微回退。

---

## 3. Part B — 双卡受控训练

### 3.1 源码改动（完整 git diff）

`YBC/` 根目录不是 git 仓库（`DuetSAM/` 才是），`experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py` 未被 git 跟踪。为保证 diff 可核验，改动前先把该文件原样备份到 `/tmp/w2diff/a/...`，再用 `git diff --no-index` 生成（补充说明：`git diff --no-index` 的 index 行哈希是按内容计算的，与提交无关）。

```diff
diff --git a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
index 496add2..b0c4d29 100644
--- a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
+++ b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
@@ -94,6 +94,13 @@ def parse_args() -> argparse.Namespace:
     # Optional decoder ablation: keep SAM2's mask decoder trainable.
     parser.add_argument("--train_mask_decoder", action="store_true")
     parser.add_argument("--decoder_lr", type=float, default=None)
+    # Optional train-time prompt corruption (student branch only; the EMA
+    # teacher regenerates its own clean top-1 point when iterative pseudo
+    # labels are enabled). Defaults keep the original behaviour.
+    parser.add_argument("--train_prompt_dropout", type=float, default=0.0,
+                        help="Probability of dropping the student point prompt during training.")
+    parser.add_argument("--train_point_jitter_pixels", type=float, default=0.0,
+                        help="Uniform jitter (pixels) applied to student point prompts during training.")
     # Internal worker flags used for the OOM fallback retry.
     parser.add_argument("--_worker_batch", type=int, default=None, help=argparse.SUPPRESS)
     parser.add_argument("--_worker_alignment", type=Path, default=None, help=argparse.SUPPRESS)
@@ -272,8 +279,8 @@ def configure(group: str, args: argparse.Namespace, train_csv: Path, val_csv: Pa
     prompt.labeled_prompt_mode = "ifp"
     prompt.labeled_gt_prompt_probability = 0.0
     prompt.fallback_confidence_threshold = None
-    prompt.train_point_jitter_pixels = 0.0
-    prompt.train_prompt_dropout = 0.0
+    prompt.train_point_jitter_pixels = args.train_point_jitter_pixels
+    prompt.train_prompt_dropout = args.train_prompt_dropout
 
     iterative = prompt.iterative_pseudo
     iterative.enabled = True
@@ -443,6 +450,10 @@ def main() -> None:
         "teacher_weight": args.teacher_weight,
         "anchor_soft_weight": args.anchor_soft_weight,
         "anchor_snapshot_epoch": args.anchor_snapshot_epoch,
+        "train_mask_decoder": bool(args.train_mask_decoder),
+        "decoder_lr": args.decoder_lr,
+        "train_prompt_dropout": args.train_prompt_dropout,
+        "train_point_jitter_pixels": args.train_point_jitter_pixels,
         "alignment_seconds": round(alignment_seconds, 2),
         "train_seconds": round(train_seconds, 2),
         "checkpoint": str(checkpoint),
```

**向后兼容性**：两个参数默认值均为 `0.0`，即 `prompt.train_point_jitter_pixels = 0.0`、`prompt.train_prompt_dropout = 0.0`，与改动前硬编码的值完全相同；`apply_prompt_policy` 在 `jitter=0 and dropout=0` 时只做 `dict(prompt)` 浅拷贝，提示坐标与标签不变。因此**默认行为 100% 不变**（对照组用的就是这条路径）。第三块 `effective_config.json` 新增的 4 个字段只是记录，不参与训练。

### 3.2 非对称提示扰动核实（源码依据）

**结论：成立。** 当 `iterative_pseudo.enabled=True`（`configure()` 里固定开启）时，Teacher 与 Student 走两条不同的提示路径：

| 步骤 | 位置 | 说明 |
|---|---|---|
| 1. Student 提示生成 | `adaptation.py:184-186` | `prompts = prompt_generator(images_weak)` → AlignCue top-1 点 |
| 2. Student 提示加扰动 | `adaptation.py:195-197` | `apply_prompt_policy(prompts, cfg.prompt_generator, img.shape[-2:], training=True)` |
| 3. 扰动实现 | `utils/prompt_policy.py:18-19, 33-45` | dropout 概率触发时把整条 prompt 置 `None`；jitter 对坐标加 `U(-j, j)` 并 clamp |
| 4. Student 前向 | `adaptation.py:269` | `model(images_strong, prompts)` ← **收到的是扰动后的提示** |
| 5. Teacher 伪标签 | `adaptation.py:227-237` | `prompt_generator.iterative_teacher_pseudo_labels(teacher_model, images_weak, ...)` |
| 6. Teacher 内部重新选点 | `prompt_generator.py:167` + `186` | 在 `iterative_teacher_pseudo_labels` 里**独立**调用 `self.score_maps(images)`，再 `torch.argmax(working_scores, dim=1)`，**完全不经过 `apply_prompt_policy`** |

即：**Teacher 永远使用干净的 AlignCue top-1 点，只有 Student 接收 dropout/48px jitter 后的提示**；Teacher 输出的伪 mask 作为 Student 的软目标，从而迫使 Student 在"提示缺失/偏移"时仍能复现干净 Teacher 的分割。这也解释了 Exp2B 的 `no_prompt` 从 21.21 涨到 77.57。

> 边界情形（不属于本次配置）：若关闭 `iterative_pseudo`，Teacher 会退化到 `adaptation.py:239` 的 `teacher_model(images_weak, prompts)`，此时 Student 与 Teacher **共用**同一份扰动提示，非对称性消失。Exp2A/Exp2B 均为 `iterative.enabled=True`，不属于该情形。

### 3.3 逐轮验证 IoU（Polyp_val，145 张，同域）

| epoch | 对照 EchoTrain | Exp2A 解冻 decoder | Exp2B 提示去噪 |
|---|---|---|---|
| 0（训练前） | 0.7198 | 0.7198 | 0.7198 |
| 1 | 0.7862 | **0.7867** | 0.7567 |
| 2 | 0.7924 | 0.7849 | 0.7627 |
| 3 | **0.8150** | 0.7961 | 0.7766 |
| 4 | 0.8099 | 0.7915 | 0.7836 |
| 5 | 0.8218 | 0.8033 | 0.7866 |
| 6 | **0.8240**（最佳） | 0.7983 | 0.7917 |
| 7 | 0.8196 | 0.7515 | 0.8120 |
| 8 | 0.8117 | 0.7989 | 0.8121 |
| 9 | 0.8187 | 0.8091 | 0.7931 |
| 10 | 0.8115 | **0.8137**（最佳） | **0.8200**（最佳） |
| **最佳** | **0.8240 @6** | 0.8137 @10 | 0.8200 @10 |

- 两组新实验在**同域 val 上都没有超过对照**（−0.40 / −1.03pp），但见 3.4，**测试集上两组都为正**。这再次印证 Wave 1.5 的判断：Polyp_val 与训练同域、已饱和，不能作为选型依据。
- Exp2B 的 val 曲线**起步慢、后段强**（epoch 1-6 一直被对照压制，epoch 8 首次反超 0.8121 vs 0.8117，最佳出现在最后一轮），符合"提示被破坏后需要更多轮次才能收敛"的预期。
- Exp2A 在 epoch 7 出现一次 0.7515 的塌陷后恢复，最终在第 10 轮取到最佳，说明解冻 decoder 后优化更不稳定。
- 运行耗时（实测）：Exp2A `train_seconds=6548.39`（GPU0，与另一用户 94% 占用任务共存，~1.0 s/it）；Exp2B `train_seconds=2855.89`（GPU1，独占，~0.24 s/it）。
- 超参核对（`effective_config.json`）：Exp2A `train_mask_decoder=True, decoder_lr=2e-05`；Exp2B `train_prompt_dropout=0.25, train_point_jitter_pixels=48.0`；两者 `epochs=10, labeled_num=13, seed=42, teacher_weight=0.1` 与对照组一致。
- 并行情况：Exp2A（GPU0）于 15:41 启动；Exp2B（GPU1）等 Part A 的推理跑完释放显存后于 15:49 启动，两者从 15:49 起并行约 100 分钟直到 Exp2A 结束（17:30）。GPU0 全程与另一用户的 94% 占用任务共享，因此 Exp2A 的单步耗时约为 Exp2B 的 4 倍。

### 3.4 5 域对比（`eval_baselines.py`，宏平均口径）

| 方案 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | **宏平均 Dice** | 宏平均 IoU | 宏平均 HD95 |
|---|---|---|---|---|---|---|---|---|
| 对照（EchoTrain 基线） | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | **81.49** | 74.99 | 22.75 |
| Exp2A 解冻 decoder | 85.61 | 79.30 | 78.50 | 91.79 | 73.38 | **81.72**（+0.23） | 75.26 | 22.64 |
| Exp2B 提示去噪 | 87.54 | 78.54 | 76.09 | 91.82 | 75.07 | **81.81**（+0.32） | 75.43 | 21.66 |

- **Exp2A**：唯一大幅提升的是 **ColonDB +2.23**，同时 **Kvasir −1.85、ETIS −1.28**。方向是"把简单域拉平、换难域小幅提升"，净 +0.23。
- **Exp2B**：几乎不掉分（最差 ColonDB −0.18），CVC-300 +1.29、ETIS +0.41，HD95 最好（21.66，−1.09）。是两组中更稳的一组。

### 3.5 扩展提示对比（`ifp_top1` / `mm_iou` / `mm_oracle` / `gt_point` / `no_prompt`）

| 方案 | ifp_top1 | mm_iou | mm_oracle | gt_point | no_prompt |
|---|---|---|---|---|---|
| 对照 | 81.49 / 22.75 | 81.36 / 22.93 | **85.39** / 18.87 | 86.76 / 15.14 | 21.21 / 110.89 |
| Exp2A | 81.72 / 22.64 | 80.71 / 24.19 | 81.80 / 23.04 | **87.83** / 13.49 | 40.87 / 99.96 |
| Exp2B | **81.81** / 21.66 | **81.76** / 21.64 | 84.65 / 18.63 | 87.30 / 13.97 | **77.57** / 29.32 |

（单元格格式：Dice 宏平均 / HD95-224 宏平均）

| 方案 | 变体 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 宏平均 |
|---|---|---|---|---|---|---|---|
| 对照 | ifp_top1 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | 81.49 |
| 对照 | mm_iou | 87.58 | 77.74 | 76.34 | 90.52 | 74.61 | 81.36 |
| 对照 | mm_oracle | 91.17 | 84.76 | 81.29 | 92.57 | 77.16 | 85.39 |
| 对照 | gt_point | 87.90 | 84.41 | 84.25 | 90.36 | 86.87 | 86.76 |
| 对照 | no_prompt | 31.39 | 26.93 | 17.55 | 22.71 | 7.45 | 21.21 |
| Exp2A | ifp_top1 | 85.61 | 79.30 | 78.50 | 91.79 | 73.38 | 81.72 |
| Exp2A | mm_iou | 85.68 | 78.78 | 77.75 | 90.20 | 71.14 | 80.71 |
| Exp2A | mm_oracle | 86.95 | 79.79 | 78.95 | 90.95 | 72.36 | 81.80 |
| Exp2A | gt_point | 88.75 | 86.96 | 86.90 | 91.48 | 85.08 | 87.83 |
| Exp2A | no_prompt | 64.28 | 45.98 | 37.93 | 30.73 | 25.43 | 40.87 |
| Exp2B | ifp_top1 | 87.54 | 78.54 | 76.09 | 91.82 | 75.07 | 81.81 |
| Exp2B | mm_iou | 87.60 | 78.61 | 75.84 | 91.72 | 75.03 | 81.76 |
| Exp2B | mm_oracle | 90.59 | 82.28 | 78.67 | 93.66 | 78.07 | 84.65 |
| Exp2B | gt_point | 89.44 | 84.13 | 83.40 | 91.76 | 87.75 | 87.30 |
| Exp2B | no_prompt | 87.04 | 77.89 | 72.04 | 85.81 | 65.06 | 77.57 |

关键读法：

1. **`gt_point` 上界**：对照 86.76 → Exp2A **87.83（+1.07）**、Exp2B 87.30（+0.54）。说明两组的**分割头本身变强了**，增益不是靠提示变准。
2. **`no_prompt` 是对照组最大的短板**：对照只有 **21.21**，Exp2A 40.87（+19.66），Exp2B **77.57（+56.36）**。Exp2B 的提升幅度与之设定的机制（25% 概率丢点）完全吻合，是本轮最强的机制证据。
3. **`mm_oracle` 反向**：Exp2A 从 85.39 掉到 81.80（−3.59）。解冻 decoder 后 SAM2 的多候选不再是"同一个好 mask 的粗细变体"，而是分散的候选，**Wave 1 的"A3 重排有 3.9pp 空间"这一前提在 Exp2A 上不再成立**；Exp2B 保留了大部分上限（84.65，−0.74）。
4. **命中率三组完全一致**（99.00 / 93.55 / 89.21 / 100 / 83.67）——每次运行都会用同样 13 张图重训 1 epoch 的对齐头，收敛到基本相同的 score map，因此定位瓶颈对三组是**同一个**。

### 3.6 多连通域子集（GT 连通分量 ≥2，8 连通）

| 方案 | Kvasir (n=23) | ClinicDB (n=10) | ColonDB (n=3) | CVC-300 (n=0) | ETIS (n=6) |
|---|---|---|---|---|---|
| 对照 | 71.65 | 54.75 | 69.55 | — | 63.53 |
| Exp2A | 66.95（−4.70） | 53.00（−1.75） | 69.07（−0.48） | — | 63.17（−0.36） |
| Exp2B | **73.67（+2.02）** | 55.80（+1.05） | 68.32（−1.23） | — | 64.14（+0.61） |

- Exp2B 是唯一在多连通域上整体为正的配置（Kvasir +2.02、ClinicDB +1.05、ETIS +0.61）。
- Exp2A 在多连通域上全面回退，与其 ColonDB 主指标提升形成反差：说明解冻 decoder 的收益来自"边界/整体形状"，而不是"多目标覆盖"。

---

## 4. 与 Wave 1 / 1.5 的结论对齐

| Wave 1 / 1.5 的判断 | 本轮验证结果 |
|---|---|
| "IFP 定位打偏归零，+5.27pp 空间" | **仍然成立**：命中 720 张 Dice 86.55，未命中 78 张 4.41。本轮的 A1/A2 都没能提高命中率（最好 92.43 vs 93.09 域均值） |
| "78 张未命中来自孤立反光/黑边噪点"（Wave 2 假设） | **否定**：0/78 落在最外圈，屏蔽边缘逐位不变，平滑净 −0.59pp |
| "冻结 IoU 头选不出好 mask，+3.90pp 空间" | **空间存在但捞不到**：`mm_oracle` 85.39 复现，最好的零训练选择器 `blend` 只捞到 +0.06 |
| "多连通域单峰覆盖不到（Kvasir 23%、ClinicDB 16%）" | **部分可解**：Exp2B 提示去噪在多连通域 +2.02/+1.05；A4 dense prompt 把 Kvasir 71.65→75.93 |
| "验证集饱和导致选型失效" | **再次确认，且跨源 LOO 也不能完全解决**：A3 的 `contrast` 在 LOO 上最好（85.32），测试集反而最差之一（80.62） |
| "100% 标注上界 82.10，1% 已接近" | 本轮最好 81.81，距 82.10 还有 0.29pp |

---

## 5. 建议（Wave 3 方向）

1. **优先把 A4 的 dense prompt 与 Exp2B 合并**：A4 是纯推理改动（+0.44，长尾救援），Exp2B 是训练改动（+0.32，`no_prompt` +56.36）。二者机制正交，且都不需要改主源码逻辑，值得先做一次 A4×Exp2B 的交叉评测（把 `masks=S_256` 加到 Exp2B 权重上）。
2. **停止在"定位器"上继续投入**：A1（空间去噪）、A2（免训练原型）都失败，A2 最好也只有 81.08；13 张图的监督信号不足以改变跨中心语义定位。若要继续，应改成"在原 AlignCue 头上做轻量校准"，或直接引入跨中心标注。
3. **提示去噪是被低估的方向**：Exp2B 的 `no_prompt` 从 21.21 → 77.57 说明模型原本高度依赖点提示。可继续加大 dropout（0.25 → 0.4/0.5）或加入"点被移到背景"的**难负例扰动**，目标是让 `ifp_top1` 也吃到收益（当前只 +0.32）。
4. **不要把 `mm_oracle` 当稳定上界**：Exp2A 上它掉到 81.80，说明"3 候选里有好 mask"依赖 decoder 的冻结状态。任何基于重排的方案都要先确认该权重下 oracle 仍然高。
5. **解冻 decoder 需要更长训练**：Exp2A 到 epoch 10 仍在上升（0.8091 → 0.8137），且中间塌陷过一次；若继续该方向应延长到 20~30 epoch 并降低 decoder_lr。

---

## 6. 复现命令与产物

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
OUT=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave2_20261211
DATA=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/data_v3
ADAPTER=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py

# Part A（GPU1）
W2_GPU=1 $PY -u $OUT/wave2_probe.py --stage test     # 798 图 412 s
W2_GPU=0 $PY -u $OUT/wave2_probe.py --stage loo      # 240 图 496 s
$PY $OUT/wave2_aggregate.py && $PY $OUT/wave2_tables.py

# Part B 训练（双卡并行）
$PY -u $ADAPTER --group Polyp --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp2a_unfreeze_dec --gpu 0 --labeled_num 13 --epochs 10 \
    --train_mask_decoder --decoder_lr 2e-5
$PY -u $ADAPTER --group Polyp --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp2b_prompt_denoise --gpu 1 --labeled_num 13 --epochs 10 \
    --train_prompt_dropout 0.25 --train_point_jitter_pixels 48

# Part B 评测
bash $OUT/eval_run.sh $OUT/exp2a_unfreeze_dec
bash $OUT/eval_run.sh $OUT/exp2b_prompt_denoise
$PY $OUT/wave2_tables_partb.py
```

| 产物 | 路径 |
|---|---|
| Part A 测试集逐图（798×186 列） | `per_image_test.csv` |
| Part A LOO 逐图（240×186 列） | `per_image_loo.csv` |
| Part A 汇总 / 选型 | `aggregate_partA.json`、`selection.json`、`loo_summary.json` |
| Part A 表格（markdown） | `tables_partA.md` |
| Part A 脚本 | `wave2_probe.py`、`wave2_aggregate.py`、`wave2_tables.py` |
| Part B 完整 diff | `train_duetsam_v3.diff` |
| Exp2A / Exp2B 权重与日志 | `exp2a_unfreeze_dec/`、`exp2b_prompt_denoise/`（含 `run.log` 来源为 systemd journal、`effective_config.json`） |
| Exp2A / Exp2B 5 域评测 | `exp2a_unfreeze_dec/eval_attempt_1/summary.json`、`.../extras/summary_extras.json`（Exp2B 同构） |
| 对照组同口径扩展评测 | `control_extras/summary_extras.json` |
| Part B 表格（markdown） | `tables_partB.md` |

> 日志说明：两组训练与评测通过 `systemd-run --user` 提交，stdout 进入 journal（`journalctl --user -u w2_exp2a / w2_exp2b / w2_eval_2a / w2_eval_2b / w2_extra_ctrl`），未单独落 `run.log`；训练过程记录与超参以 `effective_config.json` 为准。
