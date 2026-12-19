# DuetSAM-v2 单 Seed 汇报表（seed42）

- 封版 commit：`d021ead594e0b1490f54ed1a5ae57f9345cca960`
- 协议：1% 有标注、20 epoch、512 z2 密集提示、`dense_only` 主部署模式
- 这是**单 seed 初步结果**，不是 4-seed Mean±Std；ACDC 为一次性盲测

## 主结果

| 数据集 | 参考最佳 Dice | 本次 seed42 Dice | Δ | IoU | HD95-224 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| Polyp | 81.49 | **84.44** | +2.95 | 77.90 | 18.43 | ✅ 完成 |
| ISIC | 88.64 | **89.05** | +0.41 | 82.05 | 16.18 | ✅ 完成 |
| BUSI | 68.04 | **71.87** | +3.83 | 62.31 | 31.65 | ✅ 完成 |
| ACDC-RV | 69.97 | **76.17** | +6.20 | 67.81 | 14.23 | ✅ 完成 |
| ACDC-MYO | 81.27 | **85.65** | +4.38 | 76.31 | 3.62 | ✅ 完成 |
| ACDC-LV | 85.73 | **88.36** | +2.63 | 83.25 | 5.09 | ✅ 完成 |

## 对比来源

- Polyp：Control / 旧 DuetSAM 宏平均 81.37–81.49
- ISIC：comparison_examples_8 旧 DuetSAM
- BUSI：Control；旧 DuetSAM 4-seed 66.46
- ACDC-RV：SynFoC 4-seed
- ACDC-MYO：旧 DuetSAM 4-seed
- ACDC-LV：SynFoC 4-seed

## Polyp 分域（seed42，`dense_only`）

| 数据集 | Dice | IoU | HD95-224 |
|---|---:|---:|---:|
| Kvasir | 89.95 | 84.46 | 15.92 |
| CVC-ClinicDB | 82.70 | 75.94 | 22.62 |
| CVC-ColonDB | 78.99 | 71.23 | 21.61 |
| CVC-300 | 92.37 | 86.39 | 5.28 |
| ETIS-LaribPolypDB | 78.19 | 71.46 | 26.73 |

## 结论口径

四个模态的 seed42 均已完成。可向导师汇报：**Polyp / ISIC / BUSI / ACDC 单 seed 均已超过所列参考最佳值**；正式论文仍需等待 4-seed Mean±Std。

> 所有数值来自 `duetsam_v2_frozen_1pct_20261214/evals/*_seed42_test/summary_w5f.json`，未在测试集上调参。

---

## 附录 A：ISIC / Polyp 1% vs 10% 完整实验日志（seed42）

本附录用于向导师说明 ISIC 与 Polyp 在 10% 预算下出现单 seed 退化的完整证据。所有训练均为 seed42、20 epoch、同一封版方法；主部署模式固定为 `dense_only`。10% 结果见 [PROD_10PCT_SINGLE_SEED_REPORT_20261215.md](PROD_10PCT_SINGLE_SEED_REPORT_20261215.md)。

### A.1 结论先行

1. **不是 10% 清单漏掉 1% 样本。** Polyp 的 13 个 1% 标签全部包含在 130 个 10% 标签中；ISIC 的 26 个 1% 标签全部包含在 259 个 10% 标签中，缺失数均为 0。
2. **Polyp 不是全面退化。** `dense_only` 测试宏平均 Dice 从 84.44 降到 84.11（-0.33pp），但验证集从 90.73 升到 90.87（+0.14pp）；`dense_top1`、`ifp_top1`、`no_prompt`、`gt_point` 四个测试模式均上升。退化主要集中在 CVC-300 与 ETIS 两个测试域。
3. **ISIC 是更广泛的单 seed 退化。** 验证集 Dice 89.86→89.50（-0.36pp），测试集 89.05→88.59（-0.46pp）；五种提示模式的测试 Dice 全部下降，1000 张测试图中 633 张下降、336 张上升、31 张基本不变。
4. **当前不能据此调整方法。** 这是单 seed 结果，且 10% 改变了有/无标注池比例、IFP alignment 支持集和优化轨迹；Code Freeze 下不得根据 test 掉点重新调参。

### A.2 代码与协议溯源

| 项目 | 1% seed42 | 10% seed42 |
|---|---|---|
| 封版 commit | `d021ead594e0b1490f54ed1a5ae57f9345cca960` | 同左 |
| 训练入口 | `experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py` | 同左 |
| 数据根目录 | `experiments/semi_supervised/benchmark/data_v3` | 同左 |
| 标签清单 | `train_1pct.txt` | `train_10pct.txt` |
| 训练轮数 | 20 | 20 |
| 主部署模式 | `dense_only` | `dense_only` |
| checkpoint 选择 | 训练期 val Mean IoU 最大 | 同左 |
| 测试集使用 | 冻结后一次性评测 | 冻结后一次性评测 |

10% 适配器只增加了预算到数据清单的映射：`prepare_group(..., budget)` 读取 `train_{budget}pct.txt`。模型结构、损失函数和封版超参未改。1% 的 Wave 7 运行使用封版时适配器；10% 使用支持预算选择的适配器，`--budget 1` 行为保持不变。

### A.3 数据划分审计

| 数据集 | 预算 | train | val | test | labeled | unlabeled | labeled ratio | label hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Polyp | 1% | 1305 | 145 | 798* | 13 | 1292 | 0.996% | `3ea04b6f463a9dded5ac64c33aa86e6831301273c1bcb995dce659b12d4cdd8e` |
| Polyp | 10% | 1305 | 145 | 798* | 130 | 1175 | 9.962% | `233f793f418f78461d88e9b3570f05e1e7d8291f3443b735daf00b52a27eea35` |
| ISIC | 1% | 2594 | 100 | 1000 | 26 | 2568 | 1.002% | `95e27f0f04fe1a1887d58f1aeb08e63d415b941ab91cc273c0781677657764fe` |
| ISIC | 10% | 2594 | 100 | 1000 | 259 | 2335 | 9.984% | `e4f7fa26125f11cc1f8a49436826131412146f7fe5e17967e8cebdde497f4c50` |

\* Polyp 的 test 为五个公开测试集：Kvasir 100、CVC-ClinicDB 62、CVC-ColonDB 380、CVC-300 60、ETIS-LaribPolypDB 196，共 798 张。

| 数据集 | 1% labeled | 10% labeled | 1% ⊂ 10% | 缺失 |
|---|---:|---:|---|---:|
| Polyp | 13 | 130 | 是 | 0 |
| ISIC | 26 | 259 | 是 | 0 |

Polyp 10% 清单按旧 `train_combined.csv` 的图像名重新映射到当前 `train_all.txt`，不是把旧索引直接按当前排序取行。映射后 130 个名称唯一、全部存在于训练清单，且包含原 13 个 1% 名称。

### A.4 固定超参数

| 参数 | 值 |
|---|---|
| seed | 42 |
| epochs | 20 |
| batch_size / val_batch_size | 2 / 2 |
| num_workers | 2 |
| lr / warmup_steps | 2e-4 / 100 |
| lr_schedule | cosine |
| alignment_epochs | 1 |
| teacher_weight | 0.25 |
| labeled_batch_probability | 0.5 |
| unsupervised_rampup_epochs | 3 |
| train_prompt_dropout | 0.50 |
| train_point_jitter_pixels | 48 |
| use_dense_mask_prompt / dense_mask_form | true / z2 |
| train_mask_downscaling | true |
| train_dense_mask_dropout / noise_std | 0.15 / 0.30 |
| enable_geom_aug / enable_scale_copypaste | true / true |
| soft_tta_teacher | true |
| soft_tta_min_pred_iou / min_view_iou | 0.75 / 0.70 |
| train_mask_decoder | false |
| anchor_soft_weight | 0.0 |

<details>
<summary>完整训练命令模板</summary>

```bash
ROOT=/datanas01/nas01/Student-home/2024U/YBC
BENCH=$ROOT/experiments/semi_supervised/benchmark
DATA=$BENCH/data_v3
PY=$ROOT/CPAC-SAM/venv/bin/py3v
ADAPTER=$ROOT/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
EVAL=$BENCH/diag_wave5fix_20261213/pipeline/wave5fix_eval.py

COMMON=(--seed 42 --data_root "$DATA" --epochs 20 --lr_schedule cosine
  --use_dense_mask_prompt --dense_mask_form z2 --train_mask_downscaling
  --train_prompt_dropout 0.50 --train_point_jitter_pixels 48
  --train_dense_mask_dropout 0.15 --train_dense_mask_noise_std 0.3
  --labeled_batch_probability 0.5 --teacher_weight 0.25
  --unsupervised_rampup_epochs 3
  --enable_geom_aug --enable_scale_copypaste --soft_tta_teacher
  --soft_tta_min_pred_iou 0.75 --soft_tta_min_view_iou 0.70)

# 1% Wave 7
$PY -u "$ADAPTER" --group Polyp --budget 1 --labeled_num 13 \
  --out "$BENCH/diag_wave7_20261214/exp7_polyp" --gpu 0 "${COMMON[@]}"
$PY -u "$ADAPTER" --group ISIC --budget 1 \
  --out "$BENCH/diag_wave7_20261214/exp7_isic" --gpu 1 "${COMMON[@]}"

# 10% 生产
$PY -u "$ADAPTER" --group Polyp --budget 10 \
  --out "$BENCH/duetsam_v2_frozen_10pct_20261215/runs/Polyp_seed42" --gpu 0 "${COMMON[@]}"
$PY -u "$ADAPTER" --group ISIC --budget 10 \
  --out "$BENCH/duetsam_v2_frozen_10pct_20261215/runs/ISIC_seed42" --gpu 1 "${COMMON[@]}"

# 每个 run 的 val/test 五模式评测
W5F_GPU=$GPU $PY "$EVAL" --group "$GROUP" --split val \
  --run_dir "$RUN" --out "$OUTD_VAL" --resize 512
W5F_GPU=$GPU $PY "$EVAL" --group "$GROUP" --split test \
  --run_dir "$RUN" --out "$OUTD_TEST" --resize 512
```

</details>

### A.5 运行日志要点

| run | alignment | main training | batch | checkpoint bytes | 训练期最佳 val epoch | 最终 epoch |
|---|---:|---:|---:|---:|---:|---:|
| Polyp 1% | 24.46s | 7837.77s | 2 | 903611311 | 19（IoU 84.34 / F1 90.15） | 20（IoU 84.10 / F1 89.96） |
| Polyp 10% | 56.37s | 11535.04s | 2 | 903611311 | 18（IoU 86.40 / F1 91.86） | 20（IoU 86.25 / F1 91.76） |
| ISIC 1% | 0.00s（复用已有 checkpoint） | 18487.49s | 2 | 903611311 | 16（IoU 84.05 / F1 90.53） | 20（IoU 82.81 / F1 89.48） |
| ISIC 10% | 153.77s | 21093.50s | 2 | 903611311 | 10（IoU 83.00 / F1 89.77） | 20（IoU 81.81 / F1 89.05） |

关键日志原文：

```text
# Polyp 1%
[duetsam-adapter] Polyp: train=1305 val=145 labeled=13/13 seed=[282, 359, 389, 455, 490]...
[duetsam-adapter] alignment head training finished in 24.5s
[duetsam-adapter] main training (batch=2) finished in 7837.8s

# Polyp 10%
[duetsam-adapter] Polyp: train=1305 val=145 labeled=130/130 seed=[6, 16, 24, 45, 61]...
[duetsam-adapter] alignment head training finished in 56.4s
[duetsam-adapter] main training (batch=2) finished in 11535.0s

# ISIC 1%
[duetsam-adapter] ISIC: train=2594 val=100 labeled=26/26 seed=[73, 267, 447, 485, 678]...
[duetsam-adapter] alignment checkpoint already exists, skipping
[duetsam-adapter] main training (batch=2) finished in 18487.5s

# ISIC 10%
[duetsam-adapter] ISIC: train=2594 val=100 labeled=259/259 seed=[0, 11, 28, 51, 62]...
[duetsam-adapter] alignment head training finished in 153.8s
[duetsam-adapter] main training (batch=2) finished in 21093.5s
```

注意：ISIC 1% 的 alignment checkpoint 是已存在的文件被复用；Polyp 1% 与两个 10% run 都重新训练了 alignment head。该差异已保留在日志中，后续多 Seed 分析应将其视为潜在混杂因素。

### A.6 逐 epoch 训练期验证日志

下表来自各 run 的 `metrics.csv`。checkpoint 按训练期 val Mean IoU 最大保存；该训练期验证使用 `eval_prompt_generator`，与最终五模式评测的 `dense_only` 口径不同。

#### Polyp

| epoch | 1% IoU | 1% F1 | 10% IoU | 10% F1 | ΔIoU(pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 76.05 | 83.36 | 74.98 | 82.56 | -1.07 |
| 1 | 82.47 | 89.00 | 80.48 | 87.26 | -1.99 |
| 2 | 80.83 | 87.44 | 83.95 | 90.10 | +3.12 |
| 3 | 81.43 | 88.11 | 83.96 | 89.83 | +2.53 |
| 4 | 82.11 | 88.55 | 82.88 | 88.93 | +0.77 |
| 5 | 82.57 | 88.91 | 84.33 | 90.18 | +1.76 |
| 6 | 83.26 | 89.24 | 84.04 | 89.99 | +0.78 |
| 7 | 83.02 | 89.12 | 86.04 | 91.48 | +3.02 |
| 8 | 82.62 | 88.81 | 85.54 | 91.10 | +2.92 |
| 9 | 83.03 | 89.23 | 85.35 | 90.92 | +2.32 |
| 10 | 82.96 | 89.19 | 86.15 | 91.57 | +3.19 |
| 11 | 84.06 | 89.97 | 85.94 | 91.38 | +1.88 |
| 12 | 82.39 | 88.63 | 85.99 | 91.46 | +3.60 |
| 13 | 83.96 | 89.77 | 85.27 | 90.95 | +1.31 |
| 14 | 82.88 | 89.08 | 85.95 | 91.48 | +3.07 |
| 15 | 84.11 | 90.00 | 85.41 | 90.94 | +1.30 |
| 16 | 83.57 | 89.59 | 86.13 | 91.62 | +2.56 |
| 17 | 84.05 | 89.93 | 86.08 | 91.61 | +2.03 |
| 18 | 84.22 | 90.07 | 86.40 | 91.86 | +2.18 |
| 19 | 84.34 | 90.15 | 86.15 | 91.68 | +1.81 |
| 20 | 84.10 | 89.96 | 86.25 | 91.76 | +2.15 |

#### ISIC

| epoch | 1% IoU | 1% F1 | 10% IoU | 10% F1 | ΔIoU(pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 68.03 | 78.49 | 68.34 | 78.31 | +0.31 |
| 1 | 82.56 | 89.41 | 78.95 | 87.44 | -3.61 |
| 2 | 82.35 | 89.47 | 80.97 | 88.64 | -1.38 |
| 3 | 82.59 | 89.58 | 80.73 | 88.42 | -1.86 |
| 4 | 82.50 | 89.60 | 82.37 | 89.44 | -0.13 |
| 5 | 82.60 | 89.67 | 80.09 | 88.03 | -2.51 |
| 6 | 81.07 | 88.55 | 79.96 | 87.95 | -1.11 |
| 7 | 82.12 | 89.20 | 81.06 | 88.13 | -1.06 |
| 8 | 82.24 | 89.26 | 81.62 | 88.77 | -0.62 |
| 9 | 82.02 | 89.10 | 82.13 | 89.13 | +0.11 |
| 10 | 81.96 | 88.99 | 83.00 | 89.77 | +1.04 |
| 11 | 82.59 | 89.47 | 81.83 | 88.96 | -0.76 |
| 12 | 82.83 | 89.57 | 81.65 | 88.92 | -1.18 |
| 13 | 82.28 | 89.21 | 81.94 | 89.17 | -0.34 |
| 14 | 82.93 | 89.64 | 81.00 | 88.50 | -1.93 |
| 15 | 84.00 | 90.51 | 81.83 | 89.01 | -2.17 |
| 16 | 84.05 | 90.53 | 82.01 | 89.28 | -2.04 |
| 17 | 82.50 | 89.29 | 82.71 | 89.72 | +0.21 |
| 18 | 82.90 | 89.57 | 82.24 | 89.37 | -0.66 |
| 19 | 82.88 | 89.56 | 82.35 | 89.51 | -0.53 |
| 20 | 82.81 | 89.48 | 81.81 | 89.05 | -1.00 |

### A.7 最终 val / test 评测日志

#### `dense_only` 汇总

| 数据集 | 预算 | val Dice | val IoU | val HD95 | test Dice | test IoU | test HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Polyp | 1% | 90.73 | 84.75 | 15.48 | 84.44 | 77.90 | 18.43 |
| Polyp | 10% | 90.87 | 85.19 | 14.83 | 84.11 | 77.38 | 19.64 |
| ISIC | 1% | 89.86 | 83.11 | 14.30 | 89.05 | 82.05 | 16.18 |
| ISIC | 10% | 89.50 | 82.38 | 15.22 | 88.59 | 80.95 | 17.28 |

#### Polyp 分域 test（`dense_only`）

| 测试域 | 1% Dice | 10% Dice | ΔDice(pp) | 1% IoU | 10% IoU | ΔIoU(pp) | 1% HD95 | 10% HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kvasir | 89.95 | 90.33 | +0.38 | 84.46 | 84.79 | +0.33 | 15.92 | 16.77 |
| CVC-ClinicDB | 82.70 | 82.85 | +0.15 | 75.94 | 76.51 | +0.57 | 22.62 | 19.15 |
| CVC-ColonDB | 78.99 | 80.64 | +1.66 | 71.23 | 72.89 | +1.66 | 21.61 | 23.02 |
| CVC-300 | 92.37 | 89.88 | -2.48 | 86.39 | 83.31 | -3.08 | 5.28 | 8.43 |
| ETIS-LaribPolypDB | 78.19 | 76.84 | -1.35 | 71.46 | 69.39 | -2.07 | 26.73 | 30.82 |
| **五域宏平均** | **84.44** | **84.11** | **-0.33** | **77.90** | **77.38** | **-0.52** | **18.43** | **19.64** |

#### Polyp test 五模式

| mode | 1% Dice | 10% Dice | ΔDice(pp) | 1% IoU | 10% IoU | 1% HD95 | 10% HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense_only | 84.44 | 84.11 | -0.33 | 77.90 | 77.38 | 18.43 | 19.64 |
| dense_top1 | 83.25 | 84.23 | +0.98 | 76.97 | 77.80 | 19.80 | 18.02 |
| ifp_top1 | 82.29 | 83.78 | +1.49 | 75.98 | 77.52 | 21.70 | 18.54 |
| no_prompt | 78.77 | 81.43 | +2.66 | 72.38 | 74.37 | 29.88 | 27.56 |
| gt_point | 87.98 | 89.26 | +1.28 | 81.06 | 82.65 | 12.89 | 11.35 |

#### ISIC test 五模式

| mode | 1% Dice | 10% Dice | ΔDice(pp) | 1% IoU | 10% IoU | 1% HD95 | 10% HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense_only | 89.05 | 88.59 | -0.46 | 82.05 | 80.95 | 16.18 | 17.28 |
| dense_top1 | 89.17 | 88.62 | -0.54 | 82.15 | 81.07 | 15.79 | 16.76 |
| ifp_top1 | 89.27 | 88.75 | -0.53 | 82.31 | 81.36 | 15.74 | 17.10 |
| no_prompt | 88.96 | 87.90 | -1.06 | 81.97 | 80.14 | 16.69 | 19.49 |
| gt_point | 89.24 | 88.82 | -0.42 | 82.28 | 81.45 | 15.82 | 17.11 |

### A.8 逐图配对统计（test，探索性分析）

以下按相同 `dataset + image` 配对 1% 与 10% 的 `dense_only` 结果。该分析仅用于解释现象，**不用于选参或调参**。

| 数据集 | 配对数 | 平均逐图 ΔDice | 中位数 ΔDice | ΔDice 5% / 95% 分位 | 上升 / 下降 / 基本不变 |
|---|---:|---:|---:|---|---:|
| ISIC | 1000 | -0.46pp | -1.03pp | -7.48 / +8.25pp | 336 / 633 / 31 |
| Polyp | 798 | +0.33pp | -0.05pp | -13.60 / +16.12pp | 342 / 386 / 70 |

Polyp 的“宏平均 -0.33pp”与“逐图平均 +0.33pp”并不矛盾：宏平均对五个测试域等权，逐图平均对 798 张图等权。CVC-ColonDB 有 380 张且平均提升 +1.66pp，抬高了逐图平均；CVC-300 与 ETIS 样本数较少但下降更明显，拉低了五域宏平均。

#### ISIC 按 GT 面积四分位

| 面积四分位 | n | 平均逐图 ΔDice |
|---|---:|---:|
| Q1（最小） | 250 | -0.06pp |
| Q2 | 250 | -1.35pp |
| Q3 | 250 | -0.83pp |
| Q4（最大） | 250 | +0.39pp |

#### Polyp 按 GT 面积四分位

| 面积四分位 | n | 平均逐图 ΔDice |
|---|---:|---:|
| Q1（最小） | 199 | +0.84pp |
| Q2 | 200 | +0.10pp |
| Q3 | 199 | -2.01pp |
| Q4（最大） | 200 | +2.39pp |

#### ISIC 下降最多的 5 张

| dataset | image | gt_area | 1% Dice | 10% Dice | ΔDice(pp) |
|---|---|---:|---:|---:|---:|
| ISIC2018 | ISIC_0024188.jpg | 0.3955 | 88.57 | 12.25 | -76.32 |
| ISIC2018 | ISIC_0022342.jpg | 0.6387 | 71.44 | 26.54 | -44.90 |
| ISIC2018 | ISIC_0036154.jpg | 0.0300 | 84.65 | 56.62 | -28.03 |
| ISIC2018 | ISIC_0036094.jpg | 0.4794 | 80.97 | 55.88 | -25.09 |
| ISIC2018 | ISIC_0022160.jpg | 0.0568 | 94.19 | 69.66 | -24.53 |

#### ISIC 提升最多的 5 张

| dataset | image | gt_area | 1% Dice | 10% Dice | ΔDice(pp) |
|---|---|---:|---:|---:|---:|
| ISIC2018 | ISIC_0036151.jpg | 0.0323 | 7.72 | 93.51 | +85.79 |
| ISIC2018 | ISIC_0036138.jpg | 0.0224 | 7.67 | 91.00 | +83.34 |
| ISIC2018 | ISIC_0016020.jpg | 0.0259 | 17.35 | 87.70 | +70.36 |
| ISIC2018 | ISIC_0022552.jpg | 0.0519 | 20.41 | 87.15 | +66.74 |
| ISIC2018 | ISIC_0036176.jpg | 0.1120 | 25.00 | 90.58 | +65.58 |

#### Polyp 下降最多的 5 张

| dataset | image | gt_area | 1% Dice | 10% Dice | ΔDice(pp) |
|---|---|---:|---:|---:|---:|
| ETIS-LaribPolypDB | 60.png | 0.0032 | 82.87 | 3.02 | -79.85 |
| CVC-ClinicDB | 154.png | 0.0054 | 89.58 | 12.70 | -76.88 |
| CVC-ColonDB | 356.png | 0.0046 | 75.65 | 1.94 | -73.71 |
| ETIS-LaribPolypDB | 162.png | 0.0519 | 79.38 | 22.28 | -57.10 |
| CVC-ColonDB | 29.png | 0.0850 | 92.37 | 42.41 | -49.96 |

#### Polyp 提升最多的 5 张

| dataset | image | gt_area | 1% Dice | 10% Dice | ΔDice(pp) |
|---|---|---:|---:|---:|---:|
| ETIS-LaribPolypDB | 158.png | 0.0116 | 0.00 | 92.40 | +92.40 |
| CVC-ColonDB | 358.png | 0.0040 | 0.00 | 90.48 | +90.48 |
| CVC-ColonDB | 116.png | 0.0140 | 0.00 | 84.47 | +84.47 |
| ETIS-LaribPolypDB | 54.png | 0.0144 | 19.14 | 93.94 | +74.79 |
| CVC-ColonDB | 379.png | 0.0069 | 8.85 | 71.21 | +62.36 |

### A.9 给导师的分析口径

#### 已经可以排除的解释

- **标签遗漏/不包含**：1% 标签是 10% 标签的真子集，缺失为 0。
- **模型结构或损失改变**：1% 与 10% 使用同一封版方法，超参一致。
- **训练失败或 OOM**：这四个 run 均以 batch=2 完成 20 epoch，无 OOM 重试。
- **checkpoint 选择泄漏**：checkpoint 按训练期 val Mean IoU 选择，未按 test 选点。

#### Polyp：更像“提示模式 + 测试域”的局部退化

- 训练期 val IoU 从最佳 84.34 提升到 86.40，最终独立 val `dense_only` 也提升 +0.14pp Dice，说明表征/分割能力没有整体下降。
- test `dense_only` 略降，但 `dense_top1` +0.98pp、`ifp_top1` +1.49pp、`no_prompt` +2.66pp、`gt_point` +1.28pp。
- `gt_point - dense_only` 的 oracle gap 从 3.54pp 扩大到 5.15pp，说明 10% 下纯密集提示与点提示之间的校准差异更大。
- 分域退化集中在 CVC-300（-2.48pp）和 ETIS（-1.35pp），而 ColonDB +1.66pp、Kvasir +0.38pp、ClinicDB +0.15pp。
- 因此 Polyp 的 -0.33pp 不能解释为“10% 标注导致模型全面变差”，更像固定 `dense_only` 部署模式在特定域/提示校准上的单 seed 波动。

#### ISIC：更像 10% 固定配方下的优化/alignment 轨迹变化

- val 与 test 同时下降，且五种模式全部下降，说明不是单一提示模式的问题。
- 633/1000 张下降，中位数 -1.03pp，退化具有较广的样本覆盖。
- 10% 的训练期最佳 val 出现在 epoch 10（IoU 83.00），1% 出现在 epoch 16（IoU 84.05）；10% 后半程 val 没有继续提升。
- 10% 的 IFP alignment 使用 259 张支持集重新训练，1% 使用 26 张支持集且 checkpoint 为复用；alignment 支持集扩大可能改变了提示分布。
- 10% 还将 233 张图从无标注池移入有标注池，teacher 伪标签损失的有效无标注样本构成发生变化；固定 `teacher_weight=0.25` 与 rampup 可能不再处于最合适的工作点。
- 这些是**待验证假设**，不是已证明根因；当前只有单 seed，不能排除随机初始化/数据顺序波动。

#### 建议的后续验证（不在当前 Code Freeze 中执行）

1. 先完成 1% 四 Seed，确认 1% 结果的均值与方差。
2. 若导师需要解释 10%，再单独预注册 10% 多 Seed；不要用当前 test 逐图结果调参。
3. 比较时固定 alignment checkpoint 策略（全部重训或全部复用），避免 ISIC 1% 复用、10% 重训的混杂。
4. 以 val 曲线和 val-only 分析判断 10% 是否稳定；test 仅做最终一次性报告。

### A.10 产物索引

| 产物 | 路径 |
|---|---|
| Polyp 1% effective config | [effective_config.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_polyp/effective_config.json) |
| Polyp 1% 训练日志 | [exp7_polyp.log](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_polyp.log) |
| Polyp 1% epoch 指标 | [metrics.csv](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_polyp/Polyp/metrics.csv) |
| Polyp 1% val 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/eval_exp7_polyp_val/summary_w5f.json) |
| Polyp 1% test 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/eval_exp7_polyp_test/summary_w5f.json) |
| Polyp 10% effective config | [effective_config.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/runs/Polyp_seed42/effective_config.json) |
| Polyp 10% 训练日志 | [Polyp_seed42.log](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/logs/Polyp_seed42.log) |
| Polyp 10% epoch 指标 | [metrics.csv](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/runs/Polyp_seed42/Polyp/metrics.csv) |
| Polyp 10% val 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/evals/Polyp_seed42_val/summary_w5f.json) |
| Polyp 10% test 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/evals/Polyp_seed42_test/summary_w5f.json) |
| ISIC 1% effective config | [effective_config.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_isic/effective_config.json) |
| ISIC 1% 训练日志 | [exp7_isic.log](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_isic.log) |
| ISIC 1% epoch 指标 | [metrics.csv](experiments/semi_supervised/benchmark/diag_wave7_20261214/exp7_isic/ISIC/metrics.csv) |
| ISIC 1% val 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/eval_exp7_isic_val/summary_w5f.json) |
| ISIC 1% test 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/diag_wave7_20261214/eval_exp7_isic_test/summary_w5f.json) |
| ISIC 10% effective config | [effective_config.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/runs/ISIC_seed42/effective_config.json) |
| ISIC 10% 训练日志 | [ISIC_seed42.log](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/logs/ISIC_seed42.log) |
| ISIC 10% epoch 指标 | [metrics.csv](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/runs/ISIC_seed42/ISIC/metrics.csv) |
| ISIC 10% val 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/evals/ISIC_seed42_val/summary_w5f.json) |
| ISIC 10% test 汇总 | [summary_w5f.json](experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/evals/ISIC_seed42_test/summary_w5f.json) |

> 本附录中的逐图统计是 test 上的事后探索性分析，只用于向导师解释退化现象，没有用于任何模型、阈值或超参选择。


