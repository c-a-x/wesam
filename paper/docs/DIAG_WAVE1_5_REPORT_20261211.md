# Wave 1.5 机制验证报告（2026-12-11）

- **对象**：Polyp 1% 对照组权重（`anchor_pilot_20261210/control/Polyp_1pct/seed42/best_model.pth`），未重训 SAM2
- **协议**：所有超参（归一化、头、重排公式、峰值阈值、并集开关）只在 **Polyp_val（145 张）** 上选择；5 个测试集各评测 **1 次**
- **约束**：未修改 DuetSAM 主源码；新脚本与输出全部在 `experiments/semi_supervised/benchmark/diag_wave1_5_20261211/`
- **结论摘要**：
  1. **DINOv3 目前确实没有做 ImageNet 归一化**（源码证据见第 1 节）；但补上归一化对验证集命中率无影响（两版均 100%），Dice 仅 b2 从 88.12→88.60，**不是瓶颈**。
  2. **重新训练定位头没有带来提升，反而更差**：B2（最佳）测试均值 **80.47**，低于基线 **81.49**（−1.02pp）；跨域命中率全面下降（ETIS 83.67%→79.08%，ColonDB 89.21%→85.26%）。
  3. **C 重排基本无效**：测试 **80.41**（相对 B2 −0.06）。候选质量被提示点锁死——用 B2 点时 multimask oracle 只有 80.33，而用原 AlignCue 点时可到 85.39。
  4. **D 多峰从未真正触发**：新头的密集概率图在 798 张测试图上 **全部只有 1 个峰**（`n_peaks=1`），所以 D 与 B2 完全相同（80.47）；并集 U 等同 C（80.41）。低阈值 tau=0.3 会引入伪峰，验证集 Dice 从 88.60 崩到 28.65。
  5. **验证集已饱和，无法用于选型**：原 AlignCue 在 val 上命中率已是 **100%**、Dice 88.68，新头 88.15–88.60——val 与训练同域，测不出跨域定位失败。这是本轮"选型失效"的根本原因。
  6. **附加对照（纯监督）**：`teacher_weight=0`、其余完全一致，五域均值 **80.50**；现有 EchoTrain 半监督为 **81.49**，净收益 **+0.99pp**（验证集最佳 IoU 0.8098 vs 0.8240，+1.42）。

---

## 1. 验证 A：DINOv3 归一化源码核查

### 1.1 结论

**没有归一化。** 进入 DINOv3 的是 `[0,1]` 的 RGB 张量，没有减均值除方差；而 DINOv3 官方示例（同仓库 `dinov3/hub/dinotxt_test.py`）是带 ImageNet 归一化的。这属于训练/官方预处理不一致，但实测影响很小（见 2.2）。

### 1.2 源码依据

**① 模型加载（`DuetSAM/ifp_alignment/common.py:64-90`）**

```python
model = torch.hub.load(repo_or_dir=str(dino_root), model=model_name,
                       source="local", pretrained=False)
state_dict = torch.load(weights, map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=False)
model.to(device).eval()
```

`dinov3_vith16plus`（`assets/DINO/dinov3/dinov3/hub/backbones.py:413`）只是 `_make_dinov3_vit(...)`，**backbone 内部没有任何 Normalize 层**；全仓库检索 `Normalize|0.485|0.456|0.406` 只命中 `notebooks/test.py`、`dinov3/hub/dinotxt_test.py`、`dinov3/eval/...`，即预处理都在模型外。

**② 特征提取（`common.py:120-141`）**

```python
def extract_patch_tokens(model, images, resize, patch_size):
    images = F.interpolate(images.float(), size=(resize, resize), mode="bilinear", align_corners=False)
    ...
    tokens = model.get_intermediate_layers(images, n=1)[0]
```

只做了尺寸插值，**没有 `(x-mean)/std`**。

**③ 调用方输入**：训练数据集 `ToTensor()` 输出 `[0,1]`（`datasets/tools.py:56`），评测端 `np.asarray(...)/255.0`（`eval_baselines.py:59`），两者都直接送入。

**④ 官方对照（`assets/DINO/dinov3/dinov3/hub/dinotxt_test.py:35-44`）**

```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
```

---

## 2. 验证 B：重新训练定位头

### 2.1 设置

- 监督数据：`$CTRL/_duetsam_prep/support/reference_images` 的 **13 张**有标注图（与对照组完全一致）
- 特征：DINOv3-H，512×512，32×32=1024 patch；token 缓存（13 支持 + 145 验证）
- Patch 标签：GT 最近邻缩放到 512 后按 16×16 块均值 ≥0.5；若某图无前景 patch，退回覆盖率最高的 patch
- 损失：patch 级 BCE-Focal（α=0.25, γ=2, `pos_weight=min(neg/pos,20)`）+ 每图 top-32 难负例 BCE
- 网格：B1（L2 归一化 + Linear(1280,1)）wd∈{0,1e-4,1e-3,1e-2}；B2（ProjectionHead 1280→512→512 + Linear(512,1)）wd∈{0,1e-4,1e-3}；均训练 300 epoch，每 10 epoch 在 val 上算命中率
- **选型指标**：val 命中率；命中率饱和时用 val Dice 决胜

### 2.2 归一化对比（val，145 张）

| 特征版本 | 头 | val Dice | val 命中率 |
|---|---|---|---|
| 无归一化（现状） | B1 | 88.15 | 100.0% |
| 无归一化 | B2 | 88.12 | 100.0% |
| ImageNet 归一化 | B1 | 88.15 | 100.0% |
| ImageNet 归一化 | B2 | **88.60** | 100.0% |
| **原 AlignCue（参照）** | — | **88.68** | **100.0%** |

→ 命中率两版都饱和；Dice 差异 ≤0.5pp；按 Dice 选 **ImageNet 归一化 + B2**。归一化不是问题根源。

### 2.3 头训练曲线（val 命中率）

| 版本 | 头 | wd | 最佳 epoch | 命中率 |
|---|---|---|---|---|
| raw | B1 | 0 / 1e-4 / 1e-3 / 1e-2 | 160 / 150 / 220 / 80 | 1.000 / 1.000 / 1.000 / 0.993 |
| raw | B2 | 0 / 1e-4 / 1e-3 | 20 / 20 / 30 | 1.000 / 1.000 / 1.000 |
| imagenet | B1 | 0 / 1e-4 / 1e-3 / 1e-2 | 170 / 250 / 80 / 220 | 1.000 / 1.000 / 1.000 / 1.000 |
| imagenet | B2 | 0 / 1e-4 / 1e-3 | 30 / 30 / 20 | 1.000 / 1.000 / 1.000 |

### 2.4 测试集结果（单点、单 mask）

| 方案 | Kvasir | CVC-ClinicDB | CVC-ColonDB | CVC-300 | ETIS | 均值 |
|---|---|---|---|---|---|---|
| 原 AlignCue（基线） | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | **81.49** |
| B1（imagenet，wd=0） | 86.98 | 77.39 | 73.34 | 88.72 | 66.25 | 78.54 |
| B2（imagenet，wd=0） | 87.62 | 80.31 | 75.05 | 88.62 | 70.75 | **80.47** |

| 命中率 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 全体 |
|---|---|---|---|---|---|---|
| 原 AlignCue | 99.00 | 93.55 | 89.21 | 100.0 | 83.67 | 90.23 |
| B1 | 98.00 | 91.94 | 83.95 | 98.33 | 73.98 | 84.96 |
| B2 | 99.00 | 95.16 | 85.26 | 98.33 | 79.08 | 87.22 |

> B2 只在 Kvasir（+0.16）与 ClinicDB（+1.79）小幅领先，在 ETIS（−3.91）、CVC-300（−1.91）、ColonDB（−1.22）明显落后；命中率同步下降。**用 13 张图形容 patch 分类器，跨域泛化比原对比学习头更差。**

### 2.5 命中/未命中的 Dice 断层（B2，测试集）

| 分组 | n | Dice |
|---|---|---|
| 命中 | 696 | 87.89 |
| 未命中 | 102 | 2.72 |

---

## 3. 验证 C：三候选语义重排

### 3.1 验证集选型（145 张）

| 打分公式 | val Dice |
|---|---|
| `align + blend(a=0.75)` | **88.68** |
| `head + blend(a=0.5)` | 88.66 |
| `head + blend(a=0.75)` | 88.64 |
| `align + blend(a=0.5)` | 88.59 |
| `head + blend(a=0.25)` | 88.42 |
| `align + contrast` | 88.29 |
| `head + contrast` | 85.72 |
| `align + blend(a=0.25)` | 85.55 |
| `align / head + soft_dice` | **74.63**（严重失败） |

→ 锁定 `S=AlignCue 概率图 + blend(alpha=0.75)`。

### 3.2 测试集结果

| 方案 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 均值 |
|---|---|---|---|---|---|---|
| C（重排） | 87.98 | 79.72 | 74.98 | 88.68 | 70.70 | 80.41 |
| B2（不重排） | 87.62 | 80.31 | 75.05 | 88.62 | 70.75 | 80.47 |
| 基线 AlignCue 单 mask | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | 81.49 |

- 候选选择分布：k=2 被选 511 次、k=0 230 次、k=1 57 次。
- 用 B2 点时的 multimask oracle：**80.33**（测试）；用原 AlignCue 点时为 **85.39**（Wave 1）。
→ **候选里的上限由提示点决定**；点变差后，任何免训练重排都捞不回来。

---

## 4. 验证 D：多峰正负点与多峰并集

### 4.1 验证集网格（B2 密集图，tau/dmin/负点）

| 配置 | val Dice |
|---|---|
| tau=0.5, d=2, 无负点 | **88.60** |
| tau=0.5, d=4, 无负点 | 88.60 |
| tau=0.7, d=2, 无负点 | 88.60 |
| tau=0.7, d=4, 无负点 | 88.60 |
| tau=0.5/0.7, 有负点 | 87.85 |
| tau=0.3, 无负点 | 28.65 |
| tau=0.3, 有负点 | 32.86 |

- 加入负点 **−0.75pp**；tau 降到 0.3 会引入伪峰 → 崩塌到 ~30。
- 锁定：`tau=0.5, dmin=2, 无负点, union=on`（val：single 88.60 → union 88.64）。

### 4.2 测试集结果

| 方案 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 均值 |
|---|---|---|---|---|---|---|
| D（多峰单次解码） | 87.62 | 80.31 | 75.05 | 88.62 | 70.75 | 80.47 |
| U（多峰分别解码 + 重排 + 并集） | 87.98 | 79.72 | 74.98 | 88.68 | 70.70 | 80.41 |

- **D 与 B2 逐位相同**：798 张测试图的 `n_peaks` 全部为 **1**（B2 密集图只有一个显著峰），多峰分支从未触发。
- U 与 C 等价（同样因为只有单峰，并集退化为单次重排）。
- 多连通域子集（Kvasir 23 张、ClinicDB 10 张、ETIS 6 张、ColonDB 3 张）Dice：B2 72.91 / 58.18 / 63.47 / 68.83，U 74.51 / 55.18 / 62.99 / 68.67 —— **Kvasir 多连通域 +1.60，ClinicDB −3.00，整体没有稳定收益**。

---

## 5. 「B + C + D 最佳组合」的最终 5 域结果

锁定配置：**B2 头（ImageNet 归一化）+ C（AlignCue 图，blend α=0.75）+ D（tau=0.5, dmin=2, 无负点）+ 并集**

| 指标 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 均值 |
|---|---|---|---|---|---|---|
| Dice | 87.98 | 79.72 | 74.98 | 88.68 | 70.70 | **80.41** |
| IoU | 81.78 | 72.73 | 68.34 | 82.18 | 65.21 | 74.05 |
| HD95-224 | 23.28 | 25.89 | 29.46 | 9.26 | 37.14 | 25.01 |
| ASD-224 | 3.96 | 7.04 | 14.79 | 4.45 | 19.30 | 9.91 |
| 命中率（B2 点） | 99.00 | 95.16 | 85.26 | 98.33 | 79.08 | 87.22 |

对照：基线 AlignCue **81.49 / 74.99 / 22.75**；B2 **80.47**；C **80.41**。**组合没有超过基线，−1.08pp。**

---

## 6. 附加对照：纯监督（Stride-aligned 1%）

- 配置：同对照组（Polyp、1%、13 张、seed 42、10 epoch、batch 2、同对齐头），仅 `--teacher_weight 0.0` 关闭伪标签项
- 验证集最佳 IoU：**0.8098**（第 4 轮）vs 半监督 **0.8240**（第 6 轮）→ **+1.42pp**

| 测试集 | 纯监督 Dice | 半监督 Dice | Δ |
|---|---|---|---|
| Kvasir | 84.83 | 87.46 | **+2.63** |
| CVC-ClinicDB | 77.84 | 78.52 | +0.68 |
| CVC-ColonDB | 74.59 | 76.27 | **+1.68** |
| CVC-300 | 91.68 | 90.53 | −1.15 |
| ETIS-LaribPolypDB | 73.55 | 74.66 | **+1.11** |
| **均值** | **80.50** | **81.49** | **+0.99** |

> EchoTrain（师生半监督）确实带来净收益，且在越难的域收益越大（Kvasir/ColonDB/ETIS），只在最简单的 CVC-300 上轻微回退。

---

## 7. 为什么 B/C/D 全部失败

1. **验证集饱和导致选型失效**：val 与训练同域，原头命中率已是 100%，新头也是 100%，Dice 88.15–88.68 无区分度。任何在 val 上"选更好"的动作实际是在噪声里选。
2. **13 张图的 patch 监督跨域过拟合**：B2 在 val 上与原头打平（88.60 vs 88.68），但在 ETIS 上命中率掉 4.6pp、Dice 掉 3.9pp。13 张支持图不足以学到跨中心不变的"前景语义"。
3. **候选上限由提示点决定**：同一个冻结 SAM，AlignCue 点下 oracle 85.39，B2 点下 oracle 只有 80.33。重排只能在给定点的候选里挑，无法补偿定位退化。
4. **密集图退化单峰**：新头的概率图只有一个主导峰，多峰提示从未触发；这同时说明"多连通域"的失败不是"峰没找全"，而是**单点提示本身无法表达多目标**，需要显式的区域/多点提示策略（且要能避免 tau 过松引入伪峰）。
5. **负点有害**：在病灶边界附近取低分点常落在另一个病灶或邻近组织上，−0.75pp。

---

## 8. 建议（Wave 2 方向）

1. **换验证集**：用跨中心域（如 ETIS 的 1/3、ColonDB 的 1/3）做选型，而不是同域 val——否则任何定位改进都无法被选择出来。**这是当前协议最大的漏洞。**
2. **定位头不要用 13 张图从零训 patch 分类**；改用（a）原型/相似度方法（少样本无需训练），或（b）在原 AlignCue 头基础上做轻量校准，而不是替换。
3. **多目标提示**：显式检测多个候选峰（不同尺度/不同阈值），每个峰独立解码后按"与 GT 无关的"质量分（如 SAM IoU 头与语义一致性组合）筛选，再并集；本轮的并集在 Kvasir 多连通域上 +1.60，说明方向可行，但需要一个不依赖单峰 dense map 的峰检测器。
4. **把 100% 标注的差距当上界参考**：历史 full_gt 均值 82.10（Wave 1 报告），而 1% 基线 81.49 —— 1% 已经接近 100% 标注水位，提示定位即使修好，天花板也有限；真正值得投入的是**跨中心域**（ETIS 74.66 vs 全监督 73.67 已接近饱和）。

---

## 9. 复现与产物

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
OUT=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave1_5_20261211

$PY -u $OUT/b_heads.py                      # 缓存 token + 训练 B1/B2 网格（约 45 min）
$PY -u $OUT/b_norm_compare.py               # 两种归一化的 val Dice/命中率（选定 imagenet+b2）
$PY -u $OUT/wave15_eval.py --split val      # val 上 C/D 网格（约 5.5 min）
$PY $OUT/wave15_select.py                   # 选 C 公式 / D 峰值参数
$PY -u $OUT/wave15_eval.py --split val_union --selection $OUT/selection.json
$PY -u $OUT/wave15_eval.py --split test --selection $OUT/selection.json   # 5 域各一次（约 13 min）
$PY $OUT/aggregate.py                       # 汇总表格
```

| 产物 | 路径 |
|---|---|
| 定位头与选型记录 | `heads/b1_{raw,imagenet}.pt`、`heads/b2_*.pt`、`heads/selection.json` |
| 归一化对比 | `norm_choice.json` |
| 验证集 C/D 网格 | `eval_val_per_image.csv` |
| 验证集并集 | `eval_val_union_per_image.csv` |
| 测试集逐图（B1/B2/C/D/U + 命中） | `eval_test_per_image.csv` |
| 测试集汇总 | `aggregate_test.json` |
| 锁定配置 | `selection.json` |
| 纯监督对照 | `supervised/Polyp_1pct/seed42/{run.log, effective_config.json, eval_attempt_1/summary.json}` |
| 脚本 | `b_heads.py`、`b_norm_compare.py`、`wave15_eval.py`、`wave15_select.py`、`aggregate.py` |

> 限制：单 seed、单权重；所有测试集仅用于探索性诊断（项目内已标记 exploratory），不得作为确认性结论；ACDC 冻结测试集未访问。验证集（Kvasir+ClinicDB 同域）已饱和，本轮所有"选择"实际上缺乏区分度，这一点本身就是最重要的结论。
