# Anchor 锚点方案 Pilot 实验报告（供外部专家分析）

- **日期**：2026-12-10
- **目的**：验证「在现有师生半监督框架中加入固定 Anchor 分支」这一新方案，相对现有方法是否带来提升；若未提升，定位原因。
- **结论先行**：按方案原样落地（第 1 轮后冻结锚点 + 概率 MSE，λ_a=0.1），在 Polyp 1% 协议上**没有提升**：五个测试集平均 Dice **−0.33pp**，验证集最佳 IoU **−0.68pp**，边界指标 HD95 **+0.64**（变差）。仅最容易的 CVC-300（+0.79 Dice、HD95 −1.55）与 ETIS（+0.19）有增益。
- **本文用途**：完整记录两套方法的工作内容、实验设置、逐轮曲线、测试结果与核心代码，便于外部专家独立分析失败原因。

---

## 1. 背景与实验目标

现有方法（下文称「当前方法」）是一个面向极低标注预算的半监督医学图像分割框架，包含两个模块：

1. **图文对齐提示点生成模块**：用少量有标注图像 + 类别文本，训练轻量投影头，把冻结 DINOv3 的图像块映射到与冻结文本编码器可比的语义空间，运行时取最高分图像块中心作为 SAM 的点提示。
2. **师生半监督自训练模块**：学生 = SAM 基座 + LoRA（基座冻结）；教师 = 学生的 EMA 副本；教师对弱增强图像生成伪标签，经质量门控后监督学生在强增强图像上的预测。

新方案（Anchor）希望在上述框架中额外加入**第三种角色**：一个固定不变的 Anchor 分支，保留「监督预热阶段学到的分割能力」，用其软预测约束学生，减轻学生持续学习伪标签时的预测漂移。

本 pilot 的唯一目标：**在完全相同的协议下，只增加 Anchor 项，看指标是否提升。**

---

## 2. 当前方法（对照组）完整工作内容

### 2.1 数据与协议

| 项目 | 设置 |
|---|---|
| 数据集组 | Polyp（Kvasir 810 + CVC-ClinicDB 495 = 1305 张训练图） |
| 标注预算 | 1%（**13 张**有标注，来自固定标签种子 1337 的嵌套子集） |
| 划分 | 训练 1305 / 验证 145 / 测试 5 套（Kvasir 100、CVC-ClinicDB 62、CVC-ColonDB 380、CVC-300 60、ETIS-LaribPolypDB 196） |
| 随机种子 | 42（数据采样、增强、初始化） |
| 训练预算 | **10 epochs × 653 iter = 6530 iter**（batch 2） |
| 输入分辨率 | 1024×1024（SAM2 原生；按长边缩放后居中 padding 成正方形） |

### 2.2 提示点生成（AlignCue）

- 每个 (group, seed) 运行**单独训练**一个对齐头：13 张有标注图作为 reference set，1 epoch，seed=42，输出 `ifp_alignment/ifp_medical_foreground_best.pt`。
- 结构：冻结 DINOv3-H + 冻结 CLIP-L；只训练 `img_head` 与 `txt_head` 两个投影头。
- 运行时：DINO patch token → img_head → 与文本 embedding 余弦相似度 → 取最高分 patch 中心 → 1 个正点（无 box）。
- 文本模板（Polyp）：`"a colonoscopy image of a polyp"` 等 3 条。

### 2.3 模型与可训练参数

| 项目 | 设置 |
|---|---|
| 基座 | **SAM2.1 Hiera Large**（`sam2.1_hiera_large.pt`） |
| 冻结 | image encoder、prompt encoder、**mask decoder 全部冻结** |
| 可训练 | image encoder 注意力块 Q/V 上的 **LoRA（rank=4）** |
| 优化器 | Adam，lr 2e-4，weight decay 1e-4，warmup 100 iter，之后恒定（decay steps 60000 未触发） |

> 注意：mask decoder 冻结意味着模型只在特征侧做适配，输出头本身不变。这一点对「输出空间的锚点约束」是否过强可能有关。

### 2.4 每步训练流程（当前方法）

```text
采样 batch（有标注概率 0.7，batch=2）
  ├─ 弱增强：HorizontalFlip / VerticalFlip（几何）
  └─ 强增强：在弱增强结果上叠加 光度增强（Posterize/Equalize/Sharpen/Solarize/
             RandomBrightnessContrast/RandomShadow）
     ⇒ 弱/强视图**空间几何完全一致**（强增强只改光度），提示点坐标无需变换

教师（no_grad）：
  IFP 点提示 + 弱增强图 → 迭代式伪标签生成（max_iters=1）
    · teacher 自评 IoU ≥ 0.8
    · 掩膜非空、面积占比 ≤ 0.6
    · 与上一轮掩膜重叠 ≥ 0.7、新增面积比 ≤ 0.4、新增像素 ≥ 32
  → 合格掩膜二值化为伪标签；不合格则该样本本步无伪标签损失

学生：
  IFP 点提示 + 强增强图 → 预测
  有标注样本：Focal + Dice 对 GT
  无标注样本（有伪标签）：Focal + Dice 对伪标签，+ 0.1 × MSE(预测 IoU, 实际 IoU)

总损失：
  L = 1.0·L_sup + ramp·0.1·(L_focal + L_dice + 0.1·L_iou)
  ramp = min(1, epoch/1)
  （anchor_weight=0，contrast_weight=0，两者均未启用）

反向传播 → 仅更新 LoRA
EMA：teacher ← 0.999·teacher + 0.001·student（每步）
```

### 2.5 验证选模与评测

- 每个 epoch 结束在 145 张验证集上以 IFP 点提示评测，按 **Mean IoU** 保存历史最优 `best-student.pth`。
- 训练结束后，用该 checkpoint 在 5 个冻结测试集上统一评测（Dice / IoU / HD95-224 / ASD-224 / 空预测数）。

---

## 3. 新方案（Anchor）内容与落地实现

### 3.1 用户方案原文要点

1. 先用有标注训练集做**监督预热**，得到模型 S₀；
2. 把 S₀ 复制为 Student、Teacher、**Anchor** 三者（Anchor 必须包含预热后的 LoRA、mask decoder 等可训练组件，不能只复制原始 SAM）；
3. 有标注分支保持原有 GT 监督；无标注分支中，Teacher 照旧产生伪标签；
4. **Anchor 使用弱增强图像 + IFP 点提示**，输出前景软概率图 `p_A`；映射到学生强增强坐标系后，用 **stop-grad MSE** 约束学生概率 `p_S`：

   $$\mathcal{L}_{anchor}=\frac{\sum_{b,i} M_{b,i}\,[p_S^{(b)}(i)-\mathrm{sg}(\tilde p_A^{(b)}(i))]^2}{\sum_{b,i}M_{b,i}+\epsilon}$$

5. 总损失：$\mathcal{L}=\mathcal{L}_{sup}+\lambda_u\mathcal{L}_{pseudo}+\lambda_a\mathcal{L}_{anchor}$，λ_a 起点 **0.1**；
6. Anchor 全程冻结、eval 模式、不接收梯度、不做 EMA 更新；
7. 第一版**不对 Anchor 概率二值化**，也不做置信度筛选（0.55 就约束到 0.55）。

### 3.2 与当前代码的差异（落地时的必要调整）

| 方案原文 | 实际实现 | 原因 |
|---|---|---|
| 「监督预热」后再半监督 | 当前管线**没有独立预热阶段**（有/无标注从第 1 轮起混合采样），因此把「第 1 轮结束时的学生」冻结为 Anchor，从第 2 轮起生效 | 保持总预算 10 epoch 不变，避免对照组占便宜 |
| Anchor 用弱增强 + 点提示，需坐标变换 T | 弱/强视图几何一致（强=弱+光度），**T 为恒等**，无需 warp | 见 `datasets/augmentation.py`、`datasets/tools.py:soft_transform` |
| 新增 λ_a·L_anchor | 新增 `anchor_soft_weight`，默认 0（不影响既有方法） | 保证可回退 |

### 3.3 生效的公式

- 学生：$p_S=\sigma(\text{student}(\text{strong}, q))$
- 锚点：$p_A=\sigma(\text{anchor}(\text{weak}, q))$，`stop_grad`
- 损失：$\mathcal{L}_{anchor}=\mathrm{MSE}(p_S, p_A)$（对整幅图逐像素平均，**无有效区域掩码**，padding 与真实像素一并计入）
- 总损失：$L = 1.0L_{sup} + ramp\cdot(0.1\cdot L_{teacher} + 0.1\cdot L_{anchor}\;)$，其中 $L_{teacher}=L_{focal}+L_{dice}+0.1L_{iou}$（`ramp=1` 从第 2 轮起）

### 3.4 核心代码改动

**① 冻结快照（每个 epoch 开始处）** — `DuetSAM/adaptation.py:126-137`

```python
if anchor_soft_weight > 0 and anchor_model is None and epoch > anchor_snapshot_epoch:
    # Drop any cached activations so the deep copy stays compact.
    model.image_embeddings = None
    model.vision_pos_enc = None
    model.high_res_feats = None
    anchor_model = copy_model(model)
    anchor_model.eval()
    fabric.print(
        f"[anchor] frozen snapshot taken after epoch {anchor_snapshot_epoch} "
        f"(anchor soft loss active from epoch {epoch})"
    )
```

**② Anchor 前向（no_grad，弱增强 + 同一提示点）** — `DuetSAM/adaptation.py:203-212`

```python
with torch.inference_mode(), fabric.autocast():
    if has_unlabeled:
        if anchor_model is not None:
            anchor_image_embeds, anchor_masks, anchor_iou_predictions, anchor_res_masks = anchor_model(images_weak, prompts)
            anchor_model.image_embeddings = None
            anchor_model.vision_pos_enc = None
            anchor_model.high_res_feats = None
```

**③ 软锚点损失（无标注样本、伪标签门控之前）** — `DuetSAM/adaptation.py:292-313`

```python
for i, (pred_mask, soft_mask, anchor_mask, iou_prediction) in enumerate(
        zip(pred_masks, soft_masks, anchor_masks, iou_predictions)):
    if bool(has_gts[i]):
        continue
    unlabeled_count += 1
    unlabeled_indices.append(i)

    # Anchor soft-reference term: dense, stop-grad MSE between the student's
    # strong-view probability map and the frozen anchor's weak-view probability
    # map. Weak and strong views share the same geometry (strong = photometric
    # only), so no warping is required.
    if anchor_soft_weight > 0 and anchor_mask is not None:
        p_student = torch.sigmoid(pred_mask)
        p_anchor = torch.sigmoid(anchor_mask).detach()
        loss_anchor_soft += F.mse_loss(p_student, p_anchor, reduction="mean")

    if cfg.anchor_weight > 0:      # 旧 WeSAM anchor，本实验权重 0，不生效
        if anchor_mask is None:
            raise RuntimeError("Anchor loss requires an Anchor model.")
        loss_anchor += dice_loss(pred_mask, (anchor_mask > 0.).float())
    ...
```

**④ 归一化与总损失** — `DuetSAM/adaptation.py:350-352, 417-424`

```python
if unlabeled_count > 0:
    loss_anchor = loss_anchor / unlabeled_count
    loss_anchor_soft = loss_anchor_soft / unlabeled_count
...
loss_total = (unsup_ramp * cfg.teacher_weight * teacher_loss +
              unsup_ramp * cfg.anchor_weight * loss_anchor +
              unsup_ramp * anchor_soft_weight * loss_anchor_soft +
              unsup_ramp * cfg.contrast_weight * loss_contra +
              cfg.supervised_weight * loss_sup +
              supervised_iou_weight * loss_iou_sup)
```

**⑤ 旧 WeSAM anchor 的创建位置（本实验未启用）** — `DuetSAM/adaptation.py:671-672`

```python
needs_anchor = cfg.anchor_weight > 0 or cfg.contrast_weight > 0
anchor_model = None if fully_supervised or not needs_anchor else copy_model(model)
```

> 旧 anchor = **训练开始前**（LoRA 随机初始化状态）的副本，输出接近原版 SAM 的无提示预测；本方案改为**第 1 轮结束后**再快照。

**⑥ 适配器参数** — `experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py`

```python
cfg.teacher_weight = 0.1
cfg.anchor_weight = 0.0
cfg.anchor_soft_weight = args.anchor_soft_weight   # 新增，默认 0.0
cfg.anchor_snapshot_epoch = args.anchor_snapshot_epoch  # 新增，默认 1
cfg.contrast_weight = 0.0
cfg.supervised_weight = 1.0
cfg.unsupervised_rampup_epochs = 1
```

---

## 4. 实验设置：两组的唯一差别

| 项目 | 对照组（当前方法） | Anchor 组 |
|---|---|---|
| 代码 | 同一份 | 同一份 |
| 数据 / 标注 / 划分 | 相同 | 相同 |
| seed | 42 | 42 |
| epochs / batch / lr | 10 / 2 / 2e-4 | 10 / 2 / 2e-4 |
| `anchor_soft_weight` | **0.0** | **0.1** |
| `anchor_snapshot_epoch` | 1（不生效） | 1（第 2 轮起生效） |
| GPU | GPU0 | GPU1 |
| 对齐头 | 每次运行各自重训（seed 42） | 同左 |

> 两个已知的非严格单变量因素：
> 1. 两组跑在不同 GPU 上，cudnn 非确定性会带来细微差异（第 0/1 轮验证集 IoU 几乎相同：0.7198 vs 0.7198，0.7862 vs 0.7863，说明起点一致）；
> 2. 对齐头各自重训（同 seed、同数据），理论上一致，但无法逐位复现。

---

## 5. 实验结果

### 5.1 逐轮验证集（145 张，IFP 点提示）

| Epoch | 对照组 IoU | 对照组 F1 | Anchor 组 IoU | Anchor 组 F1 |
|---|---|---|---|---|
| 0（初始化） | 0.7198 | 0.8029 | 0.7198 | 0.8029 |
| 1 | 0.7862 | 0.8527 | 0.7863 | 0.8537 |
| 2 | 0.7924 | 0.8608 | 0.7923 | 0.8597 |
| 3 | **0.8150** | 0.8790 | 0.8010 | 0.8680 |
| 4 | 0.8099 | 0.8750 | 0.8145 | 0.8782 |
| 5 | 0.8218 | 0.8861 | **0.8172** | 0.8813 |
| 6 | **0.8240**（最佳） | 0.8860 | 0.8104 | 0.8771 |
| 7 | 0.8196 | 0.8837 | 0.8096 | 0.8751 |
| 8 | 0.8117 | 0.8775 | 0.8073 | 0.8739 |
| 9 | 0.8187 | 0.8818 | 0.8073 | 0.8737 |
| 10 | 0.8115 | 0.8759 | 0.8005 | 0.8670 |

- 分叉点：**第 3 轮**（0.8150 → 0.8010，−1.40pp）；第 4 轮锚点组短暂反超 0.46pp；第 5–10 轮持续落后 0.4–1.4pp。
- 最佳值：对照组 0.8240（第 6 轮） vs Anchor 0.8172（第 5 轮），**−0.68pp**。

### 5.2 测试集结果（best-student 权重，5 个冻结测试集）

| 测试集 | 对照 Dice | 对照 IoU | 对照 HD95 | Anchor Dice | Anchor IoU | Anchor HD95 | ΔDice |
|---|---|---|---|---|---|---|---|
| CVC-300 (60) | 90.53 | 84.08 | 6.68 | **91.32** | **84.87** | **5.13** | **+0.79** |
| CVC-ClinicDB (62) | **78.52** | **72.03** | **25.15** | 77.45 | 70.45 | 27.52 | −1.07 |
| CVC-ColonDB (380) | **76.27** | **69.22** | **26.59** | 75.57 | 68.39 | 27.48 | −0.70 |
| ETIS-LaribPolypDB (196) | 74.66 | 68.63 | **31.19** | **74.85** | **68.80** | 31.43 | +0.19 |
| Kvasir (100) | **87.46** | **80.98** | **24.13** | 86.62 | 79.95 | 25.38 | −0.84 |
| **均值** | **81.49** | **74.99** | **22.75** | 81.16 | 74.49 | 23.39 | **−0.33** |

ASD-224：对照 8.61 / Anchor 8.86（+0.25，变差）；空预测均为 0。

**可复现性参照**：11 月 v3 正式队列表（同设置、同 seed）为 CVC-300 90.11、ClinicDB 78.05、ColonDB 76.32、ETIS 73.60、Kvasir 87.05 —— 本次对照组重跑（90.53/78.52/76.27/74.66/87.46）与之一致，差异在 ±1pp 内，说明本次对照是可信基线。

### 5.3 训练耗时

| 组 | 对齐头 | 主训练 | 合计 |
|---|---|---|---|
| 对照 | 116 s | 4305 s（≈72 min） | ≈74 min |
| Anchor | 115 s | 5307 s（≈88 min） | ≈90 min |

Anchor 组多一次 anchor 前向（no_grad），主训练慢约 **+23%**。

### 5.4 Anchor 损失量级（训练稳定性）

每轮末尾的 batch 平均（概率空间 MSE，λ 未乘）：

| Epoch | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| L_anchor | 0.0086 | 0.0069 | 0.0077 | 0.0094 | 0.0082 | 0.0083 | 0.0103 | 0.0076 | 0.0101 |

- 加权后贡献 λ·L ≈ **0.0007–0.0010**；同期教师项 λ_u·L_teacher ≈ 0.005–0.009，监督项 L_sup ≈ 0.02–0.15。
- 该值**没有随训练下降**，说明学生持续偏离锚点（学生变强，锚点不动，属预期现象）。

### 5.5 伪标签统计（每轮末尾平均）

| 项目 | 对照组 | Anchor |
|---|---|---|
| 无标注样本/ batch | 0.54–0.65 | 0.54–0.65 |
| 有效伪标签/ batch | 0.40→0.64 | 0.40→0.64 |
| 一致性门控拒绝数 | **0** | **0**（`min_student_teacher_iou=0.0`，门控实际未启用） |

> 注意：对照组与 Anchor 组的伪标签通过率完全一致，说明差异不是伪标签数量造成的。

---

## 6. 观察到的事实（不含解释）

1. 第 1、2 轮两组几乎重合；**第 3 轮 Anchor 组落后 1.40pp**，第 4 轮短暂反超 0.46pp，第 5 轮之后重新落后，最佳轮（第 5 轮 0.8172）仍低于对照组最佳（第 6 轮 0.8240）。
2. Anchor 项带来 **+0.79 / +0.19**（最容易的两个域）与 **−0.70 ~ −1.07**（其余三个域）。
3. **边界指标整体变差**：HD95 均值 +0.64，ASD 均值 +0.25；唯一显著改善的是 CVC-300（HD95 6.68→5.13）。
4. Anchor 损失量级小（0.007–0.010），加权后约为教师项的 1/8–1/10，但验证集在第 3 轮就出现 1.4pp 分叉。
5. 锚点自身能力：第 1 轮末 IoU 0.7862（对照组同轮 0.7862），最终最佳 0.8240 → **锚点比最终学生弱约 3.8 个 IoU 点**。
6. 伪标签通过率两组相同；空预测均为 0。
7. 训练稳定性正常：无 NaN、无 OOM，损失单调合理。

---

## 7. 可检验的原因假设（供专家判断，未验证）

> 以下为假设，不是结论。

- **H1 锚点天花板**：锚点（第 1 轮）明显弱于最终学生（0.786 vs 0.824），MSE 约束相当于持续施加「回到早期解」的力；越到后期拉扯越强。
- **H2 背景主导**：MSE 对全图逐像素平均，息肉/病灶面积占比很小，损失主要由背景概率差决定；这可能压制学生的背景置信度、削弱前景对比，从而解释「边界变差 + 小目标变弱」。
- **H3 软目标过平滑**：软概率目标限制了输出锐度，与 HD95/ASD 变差方向一致。
- **H4 λ_a 相对梯度偏大**：虽然加权损失数值小，但 MSE 对 logit 的梯度 ≈ 2(p_S−p_A)·p(1−p)，在 p≈0.5 附近梯度不小；λ=0.1 可能仍偏强。
- **H5 只在锚点可信的域有效**：CVC-300（同源、简单）锚点预测可靠 → 正收益；ClinicDB/ColonDB/Kvasir 中锚点早期误差大 → 负收益。与「增益与锚点可信度相关」的解释一致。
- **H6 与 EMA 教师耦合**：学生被拉向锚点 → 教师跟随学生 → 整个系统向早期状态回退，等效于缩短了有效半监督训练。
- **H7 冻结 mask decoder 放大影响**：只训练 LoRA 时模型适配能力有限，输出空间约束的相对作用更强。
- **H8 非严格单变量**：不同 GPU + 各自重训对齐头，可能引入额外方差（但第 0/1 轮几乎一致，影响应有限）。

---

## 8. 复现方式

```bash
# 环境
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
ROOT=/datanas01/nas01/Student-home/2024U/YBC
DATA=$ROOT/experiments/semi_supervised/benchmark/data_v3
OUT=$ROOT/experiments/semi_supervised/benchmark/anchor_pilot_20261210

# 对照组
$PY -u $ROOT/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py \
  --group Polyp --budget 1 --seed 42 --data_root $DATA \
  --out $OUT/control/Polyp_1pct/seed42 --gpu 0 --labeled_num 13 --epochs 10 \
  --anchor_soft_weight 0.0

# Anchor 组
$PY -u $ROOT/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py \
  --group Polyp --budget 1 --seed 42 --data_root $DATA \
  --out $OUT/anchor/Polyp_1pct/seed42 --gpu 1 --labeled_num 13 --epochs 10 \
  --anchor_soft_weight 0.1 --anchor_snapshot_epoch 1

# 测试集评测（两组各一次）
$PY -u $ROOT/experiments/semi_supervised/benchmark/sam_baselines_data/eval_baselines.py \
  --method duetsam --group Polyp --budget 1 \
  --run_dir $OUT/<group>/Polyp_1pct/seed42 \
  --out    $OUT/<group>/Polyp_1pct/seed42/eval_attempt_1 \
  --test_manifest $DATA/manifests/Polyp_test_sets.json
```

---

## 9. 关键文件与路径

| 内容 | 路径 |
|---|---|
| 训练主循环（含 anchor 改动） | `DuetSAM/adaptation.py`（L94-137 快照、L203-212 前向、L292-313 损失、L417-424 总损失） |
| 模型封装 | `DuetSAM/model.py`（`forward/encode/decode`，L86-200） |
| 弱/强增强 | `DuetSAM/datasets/augmentation.py`（L11-26） |
| 弱→强合成 | `DuetSAM/datasets/tools.py`（`soft_transform`，L113-124） |
| 伪标签迭代生成 | `DuetSAM/ifp_alignment/prompt_generator.py`（`iterative_teacher_pseudo_labels`，L143-280） |
| 损失函数 | `DuetSAM/losses.py`（Focal / Dice / Contra） |
| 适配器（数据/配置/训练/导出） | `experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py` |
| 对照运行 | `.../benchmark/anchor_pilot_20261210/control/Polyp_1pct/seed42/`（`run.log`、`effective_config.json`、`eval_attempt_1/summary.json`） |
| Anchor 运行 | `.../benchmark/anchor_pilot_20261210/anchor/Polyp_1pct/seed42/`（同上） |
| 11 月正式结果（参照） | `.../benchmark/results_v3_1pct_20261109/runs/duetsam/Polyp_1pct/seed42/` |

---

## 10. 附录 A：当前方法其余核心代码（未改动部分）

### A.1 提示点生成与教师/学生前向 — `adaptation.py:141-230`

```python
images_weak, images_strong, bboxes, gt_masks, has_gts = data
...
prompts = (prompt_generator(images_weak, gt_masks)
           if getattr(prompt_generator, "requires_gt_masks", False)
           else prompt_generator(images_weak))
prompts = apply_prompt_policy(prompts, cfg.prompt_generator, images_weak.shape[-2:], training=True)

has_unlabeled = any(not bool(has_gt) for has_gt in has_gts)
with torch.inference_mode(), fabric.autocast():
    if has_unlabeled:
        ...
        if prompt_generator is not None and cfg.prompt_generator.iterative_pseudo.enabled:
            (_soft_image_embeds, soft_masks, _soft_iou_predictions, _soft_res_masks) = \
                prompt_generator.iterative_teacher_pseudo_labels(
                    teacher_model, images_weak,
                    max_iters=1, teacher_iou_threshold=0.8,
                    min_new_pixels=32, min_new_area_ratio=0.001,
                    max_mask_area_ratio=0.6, min_overlap_ratio=0.7,
                    max_new_area_ratio=0.4)
        else:
            _, soft_masks, _, _ = teacher_model(images_weak, prompts)
        teacher_model.image_embeddings = None
        teacher_model.vision_pos_enc = None
        teacher_model.high_res_feats = None

# 学生（强增强）
pred_image_embeds, pred_masks, iou_predictions, pred_res_masks = model(images_strong, prompts)
```

### A.2 监督损失与教师损失 — `adaptation.py:324-390`

```python
for i, (pred_mask_i, gt_mask_item, has_gt) in enumerate(zip(pred_masks, gt_masks, has_gts)):
    if not bool(has_gt):
        continue
    gt_combined = (gt_mask_item.sum(dim=0) > 0).float() if gt_mask_item.dim() == 3 and gt_mask_item.shape[0] > 1 \
                  else gt_mask_item.squeeze(0).float()
    loss_sup += focal_loss(pred_mask_i, gt_combined) + dice_loss(pred_mask_i, gt_combined)

# 伪标签损失（仅通过质量门控的样本）
soft_mask = (soft_mask > 0.).float()
if soft_mask.sum().item() == 0:
    continue
loss_focal += focal_loss(pred_mask, soft_mask)
loss_dice  += dice_loss(pred_mask, soft_mask)
loss_iou   += F.mse_loss(iou_prediction, calc_iou(pred_mask, soft_mask), reduction='sum')

teacher_loss = loss_focal + loss_dice + 0.1 * loss_iou
```

### A.3 损失定义 — `losses.py:13-47`

```python
class FocalLoss(nn.Module):
    def forward(self, inputs, targets, alpha=0.8, gamma=2, smooth=1):
        inputs = torch.clamp(F.sigmoid(inputs), 0, 1).view(-1)
        targets = targets.view(-1)
        BCE = F.binary_cross_entropy(inputs, targets, reduction='mean')
        BCE_EXP = torch.exp(-BCE)
        return alpha * (1 - BCE_EXP) ** gamma * BCE

class DiceLoss(nn.Module):
    def forward(self, inputs, targets, smooth=1):
        inputs = torch.clamp(F.sigmoid(inputs), 0, 1).view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        return 1 - (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
```

### A.4 旧 WeSAM Anchor 的损失（本实验权重 0）— `adaptation.py:312-318, 330-345`

```python
if cfg.anchor_weight > 0:
    if anchor_mask is None:
        raise RuntimeError("Anchor loss requires an Anchor model.")
    loss_anchor += dice_loss(pred_mask, (anchor_mask > 0.).float())   # 二值化掩膜 + Dice

if cfg.contrast_weight > 0 and len(unlabeled_indices) >= 2:
    loss_contra = contra_loss(
        pred_image_embeds.index_select(0, indices),
        anchor_image_embeds.index_select(0, indices),
        torch.cat([pred_res_masks[i] for i in unlabeled_indices], dim=0),
        torch.cat([anchor_res_masks[i] for i in unlabeled_indices], dim=0).detach())
```

### A.5 模型封装 — `model.py:86-121`

```python
def forward(self, images, prompts=None, prompt_mode=None):
    _, _, H, W = images.shape
    image_embeddings = self.encode(images)
    pred_masks, ious, res_masks = self.decode((H, W), prompts, prompt_mode=prompt_mode)
    return image_embeddings, pred_masks, ious, res_masks
```

### A.6 深度拷贝 — `utils/tools.py:60-63`

```python
def copy_model(model: torch.nn.Module):
    new_model = copy.deepcopy(model)
    freeze(new_model)
    return new_model
```

### A.7 弱/强增强 — `datasets/augmentation.py:11-26`

```python
weak_transforms = A.Compose([A.HorizontalFlip(), A.VerticalFlip()])
strong_transforms = A.Compose([A.Posterize(), A.Equalize(), A.Sharpen(), A.Solarize(),
                               A.RandomBrightnessContrast(), A.RandomShadow()])
```

```python
# datasets/tools.py:113-124
def soft_transform(image, bboxes, masks, categories):
    weak = weak_transforms(image=image, bboxes=bboxes, masks=masks, category_ids=categories)
    image_weak = weak["image"]
    image_strong = strong_transforms(image=image_weak)["image"]   # 仅光度
    return image_weak, weak["bboxes"], weak["masks"], image_strong
```

---

## 11. 附录 B：适配器完整配置（Anchor 组）

```json
{
  "group": "Polyp", "budget": 1, "seed": 42, "labeled_num": 13,
  "train_count": 1305, "val_count": 145,
  "epochs": 10, "batch_size": 2, "val_batch_size": 2, "num_workers": 2,
  "lr": 0.0002, "warmup_steps": 100,
  "prompt_backend": "ifp",
  "alignment_epochs": 1,
  "anchor_soft_weight": 0.1, "anchor_snapshot_epoch": 1,
  "alignment_seconds": 115.25, "train_seconds": 5307.39,
  "checkpoint_bytes": 903562448
}
```

对照组同文件仅 `anchor_soft_weight = 0.0`、`train_seconds = 4304.56`。

---

## 12. 建议专家重点回答的问题

1. 在「锚点比最终学生弱 3.8pp」的前提下，λ_a=0.1 的概率 MSE 是否必然导致负收益？是否存在理论上限（ema/延迟刷新/λ 衰减）可使其变正？
2. 全图 MSE 是否应改为「只在前景附近 / 用 anchor 熵加权 / 用 BCE」？背景主导是否是边界指标变差的主因？
3. 该方案与 WeSAM（CVPR 2024）anchor network 正则的本质差异是否足够？审稿/专利层面是否算新贡献？
4. 若要在 10% 标注预算下重试，应如何设置 λ_a 与快照时机，才能让「锚点足够强且足够独立」同时成立？
5. 现有证据（第 3 轮分叉、损失量级、仅简单域增益）是否足以判定该路线在当前 1% / 10 epoch 设置下不可行，而不必再调参？
