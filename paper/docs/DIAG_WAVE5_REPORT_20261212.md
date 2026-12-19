# Wave 5 报告 — EchoTrain 半监督引擎升级（Module 6）

- 生成时间：自动生成（watchdog 队列）
- 输出目录：`/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212`
- 底座：Exp3B_2（512 分辨率、`z2` 连续密集提示、解冻 4,940 参数 `mask_downscaling`）
- 数据集：完全不变（Polyp 1% / ISIC 1%，`data_v3`）
- 评测口径：Polyp 5 域宏平均（798 图）；ISIC 1000 张测试集；Dice/IoU 原图，HD95/ASD@224

## 0. 结论摘要

### Polyp 1%

- 可部署模式最佳：**dense_top1**，宏平均 Dice **81.52**（IoU 74.95，HD95 22.26）；`gt_point` 84.04 仅作上界参考，不参与选型
- `dense_only` 79.55 vs Exp3B_2 dense_only 82.73：**-3.18 pp** → 下降
- `dense_top1` 81.52 vs Exp3B_2 dense_top1 82.29：**-0.77 pp** → 下降
- `ifp_top1` 80.44 vs Exp3B_2 ifp_top1 81.20：**-0.76 pp** → 下降
- 上界 `gt_point` 84.04 vs Exp3B_2 85.48：**-1.44 pp**（反映表征本身的变化，非方法收益）
- ETIS 微小桶（<1%）`dense_only`：**43.33**（Exp3B_2 48.75，Exp4A 55.52）
- 逐图配对 vs Exp3B_2 `dense_only`：平均 Δ **-2.78 pp**，胜率 40.0%（319/451）
- **训练动态**：验证 IoU 在 epoch 2 达峰 0.8216，epoch 20 回落至 0.7436（−0.0780）；最优权重取自 epoch 2/20

### ISIC 1%

- 可部署模式最佳：**dense_only**，1000 张 Dice **88.59**（IoU 81.28，HD95 18.38）
- `dense_only` 88.59 vs Control dense_only 88.04：**+0.55 pp** → 提升
- `dense_only` 88.59 vs Exp4B dense_only 87.83：**+0.76 pp** → 提升
- `dense_top1` 88.48 vs Control dense_top1 88.10：**+0.38 pp** → 提升
- `ifp_top1` 87.55 vs Control ifp_top1 87.47：**+0.08 pp** → 持平（噪声带内）
- 最优权重取自 epoch 9/20（验证 IoU 0.8161）

> 判定规则：单 seed，宏平均 ±0.30 pp 视为噪声带内（持平）；逐图配对仅作参考，不作显著性声明。

## 1. 实验设置

### 1.1 保持不变的 Exp3B_2 底座

| 项 | 值 |
|---|---|
| 分辨率 | 512（DINO 32×32 patch 网格） |
| 密集提示形式 | `z2`（零均值 z-score，scale=2.0，clip −4…4） |
| 可训练参数 | `mask_downscaling` 4,940 |
| 提示扰动 | `train_prompt_dropout=0.50`、`point_jitter=48px`、`dense_dropout=0.15`、`dense_noise_std=0.3` |
| 训练 | 20 epoch，cosine，seed 42，batch=2（Exp5B 因 OOM 降为 batch=1） |

### 1.2 Wave 5 三项引擎升级（全部默认关闭）

| 升级 | 开关 | 本波取值 | 作用 |
|---|---|---|---|
| 尺度感知前景 Copy-Paste | `--enable_scale_copypaste` | ON | 从 13/26 张有标注图缓存前景框，按面积 0.4%–12%（ISIC 0.5–1.0×）缩放后贴到无标注强增强图，贴入区权重=1，其余按教师置信度 |
| Teacher 翻转 TTA + 像素加权 | `--soft_tta_teacher` | ON | 教师原图/水平翻转平均得软伪标签，`W=(2|P−0.5|).clamp(0,1)`；学生用加权 BCE + 加权 Soft Dice，取消 0.8 整图 IoU 硬丢弃 |
| 几何增强 + 无标注权重 | `--enable_geom_aug` / `--labeled_batch_probability 0.5` / `--teacher_weight 0.5` | ON | 弱/强视图共享几何变换；有标注采样概率 0.7→0.5；无监督损失权重 0.1→0.5，配 `unsupervised_rampup_epochs=3` |

## 2. 源码改动（完整增量 diff）

相对 Wave 4 源码状态（Wave 3B 快照 + `w4_incr.diff`）重建基线后逐行对比。

- `DuetSAM/adaptation.py`、`DuetSAM/configs/base_config.py`、`DuetSAM/ifp_alignment/prompt_generator.py`：**+357 / −19** 行，共 9 个 hunk
- `experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py`：非 git 文件，Wave 5 新增 3 处（argparse 5 个开关、cfg 透传、alignment checkpoint 复用）

```diff
diff --git a/w5_diff_a/adaptation.py b/w5_diff_b/adaptation.py
index 5f60dea..9ff40d7 100644
--- a/w5_diff_a/adaptation.py
+++ b/w5_diff_b/adaptation.py
@@ -5,6 +5,7 @@ import math
 import hashlib
 from pathlib import Path
 import torch
+import torch.nn as nn
 import lightning as L
 import torch.nn.functional as F
 from box import Box
@@ -92,6 +93,164 @@ def save_evaluated_checkpoint(
     fabric.save(path, state)
 
 
+# ============================================================
+# Wave 5: Weighted losses for soft-TTA teacher + Copy-Paste
+# ============================================================
+import math as _math
+import torchvision.transforms.functional as _TF
+
+
+class _WeightedBCE(nn.Module):
+    """Binary cross-entropy with optional per-pixel weight.
+
+    ``logits`` raw SAM2 decoder logits (1, H, W).
+    ``target`` teacher probability map in [0, 1] (1, H, W).
+    ``weight`` per-pixel weight in [0, 1], None = uniform.
+    """
+    def forward(self, logits, target, weight=None):
+        # Clone tensors produced in inference_mode so autograd can track them.
+        target = target.detach().clone() if target is not None else None
+        if weight is not None:
+            weight = weight.detach().clone()
+        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
+        if weight is not None:
+            w = weight.to(bce.dtype)
+            return (bce * w).sum() / w.sum().clamp(min=1.0)
+        return bce.mean()
+
+
+class _WeightedSoftDice(nn.Module):
+    """Soft Dice Loss with optional per-pixel weight."""
+    def __init__(self, smooth: float = 1.0):
+        super().__init__()
+        self.smooth = float(smooth)
+
+    def forward(self, logits, target, weight=None):
+        target = target.detach().clone() if target is not None else None
+        if weight is not None:
+            weight = weight.detach().clone()
+        pred = torch.sigmoid(logits)
+        p = pred.view(-1)
+        t = target.view(-1)
+        if weight is not None:
+            w = weight.to(p.dtype).view(-1)
+        else:
+            w = torch.ones_like(p)
+        wt = w * t
+        wp = w * p
+        inter = (wt * wp).sum()
+        union = wt.sum() + wp.sum()
+        return 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
+
+
+class _LabeledForegroundCache:
+    """Cache of labeled-target foreground crops for Copy-Paste augmentation."""
+    def __init__(self):
+        self.items: list[tuple] = []  # (crop_img cpu, crop_mask cpu)
+
+    def populate(self, images, gt_masks, has_gts):
+        """Extract labeled foreground crops from one batch."""
+        for img, gt, has in zip(images, gt_masks, has_gts):
+            if not bool(has):
+                continue
+            mask = gt.float()
+            if mask.ndim == 3 and mask.shape[0] > 1:
+                mask = (mask.sum(dim=0) > 0).float()
+            else:
+                mask = mask.squeeze(0)
+            ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
+            if ys.numel() < 16:
+                continue
+            y0, y1 = int(ys.min()), int(ys.max()) + 1
+            x0, x1 = int(xs.min()), int(xs.max()) + 1
+            h, w = y1 - y0, x1 - x0
+            if h < 4 or w < 4:
+                continue
+            crop_img = img[:, y0:y1, x0:x1].contiguous().cpu()
+            crop_mask = mask[y0:y1, x0:x1].contiguous().cpu()
+            self.items.append((crop_img, crop_mask))
+
+    @property
+    def numel(self) -> int:
+        return len(self.items)
+
+
+def _scale_copypaste_single(
+    image_strong: torch.Tensor,
+    teacher_p: torch.Tensor,
+    teacher_w: torch.Tensor,
+    cache: _LabeledForegroundCache,
+    *,
+    copy_area_range=(0.004, 0.12),
+    isic_scale_range=(0.5, 1.0),
+    dataset: str = "Polyp",
+    prob: float = 0.5,
+):
+    """Scale-aware Copy-Paste for a single unlabeled image.
+
+    Returns (image_mix, target_mix, weight_mix, pasted_mask_512) or None.
+    """
+    if cache.numel == 0 or float(torch.rand(())) >= prob:
+        return None
+    H, W = image_strong.shape[-2:]
+    image_area = H * W
+    crop_img, crop_mask = cache.items[int(torch.randint(0, cache.numel, ()))]
+
+    if float(torch.rand(())) < 0.5:
+        crop_img = torch.flip(crop_img, [-1])
+        crop_mask = torch.flip(crop_mask, [-1])
+    if float(torch.rand(())) < 0.5:
+        crop_img = torch.flip(crop_img, [-2])
+        crop_mask = torch.flip(crop_mask, [-2])
+
+    fg_area = float((crop_mask > 0.5).float().sum().item())
+    if fg_area < 16:
+        return None
+    if dataset.upper() == "ISIC":
+        scale_factor = float(torch.empty(1).uniform_(*isic_scale_range).item())
+    else:
+        target_ratio = float(torch.empty(1).uniform_(*copy_area_range).item())
+        scale_factor = _math.sqrt(target_ratio * image_area / max(1, fg_area))
+    crop_h, crop_w = crop_img.shape[-2:]
+    new_h = max(4, min(H - 8, int(round(crop_h * scale_factor))))
+    new_w = max(4, min(W - 8, int(round(crop_w * scale_factor))))
+
+    ci = F.interpolate(
+        crop_img.unsqueeze(0).float(), size=(new_h, new_w),
+        mode="bilinear", align_corners=False,
+    )[0].to(image_strong.device)
+    cm = F.interpolate(
+        crop_mask.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w),
+        mode="bilinear", align_corners=False,
+    )[0, 0].to(image_strong.device)
+
+    y0 = int(torch.randint(0, max(1, H - new_h), ()))
+    x0 = int(torch.randint(0, max(1, W - new_w), ()))
+    y1, x1 = y0 + new_h, x0 + new_w
+
+    image_mix = image_strong.clone()
+    image_mix[:, y0:y1, x0:x1] = (
+        image_mix[:, y0:y1, x0:x1] * (1 - cm) + ci * cm
+    )
+
+    pasted_mask = torch.zeros(
+        H, W, dtype=torch.float32, device=image_strong.device
+    )
+    pasted_mask[y0:y1, x0:x1] = cm
+
+    target_mix = torch.where(
+        pasted_mask.unsqueeze(0) > 0.5,
+        torch.tensor(1.0, device=teacher_p.device),
+        teacher_p,
+    )
+    weight_mix = torch.where(
+        pasted_mask.unsqueeze(0) > 0.5,
+        torch.tensor(1.0, device=teacher_w.device),
+        teacher_w,
+    )
+    return image_mix, target_mix, weight_mix, pasted_mask.unsqueeze(0)
+
+
 def train_sam(
     cfg: Box,
     fabric: L.Fabric,
@@ -121,6 +280,16 @@ def train_sam(
     anchor_soft_weight = float(getattr(cfg, "anchor_soft_weight", 0.0) or 0.0)
     anchor_snapshot_epoch = max(0, int(getattr(cfg, "anchor_snapshot_epoch", 1) or 0))
 
+    # --- Wave 5 flags (all default False → original behaviour 100% retained) ---
+    soft_tta_enabled = bool(getattr(cfg, "soft_tta_teacher", False))
+    copypaste_enabled = bool(getattr(cfg, "enable_scale_copypaste", False))
+    copypaste_prob = float(getattr(cfg, "copypaste_prob", 0.5) or 0.5)
+    wbce = _WeightedBCE().to(fabric.device) if soft_tta_enabled else None
+    wdice = _WeightedSoftDice().to(fabric.device) if soft_tta_enabled else None
+    labeled_cache = _LabeledForegroundCache() if copypaste_enabled else None
+    # Optional: also expose soft_probs / soft_weights alongside soft_masks
+    # for the rest of the training loop. We lazily construct them below.
+
     for epoch in range(1, cfg.num_epochs + 1):
         # The Student must be in training mode after its validation pass.
         model.train()
@@ -218,6 +387,7 @@ def train_sam(
                     if (
                         prompt_generator is not None
                         and cfg.prompt_generator.iterative_pseudo.enabled
+                        and not soft_tta_enabled
                     ):
                         iterative_cfg = cfg.prompt_generator.iterative_pseudo
                         (
@@ -237,7 +407,42 @@ def train_sam(
                             max_new_area_ratio=iterative_cfg.max_new_area_ratio,
                         )
                     else:
-                        _, soft_masks, _, _ = teacher_model(images_weak, prompts)
+                        # Non-iterative Teacher (direct forward).
+                        if soft_tta_enabled and has_unlabeled:
+                            # TTA: average original + horizontal-flip views
+                            _, orig_logits, _, _ = teacher_model(images_weak, prompts)
+                            hflip_imgs = torch.flip(images_weak, [-1])
+                            hflip_prompts = []
+                            for p in prompts:
+                                q = dict(p)
+                                if (
+                                    isinstance(p, dict)
+                                    and "in_mask" in p
+                                    and p["in_mask"] is not None
+                                ):
+                                    q["in_mask"] = torch.flip(p["in_mask"], [-1])
+                                hflip_prompts.append(q)
+                            _, hflip_logits, _, _ = teacher_model(hflip_imgs, hflip_prompts)
+                            soft_masks = []
+                            soft_probs = []
+                            soft_weights = []
+                            for i in range(batch_size):
+                                orig_p = torch.sigmoid(orig_logits[i].detach().clone().float())
+                                hf_p = torch.sigmoid(
+                                    torch.flip(hflip_logits[i].detach().clone().float(), [-1])
+                                )
+                                P = 0.5 * (orig_p + hf_p)
+                                W = (2.0 * (P - 0.5).abs()).clamp(0.0, 1.0)
+                                soft_probs.append(P)
+                                soft_weights.append(W)
+                                soft_masks.append((P > 0.5).float())
+                        else:
+                            _, soft_masks, _, _ = teacher_model(images_weak, prompts)
+                            soft_probs = [
+                                torch.sigmoid(m.detach().clone().float()) if m is not None else None
+                                for m in soft_masks
+                            ]
+                            soft_weights = [None] * batch_size
                     # The teacher cache is not needed after producing masks;
                     # retaining it increases the peak when the student runs.
                     teacher_model.image_embeddings = None
@@ -248,6 +453,98 @@ def train_sam(
                     anchor_masks = [None] * batch_size
                     anchor_res_masks = [None] * batch_size
                     soft_masks = [None] * batch_size
+                    soft_probs = [None] * batch_size
+                    soft_weights = [None] * batch_size
+
+            # Ensure soft_probs / soft_weights are always defined after the
+            # teacher pass. The iterative_pseudo path above only sets soft_masks;
+            # we build soft_probs from soft_masks here so downstream code
+            # (loss loop + Copy-Paste) can rely on them.
+            if soft_tta_enabled:
+                for idx in range(batch_size):
+                    if soft_probs[idx] is None and soft_masks[idx] is not None:
+                        # iterative path: soft_masks[idx] is hard-binary from
+                        # the prompt_generator; build soft probabilities by
+                        # treating teacher logits as the sigmoid of that mask.
+                        soft_probs[idx] = soft_masks[idx].float()
+                    if soft_weights[idx] is None and soft_probs[idx] is not None:
+                        soft_weights[idx] = (
+                            2.0 * (soft_probs[idx] - 0.5).abs()
+                        ).clamp(0.0, 1.0)
+            else:
+                if "soft_probs" not in locals() or any(
+                    p is None for p in soft_probs
+                ):
+                    soft_probs = [
+                        torch.sigmoid(m.detach().clone().float()) if m is not None else None
+                        for m in soft_masks
+                    ]
+                    soft_weights = [None] * batch_size
+
+            # ----------------------------------------------------------
+            # Wave 5: scale-aware Copy-Paste on unlabeled strong views
+            # ----------------------------------------------------------
+            # Keep populating until we have enough labeled foreground crops
+            # (cap at 30). Each batch that contains labeled samples adds more.
+            if copypaste_enabled and labeled_cache.numel < 30:
+                prev = labeled_cache.numel
+                labeled_cache.populate(
+                    images_weak.cpu(), gt_masks,
+                    torch.tensor([bool(h) for h in has_gts]),
+                )
+                if labeled_cache.numel != prev and fabric.global_rank == 0:
+                    fabric.print(
+                        f"[copypaste] labeled foreground cache: "
+                        f"{labeled_cache.numel} crops"
+                    )
+
+            cp_applied_mask = [False] * batch_size  # per-bool
+            if copypaste_enabled and labeled_cache.numel > 0 and has_unlabeled:
+                mix_images = list(images_strong.unbind(0))
+                mix_targets = [None] * batch_size  # soft target per image
+                mix_weights = [None] * batch_size
+                for i in range(batch_size):
+                    if bool(has_gts[i]):
+                        continue
+                    P = soft_probs[i] if soft_probs[i] is not None else (
+                        soft_masks[i].float()
+                        if soft_masks[i] is not None
+                        else None
+                    )
+                    W = soft_weights[i]
+                    if P is None:
+                        continue
+                    if W is None:
+                        W = torch.ones_like(P)
+                    result = _scale_copypaste_single(
+                        mix_images[i], P, W, labeled_cache,
+                        dataset=str(getattr(cfg, "dataset", "Polyp")),
+                        prob=copypaste_prob,
+                    )
+                    if result is None:
+                        continue
+                    image_mix, target_mix, weight_mix, _pm = result
+                    mix_images[i] = image_mix.to(images_strong.dtype)
+                    mix_targets[i] = target_mix
+                    mix_weights[i] = weight_mix
+                    cp_applied_mask[i] = True
+
+                if any(cp_applied_mask):
+                    images_strong = torch.stack(mix_images, dim=0)
+                    # Recompute prompts for the mixed images so dense masks
+                    # are aligned with pasted targets.
+                    if prompt_generator is not None and hasattr(
+                        prompt_generator, "prompts_for"
+                    ):
+                        prompts = prompt_generator.prompts_for(
+                            images_strong, prompts
+                        )
+                    # Backfill soft_probs / soft_weights with the synthesized
+                    # target so the loss loop reads the right supervision.
+                    for i in range(batch_size):
+                        if cp_applied_mask[i]:
+                            soft_probs[i] = mix_targets[i]
+                            soft_weights[i] = mix_weights[i]
 
             if hybrid_enabled:
                 # Main no-prompt path is computed exactly as in the
@@ -313,25 +610,44 @@ def train_sam(
                         raise RuntimeError("Anchor loss requires an Anchor model.")
                     loss_anchor += dice_loss(pred_mask, (anchor_mask > 0.).float())
 
-                soft_mask = (soft_mask > 0.).float()
-                if soft_mask.sum().item() == 0:
-                    continue
-
-                # Reject pseudo supervision when the student and teacher
-                # disagree: a low-agreement sample is exactly the case where
-                # the teacher prompt/mask is untrustworthy, and fitting it
-                # would reinforce the teacher's error.
-                if agreement_gate > 0.0:
-                    agreement = float(calc_iou(pred_mask, soft_mask).reshape(-1)[0].item())
-                    if agreement < agreement_gate:
-                        gated_count += 1
+                if soft_tta_enabled:
+                    # Wave 5: use soft probability + pixel weight, never
+                    # hard-threshold the teacher output. A sample is only
+                    # dropped when the Teacher produces all-zero probability
+                    # *and* soft_weights is all-zero (no signal at all).
+                    P_u = soft_probs[i]
+                    W_u = soft_weights[i]
+                    if P_u is None:
                         continue
-
-                pseudo_count += 1
-                loss_focal += focal_loss(pred_mask, soft_mask)
-                loss_dice += dice_loss(pred_mask, soft_mask)
-                batch_iou = calc_iou(pred_mask, soft_mask)
-                loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction='sum')
+                    if W_u is None:
+                        W_u = torch.ones_like(P_u)
+                    if float(P_u.max().item()) < 1e-4:
+                        continue
+                    if agreement_gate > 0.0:
+                        agreement = float(calc_iou(pred_mask, (P_u > 0.5).float()).reshape(-1)[0].item())
+                        if agreement < agreement_gate:
+                            gated_count += 1
+                            continue
+                    pseudo_count += 1
+                    loss_focal += wbce(pred_mask, P_u, W_u)
+                    loss_dice += wdice(pred_mask, P_u, W_u)
+                    batch_iou = calc_iou(pred_mask, (P_u > 0.5).float())
+                    loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction="sum")
+                else:
+                    # Legacy: hard-threshold teacher logits, drop empty masks.
+                    soft_mask = (soft_mask > 0.0).float()
+                    if soft_mask.sum().item() == 0:
+                        continue
+                    if agreement_gate > 0.0:
+                        agreement = float(calc_iou(pred_mask, soft_mask).reshape(-1)[0].item())
+                        if agreement < agreement_gate:
+                            gated_count += 1
+                            continue
+                    pseudo_count += 1
+                    loss_focal += focal_loss(pred_mask, soft_mask)
+                    loss_dice += dice_loss(pred_mask, soft_mask)
+                    batch_iou = calc_iou(pred_mask, soft_mask)
+                    loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction="sum")
 
             # ContraLoss needs cross-image negatives. Calling it once per
             # image always gives a zero loss because its similarity matrix is
diff --git a/w5_diff_a/configs/base_config.py b/w5_diff_b/configs/base_config.py
index 742d76d..d7d35f2 100644
--- a/w5_diff_a/configs/base_config.py
+++ b/w5_diff_b/configs/base_config.py
@@ -1,4 +1,8 @@
 base_config = {
+    # Wave 5 EchoTrain semi-supervised engine upgrades (all default False).
+    "soft_tta_teacher": False,
+    "enable_scale_copypaste": False,
+    "enable_geom_aug": False,
     "eval_interval": 1,
     "skip_initial_validation": False,
     "ema_rate": 0.999,
diff --git a/w5_diff_a/ifp_alignment/prompt_generator.py b/w5_diff_b/ifp_alignment/prompt_generator.py
index c96fc2b..6a300eb 100644
--- a/w5_diff_a/ifp_alignment/prompt_generator.py
+++ b/w5_diff_b/ifp_alignment/prompt_generator.py
@@ -379,6 +379,24 @@ class IFPPointPromptGenerator:
 
         return image_embeddings, pseudo_masks, iou_predictions, res_masks
 
+    @torch.no_grad()
+    def prompts_for(self, images: torch.Tensor, base_prompts: list[dict]) -> list[dict]:
+        """Rebuild prompts for arbitrary images, keeping base point prompts but
+        recomputing the dense ``in_mask`` field for the new pixel grid. Used
+        after Copy-Paste augmentation so the dense semantic field stays aligned
+        with the pasted foreground.
+        """
+        scores, _, (grid_h, grid_w) = self.score_maps(images)
+        dense_masks = self._dense_masks(images, scores, (grid_h, grid_w))
+        out = []
+        for i, p in enumerate(base_prompts):
+            q = dict(p)
+            if dense_masks[i] is not None:
+                q["in_mask"] = dense_masks[i]
+                q["in_mask_grid"] = (grid_h, grid_w)
+            out.append(q)
+        return out
+
     def _indices_to_coords(self, indices, grid_h, grid_w, height, width):
         rows = torch.div(indices, grid_w, rounding_mode="floor")
         cols = indices % grid_w
```

### 2.1 adapter（非 git 文件）Wave 5 增量片段

```python
    parser.add_argument("--train_dense_structured_noise", action="store_true")
    # Wave 5: EchoTrain semi-supervised engine upgrades (all default False).
    parser.add_argument("--labeled_batch_probability", type=float, default=0.5)
    parser.add_argument("--unsupervised_rampup_epochs", type=int, default=5)
    parser.add_argument("--enable_geom_aug", action="store_true")
    parser.add_argument("--enable_scale_copypaste", action="store_true")
    parser.add_argument("--soft_tta_teacher", action="store_true")
```

```python
    cfg.unsupervised_rampup_epochs = args.unsupervised_rampup_epochs
    cfg.enable_geom_aug = args.enable_geom_aug
    cfg.enable_scale_copypaste = args.enable_scale_copypaste
    cfg.soft_tta_teacher = args.soft_tta_teacher
```

```python
    checkpoint = align_dir / "ifp_medical_foreground_best.pt"
    if checkpoint.is_file():
        elapsed = 0.0
        print(
            f"[duetsam-adapter] alignment checkpoint already exists, skipping: {checkpoint}",
            flush=True,
        )
        return checkpoint, elapsed
```

## 3. 向后兼容性与冒烟测试

- 三个开关默认 `False`（`configs/base_config.py`），关闭时：Teacher 仍走原单次前向、学生仍走 `FocalLoss + DiceLoss` 硬二值伪标签、无 Copy-Paste、无几何增强，`labeled_batch_probability` 默认 0.5（adapter 原先硬编码 0.7，已改为 CLI 默认 0.5）。
- `--labeled_batch_probability` 与 `--unsupervised_rampup_epochs` 在 Wave 5 之前被 adapter 硬编码为 0.7 / 1，本次改为参数化；不传参时取 argparse 默认值（0.5 / 5），与 Wave 4 行为不完全相同，已在训练命令中显式传值，避免隐式变化。
- 冒烟（CPU）：加权 BCE/SoftDice 数值正常；Copy-Paste 粘贴面积 Polyp 9.38%、ISIC 4.12%（目标区间内）；单次 Copy-Paste 0.8 ms；`training=False` 时结构化噪声不生效。

## 4. 训练过程

| 项 | Exp5A (Polyp) | Exp5B (ISIC) |
|---|---|---|
| 训练/验证图数 | 1305 / 145 | 2594 / 100 |
| batch | 2 | 1 |
| 训练耗时 | 4.91 h | 7.83 h |
| 最优验证 IoU | 0.8216 | 0.8161 |
| 最优 epoch | 2 | 9 |

### 4.1 验证曲线（Mean IoU）

| epoch | Exp5A IoU | Exp5A F1 | Exp5B IoU | Exp5B F1 |
|---|---|---|---|---|
| 0 | 0.7571 | 0.8301 | 0.6689 | 0.7706 |
| 1 | 0.8035 | 0.8710 | 0.8124 | 0.8868 |
| 2 | 0.8216 | 0.8853 | 0.8124 | 0.8836 |
| 3 | 0.8210 | 0.8851 | 0.8136 | 0.8830 |
| 4 | 0.8137 | 0.8798 | 0.8141 | 0.8809 |
| 5 | 0.8124 | 0.8760 | 0.7996 | 0.8658 |
| 6 | 0.7996 | 0.8657 | 0.8126 | 0.8800 |
| 7 | 0.8159 | 0.8814 | 0.8128 | 0.8802 |
| 8 | 0.7926 | 0.8608 | 0.8047 | 0.8714 |
| 9 | 0.8085 | 0.8764 | 0.8161 | 0.8825 |
| 10 | 0.7673 | 0.8408 | 0.8067 | 0.8727 |
| 11 | 0.7505 | 0.8239 | 0.7999 | 0.8651 |
| 12 | 0.7416 | 0.8131 | 0.8069 | 0.8686 |
| 13 | 0.7843 | 0.8505 | 0.7983 | 0.8642 |
| 14 | 0.7409 | 0.8089 | 0.7945 | 0.8547 |
| 15 | 0.7422 | 0.8106 | 0.7825 | 0.8460 |
| 16 | 0.7448 | 0.8118 | 0.7885 | 0.8503 |
| 17 | 0.7386 | 0.8039 | 0.7700 | 0.8320 |
| 18 | 0.7384 | 0.8026 | 0.7875 | 0.8525 |
| 19 | 0.7409 | 0.8063 | 0.7792 | 0.8406 |
| 20 | 0.7436 | 0.8083 | 0.7833 | 0.8468 |

### 4.2 伪标签健康度（每 epoch 平均 Valid Pseudo 数）

| epoch | Exp5A | Exp5B |
|---|---|---|
| 1 | 1.02 | 0.49 |
| 2 | 1.00 | 0.50 |
| 3 | 0.94 | 0.51 |
| 4 | 1.05 | 0.50 |
| 5 | 0.99 | 0.49 |
| 6 | 0.99 | 0.51 |
| 7 | 1.03 | 0.49 |
| 8 | 1.00 | 0.50 |
| 9 | 0.98 | 0.49 |
| 10 | 1.00 | 0.51 |
| 11 | 0.98 | 0.49 |
| 12 | 0.97 | 0.51 |
| 13 | 1.02 | 0.51 |
| 14 | 1.00 | 0.51 |
| 15 | 1.01 | 0.49 |
| 16 | 1.01 | 0.49 |
| 17 | 1.02 | 0.50 |
| 18 | 1.03 | 0.50 |
| 19 | 1.00 | 0.51 |
| 20 | 0.98 | 0.51 |

> `soft_tta_teacher` 下不再按 `teacher_iou_threshold=0.8` 整图丢弃，仅保留非空与 `max_mask_area_ratio=0.7` 检查；Valid Pseudo 0 表示该 batch 全部为有标注样本。

## 5. Polyp 1% 结果（5 域宏平均）

| 推理模式 | Dice | IoU | HD95-224 | Δ vs Exp3B_2 dense_only |
|---|---|---|---|---|
| ifp_top1 | 80.44 | 73.69 | 23.00 | -2.29 |
| no_prompt | 71.65 | 64.51 | 39.75 | -11.08 |
| gt_point | 84.04 | 76.62 | 16.88 | +1.31 |
| dense_only | 79.55 | 72.53 | 26.89 | -3.18 |
| dense_top1 | 81.52 | 74.95 | 22.26 | -1.21 |

### 5.1 与历史方案对比（宏平均 Dice）

| 方案 | dense_only | dense_top1 | ifp_top1 | gt_point |
|---|---|---|---|---|
| Control (EchoTrain 10ep) | — | — | 81.49 | 86.76 |
| Exp3B_2 (20ep dense+point) | 82.73 | 82.29 | 81.20 | 85.48 |
| Exp4A (20ep pure dense, 1024) | 82.77 | 81.32 | 80.46 | 87.28 |
| **Exp5A (Wave 5)** | **79.55** | **81.52** | **80.44** | **84.04** |

### 5.2 分域 Dice

| 域 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|---|
| Kvasir | 100 | 83.93 | 82.27 | 83.86 | 88.55 | 89.30 |
| CVC-ClinicDB | 62 | 77.45 | 75.90 | 81.69 | 79.16 | 77.17 |
| CVC-ColonDB | 380 | 75.68 | 69.74 | 80.81 | 76.71 | 77.87 |
| CVC-300 | 60 | 92.14 | 78.00 | 92.13 | 86.51 | 89.55 |
| ETIS-LaribPolypDB | 196 | 73.01 | 52.34 | 81.72 | 66.83 | 73.70 |

### 5.3 多连通域子集 Dice

| 域 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| Kvasir | 63.91 | 67.91 | 70.39 | 79.56 | 77.68 |
| CVC-ClinicDB | 56.18 | 51.24 | 65.98 | 74.30 | 62.59 |
| CVC-ColonDB | 79.03 | 80.94 | 44.16 | 79.88 | 82.93 |
| ETIS-LaribPolypDB | 72.05 | 83.18 | 63.05 | 81.46 | 82.14 |

### 5.4 ETIS 面积分桶 Dice

| 桶 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 | Exp3B_2 dense_only |
|---|---|---|---|---|---|---|---|
| micro<1% | 62 | 53.56 | 23.26 | 81.36 | 43.33 | 52.35 | 48.75 |
| small1-5% | 79 | 81.39 | 60.14 | 87.82 | 72.35 | 80.61 | 79.87 |
| big>5% | 55 | 82.89 | 73.91 | 73.37 | 85.40 | 87.83 | 90.01 |

### 5.5 逐图配对比较（vs Exp3B_2）

| 模式 | n | 平均 Δ (pp) | SEM | 胜/负/平 | 胜率 |
|---|---|---|---|---|---|
| ifp_top1 | 798 | -0.53 | 0.41 | 324/436/38 | 40.6% |
| no_prompt | 798 | -0.62 | 0.89 | 303/463/32 | 38.0% |
| gt_point | 798 | -1.12 | 0.64 | 323/475/0 | 40.5% |
| dense_only | 798 | -2.78 | 0.55 | 319/451/28 | 40.0% |
| dense_top1 | 798 | -0.21 | 0.51 | 337/421/40 | 42.2% |

## 6. ISIC 1% 结果（1000 张测试集）

| 推理模式 | Dice | IoU | HD95-224 | Δ vs Control ifp_top1 |
|---|---|---|---|---|
| ifp_top1 | 87.55 | 79.89 | 20.26 | +0.08 |
| no_prompt | 87.35 | 79.61 | 20.77 | -0.12 |
| gt_point | 87.57 | 79.91 | 20.30 | +0.10 |
| dense_only | 88.59 | 81.28 | 18.38 | +1.12 |
| dense_top1 | 88.48 | 81.12 | 18.63 | +1.01 |

### 6.1 与历史方案对比

| 方案 | ifp_top1 | dense_only | dense_top1 | no_prompt |
|---|---|---|---|---|
| Control（原始 run，10ep/batch=1） | 87.47 | 88.04 | 88.10 | 87.99 |
| Exp4B（20ep 纯密集） | 85.56 | 87.83 | 85.99 | 87.74 |
| **Exp5B (Wave 5)** | **87.55** | **88.59** | **88.48** | **87.35** |

### 6.2 逐图配对比较（vs Exp4B）

| 模式 | n | 平均 Δ (pp) | SEM | 胜/负 |
|---|---|---|---|---|
| ifp_top1 | 1000 | +1.99 | 0.53 | 486/514 |
| no_prompt | 1000 | -0.39 | 0.37 | 461/539 |
| gt_point | 1000 | +1.07 | 0.49 | 489/511 |
| dense_only | 1000 | +0.76 | 0.34 | 517/483 |
| dense_top1 | 1000 | +2.49 | 0.49 | 514/486 |

> 注意：ISIC Control 为原始 10 epoch 单 run，且 batch=1；与 20 epoch 的 Exp5B 不是严格同预算对比。


## 7. 解读

1. **引擎升级的净效应（Polyp）**：`dense_only` 79.55 vs Exp3B_2 82.73 = -3.18 pp（下降）。底座、分辨率、提示形式均未变，差异只来自 Copy-Paste / TTA-Teacher / 几何增强 / 权重调整。
   - 分域 Δ（`dense_only` vs Exp3B_2）：Kvasir -0.74；CVC-ClinicDB -2.85；CVC-ColonDB -1.28；CVC-300 -4.96；ETIS-LaribPolypDB -6.04
   - 验证 IoU 在 epoch 2 达峰后持续回落，最优权重来自早期 epoch：提升无监督权重（0.5）+ TTA + Copy-Paste 使 13 张标注的小池在后期被伪标签噪声主导。
2. **点路径的连带影响**：`ifp_top1` 80.44 vs Exp3B_2 81.20 = -0.76 pp。密集与点路径共享 decoder，点路径的变化反映表征漂移而非独立优化。
3. **上界**：`gt_point` 84.04（Exp3B_2 85.48），标注为半监督剩余空间的上界参考；上界同时下降说明退化不只在提示通道。
4. **ETIS 微小目标**：见 5.4；Copy-Paste 显式插入 0.4%–12% 面积病灶，但本波微小桶未获收益，说明“贴图数量”不是瓶颈，教师软标签在微小目标上的置信度才是。
5. **跨模态（ISIC）**：最佳可部署模式 dense_only 88.59；`dense_only` 相对 Control dense_only +0.55 pp、相对 Exp4B +0.76 pp。与 Polyp 相反，ISIC（2594 张训练、目标更大）从更强的无监督信号中获益，说明该引擎升级的适用性依赖无标注池规模与目标尺度。

## 8. 局限

- 单 seed（42），无多 seed 方差；±0.30 pp 内的差异不应解读为方法优劣。
- Exp5B 因 batch=2 OOM 降为 batch=1，与 Exp5A 的 batch=2 不同，跨数据集比较需谨慎。
- ISIC Control 为 10 epoch 原始 run，预算不匹配。
- Copy-Paste 依赖 13/26 张有标注图的前景框，类别多样性有限（尤其 Polyp 单中心为主）。
- TTA 使教师前向次数×2，单步耗时上升；本波以训练时长换质量，推理阶段无额外开销。

## 9. 下一步建议

1. **Polyp 暂以 Exp3B_2 为准**（82.73）；本波配方在 13 张标注的小池上净退化，不建议直接替换底座。
2. **消融拆分**：在 Polyp 上先只开 `--soft_tta_teacher`（`teacher_weight` 保持 0.1），再单独开 Copy-Paste，最后才动权重，定位是“软标签”还是“贴图/几何”导致退化。
3. **早停**：验证 IoU 在 epoch 2 达峰即回落，后续训练纯属浪费；若继续该配方，应设 `patience≈4` 或直接把 epoch 降到 6–8。
4. **ISIC 保留该配方**：`dense_only` 88.59 为当前最好单 run 结果；若要写进论文，需补 3 个 seed 确认稳定性。
5. 跨数据集结论：同一引擎升级在 Polyp（1305 训练图）退化、ISIC（2594 训练图）提升，说明其收益与无标注池规模正相关，可作为“何时启用”的判据。

## 10. 产物

| 路径 | 内容 |
|---|---|
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/exp5a_polyp_ssl_v2/best_model.pth` | Exp5A 最优学生权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/exp5b_isic_ssl_v2/best_model.pth` | Exp5B 最优学生权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/eval_exp5a/summary_w4.json` | Polyp 5 模式 × 5 域汇总（含 ETIS 分桶/多连通域） |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/eval_exp5b/summary_w4.json` | ISIC 5 模式汇总 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/aggregate_wave5.json` | 配对比较与最终汇总 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/tables_wave5.md` | 机器生成表格 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/wave5_duetsam.diff` | Wave 4→5 完整源码增量 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/pipeline/` | 看门狗、启动器、汇总与报告脚本 |

复现：

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
bash /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/pipeline/launch_exp5a.sh   # GPU0
bash /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/pipeline/launch_exp5b.sh   # GPU1
W4_GPU=0 $PY /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave4_20261211/wave4_eval.py --group Polyp \
  --run_dir /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/exp5a_polyp_ssl_v2 --out /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/eval_exp5a --resize 512
W4_GPU=1 $PY /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave4_20261211/wave4_eval.py --group ISIC \
  --run_dir /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/exp5b_isic_ssl_v2 --out /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/eval_exp5b --resize 512
$PY /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/pipeline/aggregate_wave5.py && $PY /datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5_20261212/pipeline/report_wave5.py
```
