# Wave 5-Fix 报告 — 5 项 Bug 修复 + Module ② 轻量 IoU 头校准

- 输出目录：`/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213`
- 底座：Exp3B_2（512 `z2` 连续密集提示 + 4,940 参数 `mask_downscaling`）
- 数据集：Polyp 1%（13 张标注），`data_v3`，seed 42，20 epoch，cosine
- 评测：Dice/IoU 原图，HD95/ASD@224，5 域宏平均

## 0. 结论摘要

### Exp5Fix_A（修复后 Module 6）

- 可部署最佳：**dense_top1** 83.34（IoU 77.07，HD95 20.71）
- `dense_only` 81.88 vs Exp3B_2 82.73：**-0.85 pp** → 下降
- `dense_top1` 83.34 vs Exp3B_2 82.29：**+1.05 pp** → 提升
- `ifp_top1` 82.23 vs Exp3B_2 81.20：**+1.03 pp** → 提升
- `dense_only` vs Wave 5（79.55，崩塌版）：**+2.33 pp**
- batch=2，训练 3.62 h

### Exp5Fix_B（Module ②）

- 可部署最佳：**dense_only** 82.45（IoU 75.70，HD95 20.16）
- `dense_only` 82.45 vs Exp3B_2 82.73：**-0.28 pp** → 持平（噪声带内）
- `dense_top1` 81.09 vs Exp3B_2 82.29：**-1.20 pp** → 下降
- `ifp_top1` 80.26 vs Exp3B_2 81.20：**-0.94 pp** → 下降
- `dense_only` vs Wave 5（79.55，崩塌版）：**+2.90 pp**
- batch=2，训练 1.64 h
- Module ② `dense_only`：单mask 82.45 → mm_iou **82.70**，mm_oracle **85.69**，IoU 头 MAE 0.1031，选对率 29.9%
- Module ② `ifp_top1`：单mask 80.26 → mm_iou **80.98**，mm_oracle **83.14**，IoU 头 MAE 0.1031，选对率 29.9%

> 单 seed；宏平均 ±0.30 pp 视为噪声带内。

## 1. 5 项 Bug 与修复

| # | Bug | 修复 | 代码位置 |
|---|---|---|---|
| 1 | Teacher 收到被 `apply_prompt_policy` 污染后的 prompts | `clean_prompts`（生成器原始输出）与 `student_prompts`（扰动后）彻底分离，Teacher/Anchor 只用 `clean_prompts` | `adaptation.py: _split_teacher_student_prompts` + 训练循环 |
| 2 | 翻转 TTA 只翻图像与 `in_mask`，点了飞到对面背景 | `_flip_prompts_horizontal`：`in_mask` 镜像 + `x → W-1-x`（同时处理 box） | `adaptation.py: _flip_prompts_horizontal` |
| 3 | Copy-Paste 贴在强增强图、覆盖全 batch 的 `in_mask`、保留冲突点 | 改为贴到干净 weak 图 → 用混合干净图重算密集场 → `in_points=None` → 再做强光度增强；只改 `cp_applied_mask[i]==True` 的样本 | `adaptation.py: _copypaste_sample` |
| 4 | `--enable_geom_aug` 未接入数据集 | `geom_weak_transforms`（RandomRotate90 + Affine）接入 `soft_transform`，图像/GT/bbox 同一 Compose；4 个数据集透传 `cfg.enable_geom_aug` | `datasets/augmentation.py`, `datasets/tools.py`, `datasets/{ISIC,ACDC,JSRT,BUSI}.py` |
| 5 | 缺 `P_u.max()`/面积检查；adapter 默认值被改成 0.5/5 | 增加 `max(P_u)≥0.5` 与前景占比 `≤0.7` 门控；adapter 恢复 0.7 / 1 | `adaptation.py` 损失循环；`train_duetsam_v3.py` argparse |

## 2. 完整增量 diff（Wave 5 → Wave 5-Fix）

- 9 个文件，**+308 / −77** 行，36 个 hunk
- `ifp_alignment/prompt_generator.py` 与 `utils/prompt_policy.py` 本波未改动

```diff
diff --git a/w5fix_base/adaptation.py b/w5fix_cur/adaptation.py
index 9ff40d7..b09a252 100644
--- a/w5fix_base/adaptation.py
+++ b/w5fix_cur/adaptation.py
@@ -4,6 +4,7 @@ import json
 import math
 import hashlib
 from pathlib import Path
+import numpy as np
 import torch
 import torch.nn as nn
 import lightning as L
@@ -16,6 +17,7 @@ from torch.utils.data import DataLoader
 from configs.config import cfg
 from losses import DiceLoss, FocalLoss, ContraLoss
 from datasets import call_load_dataset
+from datasets.augmentation import strong_transforms as _strong_transforms
 from model import Model
 from utils.eval_utils import AverageMeter, calc_iou, validate
 from utils.tools import copy_model, create_csv, momentum_update, reduce_instances
@@ -251,6 +253,114 @@ def _scale_copypaste_single(
     return image_mix, target_mix, weight_mix, pasted_mask.unsqueeze(0)
 
 
+def _split_teacher_student_prompts(clean_prompts, student_base, policy, image_shape):
+    """Return (teacher_prompts, student_prompts) with strictly separate objects.
+
+    The Teacher always keeps the untouched generator output; only the student
+    copy goes through ``apply_prompt_policy`` (dropout / jitter / dense noise).
+    """
+    if clean_prompts is None:
+        return None, None
+    student = apply_prompt_policy(student_base, policy, image_shape, training=True)
+    if student is not None:
+        assert student is not student_base, (
+            "apply_prompt_policy returned the same list object; Teacher/Student "
+            "prompts would alias each other"
+        )
+    return clean_prompts, student
+
+
+def _flip_prompts_horizontal(prompts, width: int):
+    """Horizontal-flip prompts: mirror dense maps and map x -> (W - 1 - x)."""
+    if prompts is None:
+        return None
+    flipped = []
+    for p in prompts:
+        if not isinstance(p, dict):
+            flipped.append(p)
+            continue
+        q = dict(p)
+        if p.get("in_mask") is not None:
+            q["in_mask"] = torch.flip(p["in_mask"], [-1])
+        if p.get("in_points") is not None:
+            coords, labels = p["in_points"]
+            q["in_points"] = ((width - 1) - coords, labels)
+        if p.get("in_box") is not None:
+            box = p["in_box"].clone()
+            x0 = box[..., 0].clone()
+            x1 = box[..., 2].clone()
+            box[..., 0] = (width - 1) - x1
+            box[..., 2] = (width - 1) - x0
+            q["in_box"] = box
+        flipped.append(q)
+    return flipped
+
+
+def _wta_select(pred: torch.Tensor, target_bin: torch.Tensor):
+    """Winner-Takes-All over multimask candidates.
+
+    Returns ``(selected_logits (1,H,W), true_ious (1,C) or None, best_index)``.
+    Single-candidate tensors pass through unchanged.
+    """
+    if pred.dim() == 3 and pred.shape[0] > 1:
+        with torch.no_grad():
+            target = target_bin.expand(pred.shape[0], -1, -1)
+            true_ious = calc_iou(pred.detach(), target).view(1, -1)
+            best = int(torch.argmax(true_ious[0]).item())
+        return pred[best:best + 1], true_ious, best
+    return pred, None, 0
+
+
+def _apply_strong_photometric(image_chw: torch.Tensor) -> torch.Tensor:
+    """Re-apply the dataset's photometric strong transforms to a CHW tensor."""
+    arr = image_chw.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
+    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
+    out = _strong_transforms(image=arr)["image"]
+    tensor = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).float() / 255.0
+    return tensor.to(image_chw.device)
+
+
+def _copypaste_sample(
+    image_weak: torch.Tensor,
+    target_p: torch.Tensor,
+    target_w: torch.Tensor,
+    cache: "_LabeledForegroundCache",
+    prompt_factory,
+    policy,
+    image_shape,
+    *,
+    dataset: str = "Polyp",
+    prob: float = 0.5,
+):
+    """Scale-aware Copy-Paste for one unlabeled image.
+
+    The lesion is pasted onto the *clean* weak view, the dense prompt is
+    rebuilt from that mixed clean image, the conflicting single point is
+    removed, and only then is the photometric strong view produced.
+
+    Returns ``(weak_mix, strong_mix, prompt, target, weight)`` or ``None``.
+    """
+    result = _scale_copypaste_single(
+        image_weak, target_p, target_w, cache, dataset=dataset, prob=prob
+    )
+    if result is None:
+        return None
+    weak_mix, target_mix, weight_mix, _pasted = result
+    cp_prompt = {}
+    if prompt_factory is not None:
+        cp_clean = prompt_factory(weak_mix.unsqueeze(0))
+        if cp_clean:
+            cp_prompt = dict(cp_clean[0])
+    # Two lesions in one image: the single point can only hit one of them.
+    cp_prompt["in_points"] = None
+    cp_prompt["in_box"] = None
+    prompt = apply_prompt_policy(
+        [cp_prompt], policy, image_shape, training=True
+    )[0]
+    strong_mix = _apply_strong_photometric(weak_mix)
+    return weak_mix, strong_mix, prompt, target_mix, weight_mix
+
+
 def train_sam(
     cfg: Box,
     fabric: L.Fabric,
@@ -342,7 +452,8 @@ def train_sam(
                 # Main teacher/student path deliberately receives no prompt.
                 # IFP is an auxiliary branch only, so prompt errors cannot
                 # overwrite the no-prompt pseudo-label target.
-                prompts = None
+                clean_prompts = None
+                student_prompts = None
                 ifp_prompts = (prompt_generator(images_weak, gt_masks)
                                if getattr(prompt_generator, "requires_gt_masks", False)
                                else prompt_generator(images_weak))
@@ -351,19 +462,23 @@ def train_sam(
                     images_weak.shape[-2:], training=True
                 )
             else:
-                prompts = (prompt_generator(images_weak, gt_masks)
-                           if getattr(prompt_generator, "requires_gt_masks", False)
-                           else prompt_generator(images_weak))
+                # Wave 5-Fix (Bug 1): the Teacher must always see the clean
+                # generator output. Prompt corruption is a Student-only trick.
+                clean_prompts = (prompt_generator(images_weak, gt_masks)
+                                 if getattr(prompt_generator, "requires_gt_masks", False)
+                                 else prompt_generator(images_weak))
+                student_base = clean_prompts
                 if (
                     cfg.prompt_generator.backend != "no-prompt"
                     and cfg.prompt_generator.labeled_prompt_mode in {"gt", "mixed"}
                 ):
-                    prompts = _replace_labeled_prompts(
-                        prompts, gt_masks, has_gts,
+                    student_base = _replace_labeled_prompts(
+                        clean_prompts, gt_masks, has_gts,
                         cfg.prompt_generator.labeled_gt_prompt_probability,
                     )
-                prompts = apply_prompt_policy(
-                    prompts, cfg.prompt_generator, images_weak.shape[-2:], training=True
+                clean_prompts, student_prompts = _split_teacher_student_prompts(
+                    clean_prompts, student_base, cfg.prompt_generator,
+                    images_weak.shape[-2:],
                 )
 
             has_unlabeled = any(not bool(has_gt) for has_gt in has_gts)
@@ -375,7 +490,7 @@ def train_sam(
                     if teacher_model is None:
                         raise RuntimeError("Unlabeled samples require an EMA Teacher model.")
                     if anchor_model is not None:
-                        anchor_image_embeds, anchor_masks, anchor_iou_predictions, anchor_res_masks = anchor_model(images_weak, prompts)
+                        anchor_image_embeds, anchor_masks, anchor_iou_predictions, anchor_res_masks = anchor_model(images_weak, clean_prompts)
                         # Do not keep the frozen anchor's activation cache alive.
                         anchor_model.image_embeddings = None
                         anchor_model.vision_pos_enc = None
@@ -409,19 +524,16 @@ def train_sam(
                     else:
                         # Non-iterative Teacher (direct forward).
                         if soft_tta_enabled and has_unlabeled:
-                            # TTA: average original + horizontal-flip views
-                            _, orig_logits, _, _ = teacher_model(images_weak, prompts)
+                            # TTA: average original + horizontal-flip views.
+                            # Bug 2 fix: the flipped view mirrors in_mask AND
+                            # maps every point x to (W - 1 - x); otherwise a
+                            # laterally offset polyp keeps a point that now
+                            # lands on background and the teacher collapses.
+                            _, orig_logits, _, _ = teacher_model(images_weak, clean_prompts)
                             hflip_imgs = torch.flip(images_weak, [-1])
-                            hflip_prompts = []
-                            for p in prompts:
-                                q = dict(p)
-                                if (
-                                    isinstance(p, dict)
-                                    and "in_mask" in p
-                                    and p["in_mask"] is not None
-                                ):
-                                    q["in_mask"] = torch.flip(p["in_mask"], [-1])
-                                hflip_prompts.append(q)
+                            hflip_prompts = _flip_prompts_horizontal(
+                                clean_prompts, images_weak.shape[-1]
+                            )
                             _, hflip_logits, _, _ = teacher_model(hflip_imgs, hflip_prompts)
                             soft_masks = []
                             soft_probs = []
@@ -437,7 +549,7 @@ def train_sam(
                                 soft_weights.append(W)
                                 soft_masks.append((P > 0.5).float())
                         else:
-                            _, soft_masks, _, _ = teacher_model(images_weak, prompts)
+                            _, soft_masks, _, _ = teacher_model(images_weak, clean_prompts)
                             soft_probs = [
                                 torch.sigmoid(m.detach().clone().float()) if m is not None else None
                                 for m in soft_masks
@@ -500,8 +612,13 @@ def train_sam(
 
             cp_applied_mask = [False] * batch_size  # per-bool
             if copypaste_enabled and labeled_cache.numel > 0 and has_unlabeled:
-                mix_images = list(images_strong.unbind(0))
-                mix_targets = [None] * batch_size  # soft target per image
+                # Bug 3 fix: paste onto the CLEAN weak view, rebuild the dense
+                # field from that mixed weak image, drop the conflicting point,
+                # and only then re-apply photometric strong corruption. Only
+                # the indices that actually receive a pasted lesion are touched.
+                weak_mix_list = list(images_weak.unbind(0))
+                strong_mix_list = list(images_strong.unbind(0))
+                mix_targets = [None] * batch_size
                 mix_weights = [None] * batch_size
                 for i in range(batch_size):
                     if bool(has_gts[i]):
@@ -516,33 +633,43 @@ def train_sam(
                         continue
                     if W is None:
                         W = torch.ones_like(P)
-                    result = _scale_copypaste_single(
-                        mix_images[i], P, W, labeled_cache,
+                    prompt_factory = None
+                    if prompt_generator is not None:
+                        requires_gt = bool(
+                            getattr(prompt_generator, "requires_gt_masks", False)
+                        )
+
+                        def prompt_factory(tensor, _i=i, _req=requires_gt):
+                            return (
+                                prompt_generator(tensor, [gt_masks[_i]])
+                                if _req else prompt_generator(tensor)
+                            )
+
+                    cp_out = _copypaste_sample(
+                        weak_mix_list[i], P, W, labeled_cache,
+                        prompt_factory, cfg.prompt_generator,
+                        images_weak.shape[-2:],
                         dataset=str(getattr(cfg, "dataset", "Polyp")),
                         prob=copypaste_prob,
                     )
-                    if result is None:
+                    if cp_out is None:
                         continue
-                    image_mix, target_mix, weight_mix, _pm = result
-                    mix_images[i] = image_mix.to(images_strong.dtype)
+                    weak_mix, strong_mix, cp_prompt, target_mix, weight_mix = cp_out
+                    student_prompts[i] = cp_prompt
+                    weak_mix_list[i] = weak_mix
+                    strong_mix_list[i] = strong_mix
                     mix_targets[i] = target_mix
                     mix_weights[i] = weight_mix
                     cp_applied_mask[i] = True
 
                 if any(cp_applied_mask):
-                    images_strong = torch.stack(mix_images, dim=0)
-                    # Recompute prompts for the mixed images so dense masks
-                    # are aligned with pasted targets.
-                    if prompt_generator is not None and hasattr(
-                        prompt_generator, "prompts_for"
-                    ):
-                        prompts = prompt_generator.prompts_for(
-                            images_strong, prompts
-                        )
-                    # Backfill soft_probs / soft_weights with the synthesized
-                    # target so the loss loop reads the right supervision.
+                    images_weak = torch.stack(weak_mix_list, dim=0)
+                    images_strong = torch.stack(strong_mix_list, dim=0)
                     for i in range(batch_size):
                         if cp_applied_mask[i]:
+                            # Teacher output for this image no longer describes
+                            # the mixed input; the synthesized target replaces it.
+                            clean_prompts[i] = None
                             soft_probs[i] = mix_targets[i]
                             soft_weights[i] = mix_weights[i]
 
@@ -561,7 +688,7 @@ def train_sam(
                         images_strong.shape[-2:], ifp_prompts, prompt_mode="point"
                     )
             else:
-                pred_image_embeds, pred_masks, iou_predictions, pred_res_masks = model(images_strong, prompts)   # student
+                pred_image_embeds, pred_masks, iou_predictions, pred_res_masks = model(images_strong, student_prompts)   # student
             if cfg.contrast_weight <= 0 and not hybrid_enabled:
                 # Avoid keeping a large feature tensor alive through the loss
                 # loop when contrastive alignment is disabled.
@@ -574,6 +701,9 @@ def train_sam(
             loss_anchor = torch.tensor(0., device=fabric.device)
             loss_anchor_soft = torch.tensor(0., device=fabric.device)
             loss_contra = torch.tensor(0., device=fabric.device)
+            loss_iou_cal_unsup = torch.tensor(0., device=fabric.device)
+            mm_enabled = bool(getattr(cfg, "train_multimask_iou", False))
+            mm_weight = float(getattr(cfg, "multimask_iou_weight", 0.5) or 0.0)
             unlabeled_count = 0
             pseudo_count = 0
             gated_count = 0
@@ -593,6 +723,13 @@ def train_sam(
 
                 unlabeled_count += 1
                 unlabeled_indices.append(i)
+                # Multimask supervision is multi-channel; anchor terms keep
+                # the legacy single-mask interface.
+                pred_single = (
+                    pred_mask[0:1]
+                    if pred_mask.dim() == 3 and pred_mask.shape[0] > 1
+                    else pred_mask
+                )
 
                 # Anchor soft-reference term: dense, stop-grad MSE between the
                 # student's strong-view probability map and the frozen anchor's
@@ -601,38 +738,47 @@ def train_sam(
                 # required. Applied before pseudo-label gating so that samples
                 # rejected by the teacher gate still receive a constraint.
                 if anchor_soft_weight > 0 and anchor_mask is not None:
-                    p_student = torch.sigmoid(pred_mask)
+                    p_student = torch.sigmoid(pred_single)
                     p_anchor = torch.sigmoid(anchor_mask).detach()
                     loss_anchor_soft += F.mse_loss(p_student, p_anchor, reduction="mean")
 
                 if cfg.anchor_weight > 0:
                     if anchor_mask is None:
                         raise RuntimeError("Anchor loss requires an Anchor model.")
-                    loss_anchor += dice_loss(pred_mask, (anchor_mask > 0.).float())
+                    loss_anchor += dice_loss(pred_single, (anchor_mask > 0.).float())
 
                 if soft_tta_enabled:
                     # Wave 5: use soft probability + pixel weight, never
-                    # hard-threshold the teacher output. A sample is only
-                    # dropped when the Teacher produces all-zero probability
-                    # *and* soft_weights is all-zero (no signal at all).
+                    # hard-threshold the teacher output.
                     P_u = soft_probs[i]
                     W_u = soft_weights[i]
                     if P_u is None:
                         continue
                     if W_u is None:
                         W_u = torch.ones_like(P_u)
-                    if float(P_u.max().item()) < 1e-4:
+                    # Bug 5 fix: reject samples whose teacher signal is too
+                    # weak, or whose foreground covers an implausible share of
+                    # the frame (degenerate whole-image pseudo label).
+                    if float(P_u.max().item()) < 0.5:
+                        continue
+                    if float((P_u > 0.5).float().mean().item()) > 0.7:
                         continue
+                    target_bin = (P_u > 0.5).float()
                     if agreement_gate > 0.0:
-                        agreement = float(calc_iou(pred_mask, (P_u > 0.5).float()).reshape(-1)[0].item())
+                        agreement = float(calc_iou(pred_mask, target_bin).reshape(-1)[0].item())
                         if agreement < agreement_gate:
                             gated_count += 1
                             continue
                     pseudo_count += 1
-                    loss_focal += wbce(pred_mask, P_u, W_u)
-                    loss_dice += wdice(pred_mask, P_u, W_u)
-                    batch_iou = calc_iou(pred_mask, (P_u > 0.5).float())
-                    loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction="sum")
+                    pred_sel, true_ious, best_k = _wta_select(pred_mask, target_bin)
+                    loss_focal += wbce(pred_sel, P_u, W_u)
+                    loss_dice += wdice(pred_sel, P_u, W_u)
+                    iou_sel = iou_prediction
+                    if mm_enabled and true_ious is not None:
+                        loss_iou_cal_unsup += F.mse_loss(iou_prediction, true_ious)
+                        iou_sel = iou_prediction[:, best_k:best_k + 1]
+                    batch_iou = calc_iou(pred_sel, target_bin)
+                    loss_iou += F.mse_loss(iou_sel, batch_iou, reduction="sum")
                 else:
                     # Legacy: hard-threshold teacher logits, drop empty masks.
                     soft_mask = (soft_mask > 0.0).float()
@@ -644,10 +790,15 @@ def train_sam(
                             gated_count += 1
                             continue
                     pseudo_count += 1
-                    loss_focal += focal_loss(pred_mask, soft_mask)
-                    loss_dice += dice_loss(pred_mask, soft_mask)
-                    batch_iou = calc_iou(pred_mask, soft_mask)
-                    loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction="sum")
+                    pred_sel, true_ious, best_k = _wta_select(pred_mask, soft_mask)
+                    loss_focal += focal_loss(pred_sel, soft_mask)
+                    loss_dice += dice_loss(pred_sel, soft_mask)
+                    iou_sel = iou_prediction
+                    if mm_enabled and true_ious is not None:
+                        loss_iou_cal_unsup += F.mse_loss(iou_prediction, true_ious)
+                        iou_sel = iou_prediction[:, best_k:best_k + 1]
+                    batch_iou = calc_iou(pred_sel, soft_mask)
+                    loss_iou += F.mse_loss(iou_sel, batch_iou, reduction="sum")
 
             # ContraLoss needs cross-image negatives. Calling it once per
             # image always gives a zero loss because its similarity matrix is
@@ -668,6 +819,7 @@ def train_sam(
                 loss_focal = loss_focal / pseudo_count
                 loss_dice = loss_dice / pseudo_count
                 loss_iou = loss_iou / pseudo_count
+                loss_iou_cal_unsup = loss_iou_cal_unsup / pseudo_count
             if unlabeled_count > 0:
                 loss_anchor = loss_anchor / unlabeled_count
                 loss_anchor_soft = loss_anchor_soft / unlabeled_count
@@ -678,6 +830,7 @@ def train_sam(
             # regressing it against GT IoU on labeled samples. Only active when
             # cfg.supervised_iou_weight > 0 (default 0 keeps the old protocol).
             loss_iou_sup = torch.tensor(0., device=fabric.device)
+            loss_iou_cal_sup = torch.tensor(0., device=fabric.device)
             supervised_iou_weight = float(getattr(cfg, "supervised_iou_weight", 0.0) or 0.0)
             labeled_count = 0
             for i, (pred_mask_i, gt_mask_item, has_gt) in enumerate(zip(pred_masks, gt_masks, has_gts)):
@@ -687,14 +840,25 @@ def train_sam(
                     gt_combined = (gt_mask_item.sum(dim=0) > 0).float()
                 else:
                     gt_combined = gt_mask_item.squeeze(0).float()
-                loss_sup += focal_loss(pred_mask_i, gt_combined) + dice_loss(pred_mask_i, gt_combined)
+                gt_target = gt_combined.unsqueeze(0)
+                pred_sel, true_ious, best_k = _wta_select(pred_mask_i, gt_target)
+                loss_sup += focal_loss(pred_sel, gt_combined) + dice_loss(pred_sel, gt_combined)
+                if mm_enabled and true_ious is not None:
+                    # Calibrate all 3 IoU logits against their true Dice IoU.
+                    loss_iou_cal_sup += F.mse_loss(iou_predictions[i], true_ious)
                 if supervised_iou_weight > 0:
-                    gt_iou = calc_iou(pred_mask_i, gt_combined.unsqueeze(0))
-                    loss_iou_sup += F.mse_loss(iou_predictions[i], gt_iou, reduction='sum')
+                    gt_iou = calc_iou(pred_sel, gt_target)
+                    iou_sel = (
+                        iou_predictions[i][:, best_k:best_k + 1]
+                        if mm_enabled and true_ious is not None
+                        else iou_predictions[i]
+                    )
+                    loss_iou_sup += F.mse_loss(iou_sel, gt_iou, reduction='sum')
                 labeled_count += 1
 
             if labeled_count > 0:
                 loss_sup = loss_sup / labeled_count
+                loss_iou_cal_sup = loss_iou_cal_sup / labeled_count
                 if supervised_iou_weight > 0:
                     loss_iou_sup = loss_iou_sup / labeled_count
 
@@ -736,7 +900,9 @@ def train_sam(
                           unsup_ramp * anchor_soft_weight * loss_anchor_soft +
                           unsup_ramp * cfg.contrast_weight * loss_contra +
                           cfg.supervised_weight * loss_sup +
-                          supervised_iou_weight * loss_iou_sup)
+                          supervised_iou_weight * loss_iou_sup +
+                          mm_weight * loss_iou_cal_sup +
+                          unsup_ramp * mm_weight * loss_iou_cal_unsup)
             # v3 auxiliary branch is diagnostic-only and contributes no
             # gradient to the main no-prompt objective.
             # A batch can contain only unlabeled images whose Teacher masks
@@ -1013,6 +1179,11 @@ def main(cfg: Box) -> None:
     needs_anchor = cfg.anchor_weight > 0 or cfg.contrast_weight > 0
     anchor_model = None if fully_supervised or not needs_anchor else copy_model(model)
     teacher_model = None if fully_supervised else copy_model(model)
+    if teacher_model is not None:
+        # Module ②: the Teacher must stay in eval mode, otherwise its decoder
+        # would emit the 3 training candidates instead of one selected mask and
+        # silently broadcast them into the pseudo-label target.
+        teacher_model.eval()
 
     validate(
         fabric, cfg, model, dino, val_data, image_prompt_path, mask_prompt_path, name=cfg.name, epoch=0,
diff --git a/w5fix_base/configs/base_config.py b/w5fix_cur/configs/base_config.py
index d7d35f2..16b5186 100644
--- a/w5fix_base/configs/base_config.py
+++ b/w5fix_cur/configs/base_config.py
@@ -3,6 +3,10 @@ base_config = {
     "soft_tta_teacher": False,
     "enable_scale_copypaste": False,
     "enable_geom_aug": False,
+    # Module ②: train only the SAM2 IoU-prediction head (iou_token +
+    # iou_prediction_head, ~133K params) with 3-way multimask WTA + IoU MSE.
+    "train_multimask_iou": False,
+    "multimask_iou_weight": 0.5,
     "eval_interval": 1,
     "skip_initial_validation": False,
     "ema_rate": 0.999,
diff --git a/w5fix_base/datasets/ACDC.py b/w5fix_cur/datasets/ACDC.py
index 408be14..7159d7c 100644
--- a/w5fix_base/datasets/ACDC.py
+++ b/w5fix_cur/datasets/ACDC.py
@@ -135,7 +135,7 @@ class ACDCDataset(Dataset):
             return image, torch.tensor(bboxes), torch.tensor(masks).float(), prompt
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
@@ -208,7 +208,7 @@ class ACDCDatasetwithCoarse(ACDCDataset):
             approxes.append(approx)
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
diff --git a/w5fix_base/datasets/BUSI.py b/w5fix_cur/datasets/BUSI.py
index 76a22e5..44eed79 100644
--- a/w5fix_base/datasets/BUSI.py
+++ b/w5fix_cur/datasets/BUSI.py
@@ -135,7 +135,7 @@ class BUSIDataset(Dataset):
             return image, torch.tensor(bboxes), torch.tensor(masks).float(), prompt
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
@@ -208,7 +208,7 @@ class BUSIDatasetwithCoarse(BUSIDataset):
             approxes.append(approx)
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
diff --git a/w5fix_base/datasets/ISIC.py b/w5fix_cur/datasets/ISIC.py
index e2143b3..9663996 100644
--- a/w5fix_base/datasets/ISIC.py
+++ b/w5fix_cur/datasets/ISIC.py
@@ -131,7 +131,7 @@ class ISICDataset(Dataset):
             return image, torch.tensor(bboxes), torch.tensor(masks).float(), prompt
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
@@ -204,7 +204,7 @@ class ISICDatasetwithCoarse(ISICDataset):
             approxes.append(approx)
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
diff --git a/w5fix_base/datasets/JSRT.py b/w5fix_cur/datasets/JSRT.py
index 1734193..e1b5258 100644
--- a/w5fix_base/datasets/JSRT.py
+++ b/w5fix_cur/datasets/JSRT.py
@@ -135,7 +135,7 @@ class JSRTDataset(Dataset):
             return image, torch.tensor(bboxes), torch.tensor(masks).float(), prompt
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
@@ -208,7 +208,7 @@ class JSRTDatasetwithCoarse(JSRTDataset):
             approxes.append(approx)
 
         if self.if_self_training:
-            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories)
+            image_weak, bboxes_weak, masks_weak, image_strong = soft_transform(image, bboxes, masks, categories, enable_geom_aug=getattr(self.cfg, "enable_geom_aug", False))
 
             if self.transform:
                 image_weak, masks_weak, bboxes_weak = self.transform(image_weak, masks_weak, np.array(bboxes_weak))
diff --git a/w5fix_base/datasets/augmentation.py b/w5fix_cur/datasets/augmentation.py
index e7be750..4f61a42 100644
--- a/w5fix_base/datasets/augmentation.py
+++ b/w5fix_cur/datasets/augmentation.py
@@ -14,6 +14,24 @@ weak_transforms = A.Compose(
     # keypoint_params=A.KeypointParams(format='xy')
 )
 
+# Optional geometric weak view (``--enable_geom_aug``). Image, boxes and masks
+# go through the same Compose, so the weak view and its GT stay aligned; the
+# strong view only adds photometric corruption on top of this geometry.
+geom_weak_transforms = A.Compose(
+    [
+        A.HorizontalFlip(),
+        A.VerticalFlip(),
+        A.RandomRotate90(p=0.5),
+        A.Affine(
+            scale=(0.85, 1.15),
+            translate_percent=(-0.05, 0.05),
+            rotate=(-20, 20),
+            p=0.5,
+        ),
+    ],
+    bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids"]),
+)
+
 strong_transforms = A.Compose(
     [
         A.Posterize(),
diff --git a/w5fix_base/datasets/tools.py b/w5fix_cur/datasets/tools.py
index 5f8c1a2..2dd8220 100644
--- a/w5fix_base/datasets/tools.py
+++ b/w5fix_cur/datasets/tools.py
@@ -3,7 +3,7 @@ import numpy as np
 import torch
 import torchvision.transforms as transforms
 import cv2
-from datasets.augmentation import weak_transforms, strong_transforms
+from datasets.augmentation import weak_transforms, geom_weak_transforms, strong_transforms
 
 
 class ResizeLongestSide:
@@ -111,9 +111,11 @@ class ResizeAndPad:
 
 
 def soft_transform(
-    image: np.ndarray, bboxes: list, masks: list, categories: list
+    image: np.ndarray, bboxes: list, masks: list, categories: list,
+    enable_geom_aug: bool = False,
 ):
-    weak_transformed = weak_transforms(
+    weak = geom_weak_transforms if enable_geom_aug else weak_transforms
+    weak_transformed = weak(
         image=image, bboxes=bboxes, masks=masks, category_ids=categories)
     image_weak = weak_transformed["image"]
     bboxes_weak = weak_transformed["bboxes"]
@@ -125,9 +127,11 @@ def soft_transform(
 
 
 def soft_transform_all(
-    image: np.ndarray, bboxes: list, masks: list, points: list, categories: list
+    image: np.ndarray, bboxes: list, masks: list, points: list, categories: list,
+    enable_geom_aug: bool = False,
 ):
-    weak_transformed = weak_transforms(
+    weak = geom_weak_transforms if enable_geom_aug else weak_transforms
+    weak_transformed = weak(
         image=image, bboxes=bboxes, masks=masks, category_ids=categories, keypoints=points)
     image_weak = weak_transformed["image"]
     bboxes_weak = weak_transformed["bboxes"]
diff --git a/w5fix_base/model.py b/w5fix_cur/model.py
index c880a1d..9ec2062 100644
--- a/w5fix_base/model.py
+++ b/w5fix_cur/model.py
@@ -83,6 +83,25 @@ class Model(nn.Module):
                 flush=True,
             )
 
+        if bool(getattr(self.cfg, "train_multimask_iou", False)):
+            decoder = self.model.sam_mask_decoder
+            decoder.iou_token.requires_grad_(True)
+            decoder.iou_prediction_head.requires_grad_(True)
+            iou_params = (
+                sum(p.numel() for p in decoder.iou_token.parameters())
+                + sum(p.numel() for p in decoder.iou_prediction_head.parameters())
+            )
+            decoder_params = sum(p.numel() for p in decoder.parameters())
+            trainable_decoder = sum(
+                p.numel() for p in decoder.parameters() if p.requires_grad
+            )
+            print(
+                "[model] train_multimask_iou: trainable IoU head "
+                f"{iou_params:,} params; decoder total {decoder_params:,}, "
+                f"trainable {trainable_decoder:,}",
+                flush=True,
+            )
+
     def finetune(self):
         LoRA_Sam2(self.model, 4)
 
@@ -158,7 +177,11 @@ class Model(nn.Module):
             raise ValueError("Prompt count must match the encoded image batch size.")
 
         mode = cfg.prompt if prompt_mode is None else prompt_mode
-        multimask_output = False  # Old fair WeSAM protocol uses SAM2 single-mask decoding.
+        # Module ②: when the IoU head is being calibrated we ask SAM2 for all
+        # three candidate masks. Training returns the full set so the loss can
+        # apply Winner-Takes-All; eval/Teacher keeps the single-best interface.
+        multimask_enabled = bool(getattr(self.cfg, "train_multimask_iou", False))
+        multimask_output = multimask_enabled
 
         pred_masks = []
         ious = []
@@ -239,10 +262,21 @@ class Model(nn.Module):
                 high_res_features=high_res_features,
             )
 
-            # IFP parity: when SAM emits several masks for a prompt, keep the
-            # one SAM itself scores highest (argmax IoU prediction), exactly
-            # like the original IFP SamPredictor(multimask_output=True) path.
+            # Module ② training: keep all 3 candidates for WTA supervision.
+            # Eval/Teacher: pick SAM's own best-scored candidate, exactly like
+            # the original IFP SamPredictor(multimask_output=True) path.
             if multimask_output and low_res_mask.shape[1] > 1:
+                if self.training:
+                    masks = F.interpolate(
+                        low_res_mask,
+                        image_shape,
+                        mode="bilinear",
+                        align_corners=False,
+                    )
+                    pred_masks.append(masks[0])
+                    ious.append(iou_predictions)
+                    res_masks.append(low_res_mask)
+                    continue
                 best = int(torch.argmax(iou_predictions[0]).item())
                 low_res_mask = low_res_mask[:, best:best + 1]
                 iou_predictions = iou_predictions[:, best:best + 1]
```

### 2.1 adapter（非 git 文件）Wave 5-Fix 片段

```python
    parser.add_argument("--labeled_batch_probability", type=float, default=0.7)
    parser.add_argument("--unsupervised_rampup_epochs", type=int, default=1)
    parser.add_argument("--enable_geom_aug", action="store_true")
    parser.add_argument("--enable_scale_copypaste", action="store_true")
    parser.add_argument("--soft_tta_teacher", action="store_true")
    # Module ②: multimask IoU-head calibration (default off).
    parser.add_argument("--train_multimask_iou", action="store_true")
    parser.add_argument("--multimask_iou_weight", type=float, default=0.5)
```

```python
    cfg.train_multimask_iou = args.train_multimask_iou
    cfg.multimask_iou_weight = args.multimask_iou_weight
```

## 3. 强制冒烟断言（训练前 gate）

| 断言 | 结果 | 证据 |
|---|---|---|
| 1. teacher/student prompt separation | PASS | student_changed=8/8 |
| 2. flip-TTA point/dense consistency | PASS | W=1024, points=3 |
| 3. copy-paste clean alignment | PASS | area=7.37%, prompt_point=None, sibling intact |
| 4. enable_geom_aug wiring | PASS | distinct_geometries=10/30, alignment=ok |
| 5. multimask IoU head | PASS | trainable=132,868, WTA best=2, eval 1-mask, grads ok |

全部通过后才启动训练（`all_passed=true`）。

## 4. 训练过程（重点：是否仍在第 2 轮崩塌）

| 项 | Exp5Fix_A | Exp5Fix_B |
|---|---|---|
| batch | 2 | 2 |
| 耗时 (h) | 3.62 | 1.64 |
| 峰值 epoch / IoU | 12 / 0.8425 | 20 / 0.8158 |
| 末轮 IoU | 0.8365（Δ -0.0060） | 0.8158（Δ +0.0000） |

### 4.1 验证曲线（Mean IoU）

| epoch | A IoU | A F1 | B IoU | B F1 |
|---|---|---|---|---|
| 0 | 0.7571 | 0.8301 | 0.7623 | 0.8332 |
| 1 | 0.8012 | 0.8688 | 0.7961 | 0.8593 |
| 2 | 0.7846 | 0.8526 | 0.7966 | 0.8610 |
| 3 | 0.8022 | 0.8701 | 0.8047 | 0.8691 |
| 4 | 0.7980 | 0.8657 | 0.8094 | 0.8715 |
| 5 | 0.8048 | 0.8723 | 0.7929 | 0.8608 |
| 6 | 0.8209 | 0.8831 | 0.8094 | 0.8722 |
| 7 | 0.8150 | 0.8813 | 0.8000 | 0.8651 |
| 8 | 0.8112 | 0.8763 | 0.7939 | 0.8610 |
| 9 | 0.8333 | 0.8956 | 0.7949 | 0.8608 |
| 10 | 0.8234 | 0.8880 | 0.8157 | 0.8806 |
| 11 | 0.8307 | 0.8934 | 0.7620 | 0.8368 |
| 12 | 0.8425 | 0.9017 | 0.8087 | 0.8722 |
| 13 | 0.8303 | 0.8918 | 0.8146 | 0.8777 |
| 14 | 0.8339 | 0.8949 | 0.8146 | 0.8786 |
| 15 | 0.8337 | 0.8941 | 0.8129 | 0.8765 |
| 16 | 0.8368 | 0.8976 | 0.8036 | 0.8686 |
| 17 | 0.8383 | 0.8988 | 0.8023 | 0.8655 |
| 18 | 0.8364 | 0.8975 | 0.8086 | 0.8723 |
| 19 | 0.8319 | 0.8930 | 0.8110 | 0.8741 |
| 20 | 0.8365 | 0.8977 | 0.8158 | 0.8783 |

## 5.1 Exp5Fix_A（修复后引擎）

| 模式 | Dice | IoU | HD95-224 | Δ vs Exp3B_2 |
|---|---|---|---|---|
| ifp_top1 | 82.23 | 75.96 | 22.89 | +1.03 |
| no_prompt | 68.85 | 61.70 | 49.11 | -3.96 |
| gt_point | 87.48 | 80.74 | 15.14 | +2.00 |
| dense_only | 81.88 | 75.40 | 23.29 | -0.85 |
| dense_top1 | 83.34 | 77.07 | 20.71 | +1.05 |

| 域 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|---|
| Kvasir | 100 | 88.76 | 87.02 | 91.12 | 89.91 | 90.21 |
| CVC-ClinicDB | 62 | 79.82 | 76.24 | 87.77 | 80.85 | 81.64 |
| CVC-ColonDB | 380 | 76.82 | 67.03 | 83.67 | 77.78 | 78.41 |
| CVC-300 | 60 | 91.42 | 59.59 | 91.35 | 89.49 | 91.59 |
| ETIS-LaribPolypDB | 196 | 74.34 | 54.38 | 83.48 | 71.37 | 74.84 |

**多连通域子集**

| 域 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| Kvasir | 76.78 | 78.54 | 84.52 | 77.31 | 78.97 |
| CVC-ClinicDB | 58.60 | 58.80 | 72.92 | 74.61 | 64.42 |
| CVC-ColonDB | 68.72 | 73.84 | 66.42 | 71.55 | 68.19 |
| ETIS-LaribPolypDB | 86.41 | 89.51 | 88.71 | 86.37 | 84.36 |

**ETIS 面积分桶**

| 桶 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|---|---|
| micro<1% | 62 | 52.35 | 17.88 | 72.36 | 44.77 | 53.56 |
| small1-5% | 79 | 80.94 | 64.74 | 88.01 | 81.02 | 80.93 |
| big>5% | 55 | 89.65 | 80.64 | 89.50 | 87.50 | 90.09 |

**逐图配对 vs Exp3B_2**

| 模式 | n | 平均 Δ (pp) | SEM | 胜/负 |
|---|---|---|---|---|
| ifp_top1 | 798 | +1.07 | 0.39 | 463/300 |
| no_prompt | 798 | -2.17 | 0.92 | 421/346 |
| gt_point | 798 | +2.00 | 0.50 | 495/303 |
| dense_only | 798 | -0.63 | 0.52 | 445/333 |
| dense_top1 | 798 | +0.94 | 0.38 | 470/291 |

## 5.2 Exp5Fix_B（Module ②）

| 模式 | Dice | IoU | HD95-224 | Δ vs Exp3B_2 |
|---|---|---|---|---|
| ifp_top1 | 80.26 | 73.45 | 23.56 | -0.94 |
| no_prompt | 74.11 | 67.91 | 30.34 | +1.30 |
| gt_point | 85.87 | 78.32 | 15.22 | +0.39 |
| dense_only | 82.45 | 75.70 | 20.16 | -0.28 |
| dense_top1 | 81.09 | 74.55 | 22.04 | -1.20 |

| 域 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|---|
| Kvasir | 100 | 83.87 | 84.81 | 84.51 | 86.88 | 85.42 |
| CVC-ClinicDB | 62 | 77.38 | 74.79 | 85.04 | 81.65 | 77.85 |
| CVC-ColonDB | 380 | 74.46 | 70.80 | 82.19 | 77.66 | 75.40 |
| CVC-300 | 60 | 91.05 | 80.80 | 90.99 | 90.79 | 91.21 |
| ETIS-LaribPolypDB | 196 | 74.55 | 59.36 | 86.59 | 75.28 | 75.59 |

**多连通域子集**

| 域 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| Kvasir | 64.81 | 71.10 | 71.39 | 74.03 | 67.71 |
| CVC-ClinicDB | 54.12 | 41.51 | 64.30 | 61.88 | 53.54 |
| CVC-ColonDB | 67.61 | 74.78 | 70.12 | 69.49 | 67.69 |
| ETIS-LaribPolypDB | 63.70 | 68.24 | 62.64 | 64.73 | 64.39 |

**ETIS 面积分桶**

| 桶 | n | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|---|---|
| micro<1% | 62 | 54.17 | 23.07 | 83.18 | 52.97 | 55.09 |
| small1-5% | 79 | 82.77 | 72.49 | 90.67 | 83.44 | 83.32 |
| big>5% | 55 | 85.70 | 81.39 | 84.59 | 88.71 | 87.58 |

**逐图配对 vs Exp3B_2**

| 模式 | n | 平均 Δ (pp) | SEM | 胜/负 |
|---|---|---|---|---|
| ifp_top1 | 798 | -0.83 | 0.36 | 331/423 |
| no_prompt | 798 | +2.05 | 0.82 | 342/415 |
| gt_point | 798 | +0.99 | 0.56 | 384/414 |
| dense_only | 798 | +0.05 | 0.47 | 363/401 |
| dense_top1 | 798 | -1.23 | 0.34 | 333/415 |

### Module ②：mm_iou vs mm_oracle

| 提示 | 单 mask | mm_iou | mm_oracle | 捞回（oracle−single） | 头 MAE | 选对率 |
|---|---|---|---|---|---|---|
| dense_only | 82.45 | 82.70 | 85.69 | +3.24 | 0.1031 | 29.9% |
| ifp_top1 | 80.26 | 80.98 | 83.14 | +2.88 | 0.1031 | 29.9% |

## 6. 与历史方案对照（宏平均 Dice）

| 方案 | dense_only | dense_top1 | ifp_top1 | gt_point |
|---|---|---|---|---|
| Control | — | — | 81.49 | 86.76 |
| Exp3B_2 | 82.73 | 82.29 | 81.20 | 85.48 |
| Wave 5 Exp5A（未修复） | 79.55 | 81.52 | 80.44 | 84.04 |
| **Exp5Fix_A** | **81.88** | **83.34** | **82.23** | **87.48** |
| **Exp5Fix_B** | **82.45** | **81.09** | **80.26** | **85.87** |

## 7. 解读

1. **Bug 修复的净效应**：`dense_only` 81.88，相对未修复的 Wave 5（79.55）+2.33 pp，相对 Exp3B_2 -0.85 pp。
2. **训练稳定性**：验证峰值出现在 epoch 12；若峰值不再固定在 epoch 2 且末轮回落幅度收窄，说明 Teacher 干净提示与正确翻转确实修复了早期崩塌。
3. **点路径**：`ifp_top1` 与 `dense_top1` 的差值反映点/密集通道是否重新对齐。
4. **Module ② 单独效应**：只训练 132,868 参数，`dense_only` 82.45（vs Exp3B_2 -0.28 pp）。
5. **IoU 头值不值**：`dense_only` 下 mm_oracle 比单 mask 高 +3.24 pp（多粒度上限），mm_iou 实际拿到 +0.25 pp；头 MAE 0.1031、选对率 29.9%。两者差距即 133K 校准头尚未学会的部分。

## 8. 局限与下一步

- 单 seed；±0.30 pp 内不作优劣判断。
- 双卡与他人共享，如触发 adapter 的 OOM 降批，A/B 的 batch 可能不同（见 effective_config）。
- 下一步：若 A 仍低于 Exp3B_2，逐个开关做消融（仅 TTA / 仅 CP / 仅 geom），并固定早停；若 B 的 mm_oracle 明显高于单 mask 而 mm_iou 拿不到，考虑用更大权重或 GT+伪标签联合校准 IoU 头。

## 9. 产物

| 路径 | 内容 |
|---|---|
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/exp5fix_a_ssl_fixed/best_model.pth` | Exp5Fix_A 权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/exp5fix_b_multimask_iou/best_model.pth` | Exp5Fix_B 权重 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/eval_exp5fix_a/summary_w5f.json` | A 的 5 模式汇总 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/eval_exp5fix_b/summary_w5f.json` | B 的 5 模式 + mm_iou/mm_oracle |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/aggregate_wave5fix.json` | 配对比较与最终汇总 |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/wave5fix_duetsam.diff` | Wave 5→Fix 完整源码 diff |
| `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave5fix_20261213/smoke_wave5fix.json` | 冒烟断言结果 |
