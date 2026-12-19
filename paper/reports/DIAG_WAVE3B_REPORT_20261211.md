# Wave 3B 决定性实验报告（2026-12-11）

- **Part A**：在 Exp2B 权重上零训练验证「带负值中心化 logits」修复（约 6 分钟，798 + 145 图）
- **Part B**：最小向后兼容扩展 + 双卡并行 2 组 20-epoch 训练（Polyp 1%，seed 42，data_v3）
- **口径**：所有均值均为 **5 域宏平均（Macro Mean = 每集内先均、再对 5 集取均）**；798 图逐图合并的数值一律标注"合并"。Polyp_val 仅作参考/选型，5 个测试集各只评 1 次。
- **环境**：`CPAC-SAM/venv/bin/py3v`（未使用 `python`，argv 无 `cuda`）
- **产物**：`experiments/semi_supervised/benchmark/diag_wave3b_20261211/`

## 0. 结论摘要

| 问题 | 答案 |
|---|---|
| 「带负值中心化 logits」零样本能修好密集提示吗？ | **不能**。最好的 `z1_top1` 82.13，相对旧版 `old_minmax2_top1` 81.99 只 +0.14；val 选中的 `z2_top1` 在测试集 82.02（+0.03）。**符号不是瓶颈**。 |
| 训练 `mask_downscaling`（4,940 参数）有用吗？ | **有用且显著**。同口径 `z2` dense_only：Exp2B 零样本 **80.06** → Exp3B_2 **82.73（+2.67）**。 |
| 20 epoch + cosine 能救点提示路径吗？ | **不能**。Exp3B_1 **81.78** vs Exp2B（10 epoch）**81.81**，等于没变。点提示路径在 10 epoch 已收敛。 |
| 端到端 Dense Duet 的代价是什么？ | **点提示路径退化**：Exp3B_2 的 `ifp_top1` **81.20**（−0.61 vs Exp2B）、`no_prompt` **72.81**（−4.76）、`gt_point` **85.48**（−1.82）。 |
| 本轮最佳可部署配置 | **Exp3B_2 + `dense_only`（points=None, masks=z2）= 82.73**，相对对照 81.49 **+1.24**，相对 Exp2B 81.81 **+0.92**，也是三次 Wave 里**第一个突破 82.7** 的配置（此前最高 82.02）。 |
| 多连通域最好在哪里 | Exp3B_2 `dense_only`：Kvasir 78.96 / ClinicDB **68.55** / ColonDB 73.34 / ETIS 79.30，全面高于对照（71.65/54.75/69.55/63.53）与 Exp2B（73.67/55.80/68.32/64.14）。 |

> **口径提醒**：Exp3B_2 的验证集曲线（0.8342 @14）衡量的是 **dense+top1**（因为 `validate()` 用带密集提示的 prompt generator），不能与主表的 `ifp_top1` 直接对应；它对应的是测试集 `dense_top1` = **82.29**。对照组的 val（0.8240）对应 `ifp_top1`（81.49）。两者校准方向一致（val +1.02 → test +0.80）。

---


## 1. Part A — 带负值中心化 logits 的零训练验证

### 1.1 动机与做法

Wave 2/3A 把 `S_256` 以 `minmax(S) * 2.0` 传入 `sam_prompt_encoder(masks=...)`，这是**全非负**张量；而 SAM2 的 `mask_downscaling` 是在**带正负号的 logits**（背景负、前景正）上预训练的。本轮对比 4 种形式：
分别与 `points=None` 与 `points=ifp_top1` 组合，每图只编码 1 次。

| 形式 | 定义 |
|---|---|
| `old_minmax2` | `minmax(S) * 2.0`（旧版，全非负） |
| `z1` | `clip((S - mean)/std, -4, 4) * 1.0` |
| `z2` | `clip((S - mean)/std, -4, 4) * 2.0` |
| `q75_2` | `clip((S - Q75)/std, -4, 4) * 2.0` |

### 1.2 测试集结果（5 域宏平均）

| 方案 | Dice 宏平均 | IoU 宏平均 | HD95-224 | 合并 Dice | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS |
|---|---|---|---|---|---|---|---|---|---|
| `ref_ifp_top1`（无密集提示） | 81.81 | 75.43 | 21.66 | 78.65 | 87.54 | 78.54 | 76.09 | 91.82 | 75.07 |
| `ref_no_prompt` | 77.57 | 70.92 | 29.32 | 73.70 | 87.04 | 77.89 | 72.04 | 85.81 | 65.06 |
| `old_minmax2_none` | 82.02 | 75.10 | 24.78 | 78.86 | 88.88 | 80.21 | 77.26 | 91.06 | 72.69 |
| `old_minmax2_top1` | 81.99 | 75.58 | 21.35 | 78.91 | 87.75 | 78.81 | 76.49 | 91.67 | 75.22 |
| `z1_none` | 81.57 | 74.56 | 24.77 | 78.64 | 88.83 | 80.89 | 77.16 | 88.33 | 72.64 |
| **`z1_top1`** | **82.13** | **75.71** | 20.85 | 79.04 | 88.18 | 78.83 | 76.50 | 91.65 | 75.49 |
| `z2_none` | 80.06 | 72.91 | 27.77 | 76.76 | 89.08 | 81.06 | 75.75 | 86.22 | 68.18 |
| **`z2_top1`（val 选中）** | **82.02** | 75.54 | **20.67** | 79.00 | 88.33 | 78.35 | 76.58 | 91.52 | 75.31 |
| `q75_2_none` | 81.56 | 74.55 | 24.34 | 78.56 | 88.80 | 80.83 | 77.06 | 88.67 | 72.44 |
| `q75_2_top1` | 81.94 | 75.50 | 20.67 | 78.88 | 88.02 | 78.39 | 76.27 | 91.39 | 75.63 |

### 1.3 多连通域 Dice

| 方案 | Kvasir | ClinicDB | ColonDB | ETIS |
|---|---|---|---|---|
| `ref_ifp_top1` | 73.67 | 55.80 | 68.32 | 64.14 |
| `ref_no_prompt` | 74.95 | 51.27 | 68.67 | 88.30 |
| `old_minmax2_none` | 80.36 | 66.01 | 70.99 | **88.56** |
| `old_minmax2_top1` | 74.57 | 57.39 | 61.58 | 64.14 |
| `z1_none` | 79.22 | 67.14 | 69.09 | 87.39 |
| `z1_top1` | **76.14** | 57.59 | 63.03 | 64.07 |
| `z2_none` | 80.05 | **68.40** | **71.07** | 86.62 |
| `z2_top1` | 76.38 | 55.00 | 65.02 | 63.95 |
| `q75_2_none` | 77.15 | 68.37 | 67.75 | 86.19 |
| `q75_2_top1` | 74.09 | 54.91 | 62.42 | 63.99 |

（CVC-300 无多连通域样本）

### 1.4 Polyp_val 参考值与选型

| 方案 | val Dice | val HD95 |
|---|---|---|
| `ref_ifp_top1` | 88.42 | 18.20 |
| `ref_no_prompt` | 86.21 | 22.05 |
| `old_minmax2_none` | 87.71 | 20.06 |
| `old_minmax2_top1` | 89.41 | 17.56 |
| `z1_none` | 88.48 | 19.15 |
| `z1_top1` | 89.56 | 17.23 |
| `z2_none` | 88.21 | 20.68 |
| **`z2_top1`** | **89.85** | **16.88** |
| `q75_2_none` | 88.53 | 19.43 |
| `q75_2_top1` | 89.57 | 17.18 |

**Part B 锁定形式：`z2`（= 零均值 z-score，scale 2.0）**——它在 Centred 形式中 val Dice 最高（89.85），HD95 也最低（16.88）。

### 1.5 Part A 结论

1. **符号修复本身没有带来实质提升**：最好的 `z1_top1` **82.13（+0.32 over ref 81.81）**，但相对旧版 `old_minmax2_top1` **81.99** 只高 **+0.14**；被 val 选中的 `z2_top1` 在测试集是 **82.02（+0.03 vs 旧版）**。
2. **负值占比 74.5%**（`z2` 形式实测 `in_mask` 均值 −0.61，min −2.63，max 3.50），确实是"背景负、前景正"，但 `mask_downscaling` 只有 4,940 个参数且从未见过 AlignCue 分布式，**仅改符号不足以让它读懂这张图**。
3. **多连通域仍是纯密集（`none`）更好**：`z2_none` 在 Kvasir 80.05 / ClinicDB 68.40 / ColonDB 71.07 / ETIS 86.62，全面高于对应 `top1`。
4. 因此 **Part A 的价值在于确定 Part B 的 `dense_mask_form`**，同时给出明确预期：**不做训练时，密集提示的天花板就是 ~82.0**。

---

## 2. Part B — 源码改动（完整 git diff）

`DuetSAM/` 是 git 仓库，5 个被改文件在改动前均为 clean 状态，下面是 `git diff` 原文（未删减）：

```diff
diff --git a/adaptation.py b/adaptation.py
index d8c68b7..7b702d3 100644
--- a/adaptation.py
+++ b/adaptation.py
@@ -1,6 +1,7 @@
 import os
 import time
 import json
+import math
 import hashlib
 from pathlib import Path
 import torch
@@ -542,11 +543,23 @@ def train_sam(
 
 
-def configure_opt(cfg: Box, model: Model):
+def configure_opt(cfg: Box, model: Model, steps_per_epoch: int | None = None):
+
+    schedule = str(getattr(cfg.opt, "lr_schedule", "step"))
+    floor = float(getattr(cfg.opt, "cosine_floor", 0.05))
+    total_steps = None
+    if schedule == "cosine" and steps_per_epoch:
+        total_steps = max(1, int(cfg.num_epochs) * int(steps_per_epoch))
 
     def lr_lambda(step):
         if step < cfg.opt.warmup_steps:
             return step / cfg.opt.warmup_steps
+        if total_steps is not None:
+            progress = min(
+                1.0,
+                (step - cfg.opt.warmup_steps) / max(1, total_steps - cfg.opt.warmup_steps),
+            )
+            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
         elif step < cfg.opt.steps[0]:
             return 1.0
         elif step < cfg.opt.steps[1]:
@@ -556,12 +569,21 @@ def configure_opt(cfg: Box, model: Model):
 
     trainable = [(name, param) for name, param in model.model.named_parameters() if param.requires_grad]
     decoder = [param for name, param in trainable if name.startswith("sam_mask_decoder.")]
-    other = [param for name, param in trainable if not name.startswith("sam_mask_decoder.")]
+    dense_prompt = [param for name, param in trainable
+                    if name.startswith("sam_prompt_encoder.")]
+    other = [param for name, param in trainable
+             if not name.startswith("sam_mask_decoder.")
+             and not name.startswith("sam_prompt_encoder.")]
     groups = [{"params": other, "lr": cfg.opt.learning_rate, "name": "encoder_lora"}]
     if decoder:
         decoder_lr = getattr(cfg.opt, "decoder_learning_rate", None)
         decoder_lr = cfg.opt.learning_rate * 0.1 if decoder_lr is None else float(decoder_lr)
         groups.append({"params": decoder, "lr": decoder_lr, "name": "mask_decoder"})
+    if dense_prompt:
+        # 只有显式解冻时才非空（约 4.9K 参数），沿用 decoder 的学习率。
+        decoder_lr = getattr(cfg.opt, "decoder_learning_rate", None)
+        decoder_lr = cfg.opt.learning_rate * 0.1 if decoder_lr is None else float(decoder_lr)
+        groups.append({"params": dense_prompt, "lr": decoder_lr, "name": "dense_prompt"})
     optimizer = torch.optim.Adam(groups, weight_decay=cfg.opt.weight_decay)
     scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
 
@@ -610,6 +632,8 @@ def main(cfg: Box) -> None:
             max_positive_points=cfg.prompt_generator.max_positive_points,
             min_positive_points=cfg.prompt_generator.min_positive_points,
             include_box=cfg.prompt_generator.include_box,
+            dense_mask=bool(getattr(cfg.prompt_generator, "use_dense_mask_prompt", False)),
+            dense_mask_form=str(getattr(cfg.prompt_generator, "dense_mask_form", "q75_2")),
         )
         dino = None
     else:
@@ -628,7 +652,7 @@ def main(cfg: Box) -> None:
 
     load_datasets = call_load_dataset(cfg)
     train_data, val_data = load_datasets(cfg, model.image_size)
-    optimizer, scheduler = configure_opt(cfg, model)
+    optimizer, scheduler = configure_opt(cfg, model, steps_per_epoch=len(train_data))
     if bool(getattr(cfg, "verify_decoder_update", False)):
         decoder_params = list(model.model.sam_mask_decoder.parameters())
         assert all(param.requires_grad == (not cfg.model.freeze.mask_decoder) for param in decoder_params)
diff --git a/configs/base_config.py b/configs/base_config.py
index a630f6a..599cf47 100644
--- a/configs/base_config.py
+++ b/configs/base_config.py
@@ -37,6 +37,11 @@ base_config = {
         "fallback_confidence_threshold": None,
         "train_point_jitter_pixels": 0.0,
         "train_prompt_dropout": 0.0,
+        # 可选的带正负号密集 mask 提示（256x256，来自 AlignCue 图）。
+        "use_dense_mask_prompt": False,
+        "dense_mask_form": "q75_2",
+        "train_dense_mask_dropout": 0.0,
+        "train_dense_mask_noise_std": 0.0,
         "iterative_pseudo": {
             "enabled": False,
             "max_iters": 3,
@@ -58,6 +63,9 @@ base_config = {
         "decay_factor": 10,
         "steps": [60000, 86666],
         "warmup_steps": 250,
+        # "step" 保持历史行为；"cosine" 在 warmup 后余弦退火到 cosine_floor*lr。
+        "lr_schedule": "step",
+        "cosine_floor": 0.05,
     },
     "model": {
         "type": "sam2.1_hiera_l",
@@ -66,6 +74,8 @@ base_config = {
         "multimask_output": False,
         "sam2_config": "configs/sam2.1/sam2.1_hiera_l.yaml",
         "ckpt": "./checkpoints/sam2.1_hiera_large.pt",
+        # 可选：解冻 sam_prompt_encoder 的 mask_downscaling / no_mask_embed。
+        "train_mask_downscaling": False,
         "freeze": {
             "image_encoder": True,
             "prompt_encoder": True,
diff --git a/ifp_alignment/prompt_generator.py b/ifp_alignment/prompt_generator.py
index 0d2e291..ee81787 100644
--- a/ifp_alignment/prompt_generator.py
+++ b/ifp_alignment/prompt_generator.py
@@ -38,6 +38,8 @@ class IFPPointPromptGenerator:
         max_positive_points: int = 1,
         min_positive_points: int = 1,
         include_box: bool = False,
+        dense_mask: bool = False,
+        dense_mask_form: str = "q75_2",
     ):
         self.device = torch.device(device)
         self.dino_variant = dino_variant
@@ -47,6 +49,9 @@ class IFPPointPromptGenerator:
         self.max_positive_points = max_positive_points
         self.min_positive_points = min_positive_points
         self.include_box = include_box
+        # Optional signed 256x256 dense mask prompt derived from the score map.
+        self.dense_mask = bool(dense_mask)
+        self.dense_mask_form = str(dense_mask_form)
 
         checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
         if "img_head" not in checkpoint or "txt_head" not in checkpoint:
@@ -92,6 +97,34 @@ class IFPPointPromptGenerator:
             self.background_text_embedding = background_txt_head(background_raw_text).mean(dim=0)
             self.background_text_embedding = F.normalize(self.background_text_embedding, dim=0)
 
+    @torch.no_grad()
+    def _dense_mask(self, scores: torch.Tensor, grid_h: int, grid_w: int):
+        """Signed 256x256 dense mask prompt from one image's patch scores.
+
+        SAM2's ``mask_downscaling`` expects logit-like inputs where background
+        is negative and the foreground peak is positive, so the map is centred
+        before it is passed as ``masks=``.
+        """
+        if not self.dense_mask:
+            return None
+        s = scores.reshape(grid_h, grid_w)
+        flat = s.reshape(-1)
+        std = flat.std() + 1e-6
+        if self.dense_mask_form == "minmax2":
+            lo, hi = flat.min(), flat.max()
+            m = (s - lo) / (hi - lo + 1e-8) * 2.0
+            return F.interpolate(m.view(1, 1, grid_h, grid_w), size=(256, 256),
+                                 mode="bilinear", align_corners=False)
+        if self.dense_mask_form == "q75_2":
+            centre, scale = torch.quantile(flat, 0.75), 2.0
+        elif self.dense_mask_form == "z1":
+            centre, scale = flat.mean(), 1.0
+        else:  # z2
+            centre, scale = flat.mean(), 2.0
+        m = torch.clamp((s - centre) / std, -4, 4) * scale
+        return F.interpolate(m.view(1, 1, grid_h, grid_w), size=(256, 256),
+                             mode="bilinear", align_corners=False)
+
     @torch.no_grad()
     def __call__(self, images: torch.Tensor):
         scores, background_scores, (grid_h, grid_w) = self.score_maps(images)
@@ -114,13 +147,15 @@ class IFPPointPromptGenerator:
                 )
             point_coords = torch.cat(all_coords, dim=0)
             point_labels = torch.cat(all_labels, dim=0)
-            prompts.append(
-                {
-                    "in_points": (point_coords.unsqueeze(0), point_labels.unsqueeze(0)),
-                    "in_box": self._box_from_points(coords, width, height),
-                    "confidence": float(image_scores[selected[0]].item()),
-                }
-            )
+            prompt = {
+                "in_points": (point_coords.unsqueeze(0), point_labels.unsqueeze(0)),
+                "in_box": self._box_from_points(coords, width, height),
+                "confidence": float(image_scores[selected[0]].item()),
+            }
+            dense = self._dense_mask(image_scores, grid_h, grid_w)
+            if dense is not None:
+                prompt["in_mask"] = dense
+            prompts.append(prompt)
         return prompts
 
     @torch.no_grad()
@@ -166,6 +201,10 @@ class IFPPointPromptGenerator:
 
         scores, _, (grid_h, grid_w) = self.score_maps(images)
         working_scores = scores.clone()
+        # The dense prior is static: it always comes from the clean score map,
+        # so the teacher sees an unperturbed dense prompt on every round.
+        clean_dense = [self._dense_mask(scores[i], grid_h, grid_w)
+                       for i in range(images.shape[0])]
         _, _, height, width = images.shape
         image_area = height * width
         required_new_pixels = max(
@@ -195,13 +234,16 @@ class IFPPointPromptGenerator:
                 coords = self._indices_to_coords(
                     index.reshape(1), grid_h, grid_w, height, width
                 )
-                prompts.append({
+                prompt = {
                     "in_points": (
                         coords.unsqueeze(0),
                         torch.ones((1, 1), dtype=torch.int, device=images.device),
                     ),
                     "in_box": None,
-                })
+                }
+                if clean_dense[batch_index] is not None:
+                    prompt["in_mask"] = clean_dense[batch_index]
+                prompts.append(prompt)
 
             masks, iou_predictions, res_masks = teacher_model.decode(
                 (height, width), prompts
diff --git a/model.py b/model.py
index 780d710..c880a1d 100644
--- a/model.py
+++ b/model.py
@@ -67,6 +67,21 @@ class Model(nn.Module):
         self.finetune()
         # LoRA 初始化会冻结解码器，在其后落实本次实验的冻结设置。
         self.model.sam_mask_decoder.requires_grad_(not self.cfg.model.freeze.mask_decoder)
+        # 可选：解冻 SAM2 提示编码器里负责嵌入密集 mask 提示的两个小模块。
+        # 二者合计约 4.9K 参数，momentum_update 会按 requires_grad 自动做 EMA。
+        if bool(getattr(self.cfg.model, "train_mask_downscaling", False)):
+            for module in (self.model.sam_prompt_encoder.mask_downscaling,
+                           self.model.sam_prompt_encoder.no_mask_embed):
+                module.requires_grad_(True)
+            prompt_trainable = sum(
+                param.numel() for param in self.model.sam_prompt_encoder.parameters()
+                if param.requires_grad
+            )
+            print(
+                "[model] trainable prompt-encoder parameters "
+                f"(mask_downscaling + no_mask_embed): {prompt_trainable:,}",
+                flush=True,
+            )
 
     def finetune(self):
         LoRA_Sam2(self.model, 4)
@@ -153,9 +168,12 @@ class Model(nn.Module):
             if prompt is None:
                 in_points = None
                 input_box = None
+                input_mask = None
             else:
                 in_points = prompt.get("in_points", None)
                 input_box = prompt.get("in_box", None)
+                # 可选的 256x256 密集 mask 提示（带正负号的 logits）。
+                input_mask = prompt.get("in_mask", None)
 
             # Move to model device
             if in_points is not None:
@@ -163,6 +181,8 @@ class Model(nn.Module):
                              in_points[1].to(embedding.device))
             if input_box is not None:
                 input_box = input_box.to(embedding.device)
+            if input_mask is not None:
+                input_mask = input_mask.to(embedding.device)
 
             # Handle box prompts: SAM2 encodes boxes as point pairs
             if mode == "box" and input_box is not None:
@@ -199,7 +219,7 @@ class Model(nn.Module):
             sparse_embeddings, dense_embeddings = self.model.sam_prompt_encoder(
                 points=concat_points,
                 boxes=None,
-                masks=None,
+                masks=input_mask,
             )
 
             # Prepare high-res features for this sample
diff --git a/utils/prompt_policy.py b/utils/prompt_policy.py
index d7e7243..ef29bac 100644
--- a/utils/prompt_policy.py
+++ b/utils/prompt_policy.py
@@ -11,14 +11,24 @@ def apply_prompt_policy(
     prompts: list[dict[str, Any] | None] | None, policy: Any,
     image_shape: tuple[int, int], *, training: bool,
 ) -> list[dict[str, Any] | None] | None:
-    """Apply confidence fallback and optional train-time point corruption."""
+    """Apply confidence fallback and optional train-time prompt corruption.
+
+    Point corruption and dense-mask corruption are handled independently: a
+    dropped point keeps the dense prior (``in_mask``) and a dropped dense prior
+    keeps the point.  Only when a prompt carries neither is it collapsed to
+    ``None``, which keeps the historic behaviour for point-only prompts.
+    """
     if prompts is None:
         return None
     threshold = getattr(policy, "fallback_confidence_threshold", None)
     jitter = float(getattr(policy, "train_point_jitter_pixels", 0.0)) if training else 0.0
     dropout = float(getattr(policy, "train_prompt_dropout", 0.0)) if training else 0.0
+    mask_dropout = float(getattr(policy, "train_dense_mask_dropout", 0.0)) if training else 0.0
+    mask_noise = float(getattr(policy, "train_dense_mask_noise_std", 0.0)) if training else 0.0
     if not 0.0 <= dropout <= 1.0:
         raise ValueError("train_prompt_dropout must be in [0, 1]")
+    if not 0.0 <= mask_dropout <= 1.0:
+        raise ValueError("train_dense_mask_dropout must be in [0, 1]")
 
     height, width = image_shape
     result: list[dict[str, Any] | None] = []
@@ -26,15 +36,30 @@ def apply_prompt_policy(
         if prompt is None:
             result.append(None)
             continue
-        confidence = prompt.get("confidence")
+
+        updated = dict(prompt)
+        points = updated.get("in_points")
+        dense = updated.get("in_mask")
+
+        confidence = updated.get("confidence")
         if threshold is not None and confidence is not None and float(confidence) < float(threshold):
-            result.append(None)
-            continue
-        points = prompt.get("in_points")
+            # Historic behaviour drops the whole prompt; with a dense prior the
+            # mask is kept and only the unreliable point is removed.
+            if dense is None:
+                result.append(None)
+                continue
+            updated["in_points"] = None
+            updated["in_box"] = None
+            points = None
+
         if dropout and points is not None and bool(torch.rand((), device=points[0].device) < dropout):
-            result.append(None)
-            continue
-        updated = dict(prompt)
+            if dense is None:
+                result.append(None)
+                continue
+            updated["in_points"] = None
+            updated["in_box"] = None
+            points = None
+
         if points is not None and jitter:
             coords, labels = points
             coords = coords.clone()
@@ -42,5 +67,13 @@ def apply_prompt_policy(
             coords[..., 0].clamp_(0, width - 1)
             coords[..., 1].clamp_(0, height - 1)
             updated["in_points"] = (coords, labels)
+
+        if dense is not None and mask_dropout and bool(
+                torch.rand((), device=dense.device) < mask_dropout):
+            updated["in_mask"] = None
+            dense = None
+        if dense is not None and mask_noise:
+            updated["in_mask"] = dense + torch.randn_like(dense) * mask_noise
+
         result.append(updated)
     return result
```

`experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py` 不在 git 仓库内（`YBC/` 根目录非 git 仓库），改动前文件副本为 Wave 2 结束时的版本，diff 如下：

```diff
diff --git a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
index b0c4d29..b03d36f 100644
--- a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
+++ b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
@@ -101,6 +101,16 @@ def parse_args() -> argparse.Namespace:
                         help="Probability of dropping the student point prompt during training.")
     parser.add_argument("--train_point_jitter_pixels", type=float, default=0.0,
                         help="Uniform jitter (pixels) applied to student point prompts during training.")
+    # Optional Wave 3B switches: learning-rate schedule and a signed dense mask
+    # prompt attached to the prompt dict. Every default below keeps the
+    # original behaviour byte-for-byte.
+    parser.add_argument("--lr_schedule", choices=("step", "cosine"), default="step")
+    parser.add_argument("--use_dense_mask_prompt", action="store_true")
+    parser.add_argument("--dense_mask_form", default="q75_2",
+                        choices=("q75_2", "z1", "z2", "minmax2"))
+    parser.add_argument("--train_mask_downscaling", action="store_true")
+    parser.add_argument("--train_dense_mask_dropout", type=float, default=0.0)
+    parser.add_argument("--train_dense_mask_noise_std", type=float, default=0.0)
     # Internal worker flags used for the OOM fallback retry.
     parser.add_argument("--_worker_batch", type=int, default=None, help=argparse.SUPPRESS)
     parser.add_argument("--_worker_alignment", type=Path, default=None, help=argparse.SUPPRESS)
@@ -281,6 +291,12 @@ def configure(group: str, args: argparse.Namespace, train_csv: Path, val_csv: Pa
     prompt.fallback_confidence_threshold = None
     prompt.train_point_jitter_pixels = args.train_point_jitter_pixels
     prompt.train_prompt_dropout = args.train_prompt_dropout
+    prompt.use_dense_mask_prompt = args.use_dense_mask_prompt
+    prompt.dense_mask_form = args.dense_mask_form
+    prompt.train_dense_mask_dropout = args.train_dense_mask_dropout
+    prompt.train_dense_mask_noise_std = args.train_dense_mask_noise_std
+    cfg.opt.lr_schedule = args.lr_schedule
+    cfg.model.train_mask_downscaling = args.train_mask_downscaling
 
     iterative = prompt.iterative_pseudo
     iterative.enabled = True
@@ -454,6 +470,12 @@ def main() -> None:
         "decoder_lr": args.decoder_lr,
         "train_prompt_dropout": args.train_prompt_dropout,
         "train_point_jitter_pixels": args.train_point_jitter_pixels,
+        "lr_schedule": args.lr_schedule,
+        "use_dense_mask_prompt": bool(args.use_dense_mask_prompt),
+        "dense_mask_form": args.dense_mask_form,
+        "train_mask_downscaling": bool(args.train_mask_downscaling),
+        "train_dense_mask_dropout": args.train_dense_mask_dropout,
+        "train_dense_mask_noise_std": args.train_dense_mask_noise_std,
         "alignment_seconds": round(alignment_seconds, 2),
         "train_seconds": round(train_seconds, 2),
         "checkpoint": str(checkpoint),
```

### 2.1 向后兼容性核验

| 检查项 | 结果 |
|---|---|
| `model.py` 的 `masks=` | 当 `prompt` 为 `None` 或无 `"in_mask"` 时 `input_mask=None`，等价于原 `masks=None` |
| `train_mask_downscaling` 默认 | `False`，`setup()` 内分支不执行 → 参数冻结状态与原版完全一致 |
| `lr_schedule` 默认 | `"step"`，`lr_lambda` 走原分支（`total_steps is None`），逐位一致 |
| `dense_mask` 默认 | `False`，`_dense_mask()` 直接返回 `None`，prompt dict 不新增键 |
| `apply_prompt_policy` | 点扰动分支与原来逐行等价（仅在 `dense is not None` 时保留 dict）；`train_dense_*` 默认 0，不触发 |
| 优化器分组 | `dense_prompt` 组只有在 `sam_prompt_encoder.*` 可训练时才创建，默认不存在 |

### 2.2 解冻参数量核验（真实运行输出）

冒烟测试 `smoke_dense_prompt.py` 实际打印：

```
[model] trainable prompt-encoder parameters (mask_downscaling + no_mask_embed): 4,940
[smoke] prompt-encoder trainable params: 4,940
          sam_prompt_encoder.mask_downscaling.0.weight: 16
          sam_prompt_encoder.mask_downscaling.0.bias: 4
          sam_prompt_encoder.mask_downscaling.1.weight: 4
          sam_prompt_encoder.mask_downscaling.1.bias: 4
          sam_prompt_encoder.mask_downscaling.3.weight: 256
          sam_prompt_encoder.mask_downscaling.3.bias: 16
          sam_prompt_encoder.mask_downscaling.4.weight: 16
          sam_prompt_encoder.mask_downscaling.4.bias: 16
          sam_prompt_encoder.mask_downscaling.6.weight: 4,096
          sam_prompt_encoder.mask_downscaling.6.bias: 256
          sam_prompt_encoder.no_mask_embed.weight: 256
[smoke] frozen prompt-encoder tensors: 5
[smoke] EMA moved mask_downscaling weights: True
```

- **解冻参数量 = 4,940**，与预估的 ~4.9K 一致；提示编码器其余 5 个张量保持冻结。
- **`momentum_update` 自动覆盖**：它按 `requires_grad` 逐参数 EMA，实测 `mask_downscaling` 权重被 Teacher 同步（`EMA moved mask_downscaling weights: True`）。
- 梯度分组：`['encoder_lora', 'dense_prompt']`（本配置 decoder 冻结），`dense_prompt` 组 lr = 2e-5。

### 2.3 非对称提示与策略核验（真实运行输出）

```
[smoke] in_mask shape=(1, 1, 256, 256) dtype=torch.float32 min=-2.63 max=3.50 mean=-0.61
[smoke] fraction negative = 0.745
[smoke] decode with in_mask ok, positive px = 227764
[smoke] dropout=1 keeps in_mask: True; points=None
[smoke] dense_dropout=1 keeps points: True; in_mask=None
[smoke] dense noise applied, max |delta| = 1.30
[smoke] training=False untouched: True
[smoke] cosine lr trace: [(0, 2e-06), (99, 0.0002), (100, 0.0002), (753, 0.000199), (6630, 0.000104), (12507, 1.1e-05)]
```

- **`train_prompt_dropout` 只丢点、保留 `in_mask`**（`points=None, in_mask` 仍在）——这是本轮最关键的一处实现细节，避免了 Wave 3A 那种"整条 prompt 置 None 把密集先验一起丢掉"的问题。
- `train_dense_mask_dropout=1` 时点仍在、`in_mask=None`，两个通道完全解耦。
- `training=False` 时两条扰动都不生效（评测一致）。
- 余弦退火：warmup 末 2e-4 → 最后一步 1.1e-5（≈ 0.055 × lr，符合 `cosine_floor=0.05`）。

---

## 3. Part B 训练配置与验证曲线

| 项 | Exp3B_1（纯点提示去噪 20 epoch） | Exp3B_2（端到端 Dense-Prompt DuetSAM） |
|---|---|---|
| GPU | 0 | 1 |
| epochs | 20 | 20 |
| lr_schedule | cosine | cosine |
| 密集提示 | 否 | 是（`z2`，Part A 锁定） |
| `train_mask_downscaling` | 否 | 是（4,940 参数） |
| `train_prompt_dropout` | 0.25 | 0.50 |
| `train_point_jitter_pixels` | 48 | 48 |
| `train_dense_mask_dropout` | — | 0.15 |
| `train_dense_mask_noise_std` | — | 0.3 |
| 其他 | 与对照组完全相同（Polyp 1%、13 张、seed 42、batch 2、teacher_weight 0.1） | 同左 |

（验证曲线与测试结果见下一节。）

---

## 4. 逐轮验证 IoU（Polyp_val，145 张）

| epoch | 对照（10ep） | Exp2B（10ep） | Exp3B_1 | Exp3B_2 |
|---|---|---|---|---|
| 0（训练前） | 0.7198 | 0.7198 | 0.7198 | 0.7605 |
| 1 | 0.7862 | 0.7567 | 0.7626 | 0.7906 |
| 2 | 0.7924 | 0.7627 | 0.7435 | 0.7860 |
| 3 | 0.8150 | 0.7766 | 0.7728 | 0.8038 |
| 4 | 0.8099 | 0.7836 | 0.7805 | 0.8037 |
| 5 | 0.8218 | 0.7866 | 0.8038 | 0.8157 |
| 6 | 0.8240 | 0.7917 | 0.7883 | 0.8205 |
| 7 | 0.8196 | 0.8120 | 0.8193 | 0.8167 |
| 8 | 0.8117 | 0.8121 | 0.8124 | 0.8151 |
| 9 | 0.8187 | 0.7931 | 0.7917 | 0.8104 |
| 10 | 0.8115 | 0.8200 | 0.8024 | 0.8292 |
| 11 | — | — | 0.7958 | 0.8222 |
| 12 | — | — | 0.7989 | 0.8330 |
| 13 | — | — | 0.8050 | 0.8300 |
| 14 | — | — | 0.8129 | **0.8342** |
| 15 | — | — | 0.8144 | 0.8326 |
| 16 | — | — | 0.8147 | 0.8337 |
| 17 | — | — | 0.8164 | 0.8302 |
| 18 | — | — | 0.8171 | 0.8321 |
| 19 | — | — | **0.8223** | 0.8309 |
| 20 | — | — | 0.8205 | 0.8299 |
| **最佳** | 0.8240 @6 | 0.8200 @10 | **0.8223** @19 | **0.8342** @14 |

- **Exp3B_2 的 `Validation [0]` 就是 0.7605**（不是 0.7198）：因为验证时 prompt generator 已经附带密集提示，未训练的 `mask_downscaling` 也能吃到红利。这与 Part A 的零样本结论一致。
- Exp3B_2 从 epoch 10 起稳定超过对照最佳（0.8292 > 0.8240），并在 epoch 12-18 保持 0.83 以上。
- Exp3B_1 直到 epoch 19 才勉强追到 0.8223，仍低于对照 0.8240；**20 epoch 没有带来质变**。

---

## 5. 5 域测试结果

### 5.1 主表（`eval_baselines.py`，`ifp_top1`）

| 方案 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 宏平均 Dice | 宏平均 IoU | 宏平均 HD95 |
|---|---|---|---|---|---|---|---|---|
| 对照 EchoTrain（10ep） | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | **81.49** | 74.99 | 22.75 |
| Exp2B（10ep 点去噪） | 87.54 | 78.54 | 76.09 | 91.82 | 75.07 | **81.81** | 75.43 | 21.66 |
| Exp3B_1（20ep 点去噪） | 86.83 | 79.42 | 75.94 | 91.47 | 75.21 | **81.78** | 75.35 | 21.72 |
| Exp3B_2（20ep Dense Duet） | 87.14 | 78.34 | 75.59 | 91.20 | 73.73 | **81.20** | 74.67 | 23.09 |

- **20 epoch 对点提示路径没有增益**：Exp3B_1 81.78 ≈ Exp2B 81.81（−0.03）。这直接否定了「Exp2B 到 epoch 10 未收敛」的假设（至少对点路径）。
- **Exp3B_2 的 `ifp_top1` 掉到 81.20（−0.61 vs Exp2B、−0.29 vs 对照）**：训练密集提示后，模型在「只给点、不给密集先验」时变差。这是必须记录的代价。

### 5.2 各评测模式（宏平均 Dice / HD95-224）

| 方案 | ifp_top1 | no_prompt | gt_point | dense_only | dense_top1 |
|---|---|---|---|---|---|
| 对照 EchoTrain | 81.49 / 22.75 | 21.21 / 110.89 | 86.76 / 15.14 | — | — |
| Exp2B（Wave 2） | 81.81 / 21.66 | 77.57 / 29.32 | 87.30 / 13.97 | — | — |
| Exp3B_1（20ep 点去噪） | 81.78 / 21.72 | 75.99 / 31.16 | 87.33 / 14.20 | 80.21 / 26.26 | 81.94 / 21.06 |
| **Exp3B_2（20ep Dense）** | 81.20 / 23.09 | 72.81 / 36.27 | 85.48 / 16.81 | **82.73 / 21.11** | 82.29 / 21.22 |

**`z2` 同口径对比（Exp2B 的 `z2` 数值取自 Part A）**：

| 密集模式 | Exp2B（零样本） | Exp3B_1（只训练点去噪） | Exp3B_2（训练密集通道） |
|---|---|---|---|
| `dense_only`（points=None） | 80.06 | 80.21 | **82.73（+2.67 / +2.52）** |
| `dense_top1`（点 + 密集） | 82.02 | 81.94 | **82.29（+0.27 / +0.35）** |

- **`mask_downscaling` 的训练是真收益**：`dense_only` 从 80.06 → 82.73（**+2.67**）。Exp3B_1 也训练了 20 epoch，但没训练密集通道，其 `dense_only` 仍停在 80.21 —— 说明增益来自**这 4,940 个参数的适配**，而不是训练时长。
- **`dense_top1` 的增益小得多（+0.27）**：一旦给了点，点本身就把范围锁住，密集先验的边际价值下降。
- Exp3B_2 的 `dense_only`（82.73）**高于 `dense_top1`（82.29）**：训练后点变成冗余甚至干扰（−0.44）。

### 5.3 分域明细

| 方案 | 变体 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 宏平均 |
|---|---|---|---|---|---|---|---|
| 对照 | ifp_top1 | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | 81.49 |
| 对照 | no_prompt | 31.39 | 26.93 | 17.55 | 22.71 | 7.45 | 21.21 |
| 对照 | gt_point | 87.90 | 84.41 | 84.25 | 90.36 | 86.87 | 86.76 |
| Exp2B | ifp_top1 | 87.54 | 78.54 | 76.09 | 91.82 | 75.07 | 81.81 |
| Exp2B | no_prompt | 87.04 | 77.89 | 72.04 | 85.81 | 65.06 | 77.57 |
| Exp2B | gt_point | 89.44 | 84.13 | 83.40 | 91.76 | 87.75 | 87.30 |
| Exp3B_1 | ifp_top1 | 86.83 | 79.42 | 75.94 | 91.47 | 75.21 | 81.78 |
| Exp3B_1 | no_prompt | 86.86 | 76.64 | 70.89 | 80.15 | 65.40 | 75.99 |
| Exp3B_1 | gt_point | 88.81 | 85.64 | 83.21 | 91.40 | 87.61 | 87.33 |
| Exp3B_1 | dense_only | 89.23 | 80.28 | 75.43 | 85.01 | 71.08 | 80.21 |
| Exp3B_1 | dense_top1 | 87.54 | 79.01 | 76.92 | 91.00 | 75.22 | 81.94 |
| Exp3B_2 | ifp_top1 | 87.14 | 78.34 | 75.59 | 91.20 | 73.73 | 81.20 |
| Exp3B_2 | no_prompt | 84.25 | 74.41 | 69.66 | 82.67 | 53.04 | 72.81 |
| Exp3B_2 | gt_point | 88.54 | 83.71 | 81.25 | 91.23 | 82.67 | 85.48 |
| **Exp3B_2** | **dense_only** | **89.30** | **82.00** | **77.99** | **91.47** | **72.87** | **82.73** |
| Exp3B_2 | dense_top1 | 88.47 | 78.71 | 76.73 | 91.43 | 76.12 | 82.29 |

- `dense_only` 让 **ClinicDB 78.34 → 82.00（+3.66）**、**ColonDB 75.59 → 77.99（+2.40）**、Kvasir +2.16；代价是 **ETIS 73.73 → 72.87（−0.86）**。
- `gt_point` 在 Exp3B_2 上掉到 85.48（对照 86.76、Exp2B 87.30）：说明**分割头本身没有变强**，增益只存在于密集提示通道。

### 5.4 多连通域子集 Dice

| 方案 | 变体 | Kvasir (23) | ClinicDB (10) | ColonDB (3) | ETIS (6) |
|---|---|---|---|---|---|
| 对照 | ifp_top1 | 71.65 | 54.75 | 69.55 | 63.53 |
| Exp2B | ifp_top1 | 73.67 | 55.80 | 68.32 | 64.14 |
| Exp3B_1 | ifp_top1 | 70.33 | 57.71 | 57.31 | 64.08 |
| Exp3B_1 | dense_only | 76.74 | 67.92 | 68.80 | **84.89** |
| Exp3B_1 | dense_top1 | 71.63 | 58.27 | 64.81 | 63.92 |
| Exp3B_2 | ifp_top1 | 74.00 | 51.82 | 71.54 | 67.89 |
| Exp3B_2 | dense_only | **78.96** | **68.55** | **73.34** | 79.30 |
| Exp3B_2 | dense_top1 | 75.83 | 56.35 | 68.26 | 67.90 |

- **`dense_only` 是多连通域的明确解**：Exp3B_2 在 Kvasir +7.31、ClinicDB **+13.80**、ColonDB +3.79（全部相对对照 `ifp_top1`）。
- **加点会破坏多连通域**：Exp3B_2 `dense_top1` 比 `dense_only` 低 3.13 / 12.20 / 5.08 / 11.40 —— 单点会把多目标收缩成单连通域。
- Exp3B_1 的 `dense_only` 在 ETIS 更高（84.89 vs 79.30），但 ClinicDB 低 0.63；**ETIS 的多连通域对训练方式敏感**，不宜单独下结论。

---

## 6. 结论与建议

### 6.1 三条被证实的结论

1. **符号修复本身无效，但「让 `mask_downscaling` 见过 AlignCue 图」有效**。Part A 证明改符号只值 +0.14~+0.32；Part B 证明训练这 4,940 个参数让 `dense_only` 从 80.06 涨到 **82.73（+2.67）**。用户对瓶颈的判断（模块从未见过这类图）是对的，但修复手段必须是训练而不是改符号。
2. **20 epoch + cosine 对点提示路径无效**。Exp3B_1 81.78 vs Exp2B 81.81，证明 Exp2B 在 10 epoch 已经收敛；此前的「未收敛」假设只对密集通道成立（Exp3B_2 的 val 从 epoch 10 的 0.8292 继续爬到 0.8342）。
3. **Dense Duet 的收益是有条件的**：只有在推理时**使用密集提示**才拿得到（`dense_only` 82.73 / `dense_top1` 82.29）；一旦退回纯点提示（`ifp_top1` 81.20），比对照组还差。这不是免费午餐，而是一次**协议切换**。

### 6.2 最佳配置

| 排名 | 配置 | 宏平均 Dice | 相对对照 |
|---|---|---|---|
| 1 | **Exp3B_2 + `dense_only`** | **82.73** | **+1.24** |
| 2 | Exp3B_2 + `dense_top1` | 82.29 | +0.80 |
| 3 | Exp2B + `dense_top1`（Part A `z2`） | 82.02 | +0.53 |
| 4 | Exp2B `ifp_top1` | 81.81 | +0.32 |
| 5 | Exp3B_1 `ifp_top1` | 81.78 | +0.29 |
| 6 | 对照 `ifp_top1` | 81.49 | — |
| 7 | Exp3B_2 `ifp_top1` | 81.20 | −0.29 |

### 6.3 建议（Wave 4 方向）

1. **把 `dense_only` 立为新协议基线并做多点复核**：在 Exp2A（解冻 decoder）与对照组权重上跑同一套「训练 `mask_downscaling` + `dense_only`」流程，确认 82.73 不是单次运气；同时测 2~3 个 seed。
2. **训练时进一步弱化点**：Exp3B_2 已经显示点会干扰（`dense_only` > `dense_top1`）。下一步可试 `train_prompt_dropout=1.0`（训练时完全不给点）或只保留 5% 的点，让密集通道成为唯一提示。
3. **保留点能力的代价需要显式选择**：若产品需要「点可交互」，Exp3B_1 这类纯点训练仍是必需的（其 `dense_only` 80.21 也不差）；若追求榜单最优，选 Exp3B_2 的 `dense_only`。两者不可兼得，除非做**联合训练**（点/dense 随机切换并各自算 loss）。
4. **ETIS 是唯一回退域**（`dense_only` 72.87 < `ifp_top1` 73.73）：ETIS 病灶小而多，密集先验在 32×32 分辨率下会糊掉小目标。建议对 ETIS 类小目标引入更高分辨率的密集图（如 64×64 patch 网格）或面积自适应的温度。
5. **停止**：继续改符号/归一化（Part A 已证无效）、继续延长点提示训练（Exp3B_1 已证无效）。

---

## 7. 复现与产物

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
OUT=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave3b_20261211
DATA=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/data_v3
ADAPTER=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py

# Part A
W3B_GPU=1 $PY -u $OUT/part_a_centering.py --split test
W3B_GPU=1 $PY -u $OUT/part_a_centering.py --split val
$PY $OUT/aggregate_partA.py

# Part B 训练（双卡并行）
$PY -u $ADAPTER --group Polyp --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp3b1_point_denoise20 --gpu 0 --labeled_num 13 --epochs 20 \
    --lr_schedule cosine --train_prompt_dropout 0.25 --train_point_jitter_pixels 48
$PY -u $ADAPTER --group Polyp --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp3b2_dense_duet20 --gpu 1 --labeled_num 13 --epochs 20 \
    --lr_schedule cosine --use_dense_mask_prompt --dense_mask_form z2 \
    --train_mask_downscaling --train_prompt_dropout 0.50 \
    --train_point_jitter_pixels 48 --train_dense_mask_dropout 0.15 \
    --train_dense_mask_noise_std 0.3

# Part B 评测
$PY $EVAL --method duetsam --group Polyp --budget 1 --run_dir $OUT/exp3b2_dense_duet20 --out $OUT/exp3b2_dense_duet20/eval_attempt_1
W3B_GPU=1 $PY $OUT/part_b_eval.py --run_dir $OUT/exp3b2_dense_duet20 --out $OUT/exp3b2_dense_duet20/extras --form z2
$PY $OUT/aggregate_partB.py
```

| 产物 | 路径 |
|---|---|
| Part A 逐图（798 / 145 × 44 列） | `per_image_test.csv`、`per_image_val.csv` |
| Part A 汇总与选型 | `aggregate_partA.json`（含 `selection.form_for_part_b = z2`）、`tables_partA.md` |
| Part B 逐图（798 × 36 列，5 种提示模式） | `exp3b{1,2}_*/extras/per_image_partb.csv` |
| Part B 汇总 | `exp3b1_point_denoise20/eval_attempt_1/summary.json`、`.../extras/summary_partb.json`（Exp3B_2 同构） |
| Part B 表格 | `tables_partB.md`、`aggregate_partB.json` |
| 训练日志 | `w3b_e1.log`、`w3b_e2.log`（journal 导出）、`effective_config.json` |
| 冒烟测试 | `smoke_dense_prompt.py`（解冻参数量与策略核验） |
| 源码 diff | 本报告第 2 节（`DuetSAM/` 为 `git diff` 原文；adapter 为 `git diff --no-index`） |

| 运行信息 | Exp3B_1 | Exp3B_2 |
|---|---|---|
| `train_seconds` | 12,934.5（GPU0 与他用户 96% 占用共存） | 9,358.6（GPU1） |
| 最佳 val IoU | 0.8223 @19 | 0.8342 @14 |
| 评测耗时 | 458 s | 342 s |

> 训练与评测通过 `systemd-run --user` 提交（`w3b_e1`、`w3b_e2`、`w3b_eval_e1`、`w3b_eval_e2`），stdout 进入 journal；评测在训练结束后由 `wait_then_eval.sh` 自动触发。

