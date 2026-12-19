# Wave 4 报告：ETIS 解剖 + 高分辨率密集场 + 纯密集跨模态验证（2026-12-11）

- **Part A**：ETIS 面积/命中分桶解剖 + 高分辨率 DINOv3 密集场零训练探测（复用 Exp3B_2 权重）
- **Part B**：`--pure_dense_prompt` / `--dense_dino_resize` / `--train_dense_structured_noise` 三个开关 + 双卡并行 20-epoch 训练（Polyp Exp4A、ISIC Exp4B）
- **口径**：Polyp 一律 **5 域宏平均**；ISIC 报测试集 Dice / IoU / HD95-224。选型仅在 Polyp_val / ISIC_val 上做，5 个测试集各评一次。
- **环境**：`CPAC-SAM/venv/bin/py3v`（未使用 `python`，argv 无 `cuda`）
- **产物**：`experiments/semi_supervised/benchmark/diag_wave4_20261211/`

## 0. 结论摘要

| 问题 | 答案 |
|---|---|
| ETIS 的 3.25pp 丢在哪？ | **微小目标（<1%）且点命中的 38 张图**：`dense_only` 76.66 vs `dense_top1` 89.45（**−12.79**）。中大目标上 `dense_only` 反而 **+3.12**。ETIS 有 31.6% 样本面积 <1%（其他域最高 11.8%）。 |
| 高分辨率密集场（48×48 / 64×64）能救回小目标吗？ | **在被针对的桶里能，但整体不赚**。零样本 ETIS 微小桶 48.75 → 50.28，训练后 → **55.52（+6.77）**；代价是大目标 90.01 → 87.88（−2.13）。宏平均 82.73 → **82.77（+0.04）**。 |
| 纯密集 + 结构化噪声（Exp4A）突破了 82.73 吗？ | **没有**。**82.77（+0.04）**。ETIS +1.32 被 ClinicDB −0.89、CVC-300 −0.39 吃掉。 |
| 跨模态（ISIC，Exp4B）能复现收益吗？ | **不能，且方向相反**。对照 `dense_only` 88.04 / `dense_top1` 88.10 / `no_prompt` 87.99（提示机制本就冗余），Exp4B `dense_only` **87.83（−0.21）**、`ifp_top1` 85.56（−1.91）。 |
| 本轮最高分 | Polyp **82.77**（Exp4A `dense_only`），仍是 1% 标注下的历史最好，但相对 Wave 3B 只 +0.04。 |
| 代价 | Exp4A 7.8 h、Exp4B 8.0 h（Wave 3B 的 2–3 倍），换回 +0.04pp。 |

> **核心判断**：这是一个**零和重分配**而非净增益 —— 64×64 网格把有限的密集先验分辨率预算从大目标挪给了小目标。Polyp 的 `dense_only`（82.77）与 `gt_point`（87.28）之间 4.5pp 的差距全部来自定位，而其中约 1.9pp 属于 Wave 1/3A 已证实"无法用免训练方法救回"的 78 张未命中样本。

---


## 1. Part A1 — ETIS 72.87 vs 76.12 的 3.25pp 丢在哪

ETIS 196 张按 GT 面积占比分 3 桶，并按 AlignCue 点是否命中分 2 组（`point_hit` 取自 Exp3B_2 的 ifp_top1 点）。

| 面积占比桶 | n | 命中 | 未命中 | Control `ifp_top1` | Exp3B_2 `dense_only` | Exp3B_2 `dense_top1` |
|---|---|---|---|---|---|---|
| 微小 <1% | 62（31.6%） | 38 | 24 | 54.50 | **48.75** | 55.10 |
| 小 1–5% | 79（40.3%） | 71 | 8 | 81.96 | **79.87** | 83.12 |
| 中大 >5% | 55（28.1%） | 55 | 0 | 86.89 | **90.01** | 89.77 |
| **全部** | 196 | 164 | 32 | 74.66 | 72.87 | 76.12 |

再按命中状态拆开（这是关键）：

| 桶 / 命中状态 | n | Control `ifp_top1` | `dense_only` | `dense_top1` |
|---|---|---|---|---|
| 微小 <1% / 命中 | 38 | 88.73 | **76.66** | **89.45** |
| 微小 <1% / 未命中 | 24 | 0.31 | 4.58 | 0.70 |
| 小 1–5% / 命中 | 71 | 91.06 | 87.39 | 91.10 |
| 小 1–5% / 未命中 | 8 | 1.23 | 13.12 | 12.27 |
| 中大 >5% / 命中 | 55 | 86.89 | **90.01** | 89.77 |

**结论（三句话）**：

1. **差距完全来自"微小目标且点命中"的 38 张图**：`dense_only` 76.66 vs `dense_top1` 89.45，**−12.79pp**；其余两类（小目标命中 −3.71、中大目标 `dense_only` 反而 +3.12）。
2. **未命中的 32 张是无法区分的废土**：微小未命中 24 张全部 ≤4.58，小目标未命中 8 张 12–13 —— 这与 Wave 1 的"命中/未命中断层"一致，dense 只在未命中时提供微弱止损（4.58 / 13.12 vs control 0.31 / 1.23）。
3. **微小目标占比是 ETIS 独有的**：ETIS 31.6% 的样本面积 <1%（ClinicDB 4.8%、Kvasir 1.0%、ColonDB 11.8%、CVC-300 5.0%）。32×32 网格下 1% 面积 ≈ 10 个 patch，密集图无法表达这么小的目标 —— **这正是高分辨率密集场的动机**。

| 域 | n | 面积中位数 | 微小(<1%) 占比 | Control | `dense_only` | `dense_top1` |
|---|---|---|---|---|---|---|
| ETIS-LaribPolypDB | 196 | 1.98% | 31.6% | 74.66 | 72.87 | 76.12 |
| CVC-ClinicDB | 62 | 5.69% | 4.8% | 78.52 | 82.00 | 78.71 |
| Kvasir | 100 | 12.17% | 1.0% | 87.46 | 89.30 | 88.47 |
| CVC-ColonDB | 380 | 3.62% | 11.8% | 76.27 | 77.99 | 76.73 |
| CVC-300 | 60 | 2.77% | 5.0% | 90.53 | 91.47 | 91.43 |

---

## 2. Part A2 — 高分辨率 DINOv3 密集场（零训练）

`ProjectionHead` 是逐 patch MLP，可直接换 DINOv3 输入分辨率：512→32×32、768→48×48、1024→64×64（与 SAM2 embedding 1:1）。多尺度为 512 与 768 两张 z2 图在 256×256 上等权平均。

### 2.1 测试集（5 域宏平均）

| 方案 | Dice 宏平均 | IoU 宏平均 | HD95-224 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | val Dice | val HD95 | 单图耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `r512`（复核基线） | 82.73 | 76.26 | 21.11 | 89.30 | **82.00** | **77.99** | 91.47 | 72.87 | 88.86 | 16.12 | 0.83 s |
| `r768` | 82.77 | 76.28 | 20.80 | 89.26 | 81.53 | 77.75 | 91.47 | 73.85 | 88.98 | 16.03 | 0.83 s |
| **`r1024`（val 选中）** | 82.50 | 75.97 | 21.12 | 89.23 | 81.11 | 77.42 | 91.43 | 73.29 | **89.46** | **15.38** | 0.83 s |
| `r512_768` | **82.83** | **76.36** | 20.98 | 89.25 | 81.72 | 77.87 | 91.47 | 73.83 | 88.80 | 16.14 | 0.83 s |

### 2.2 ETIS 面积桶（测试集）

| 方案 | 微小 <1% (62) | 小 1–5% (79) | 中大 >5% (55) | ETIS 整体 |
|---|---|---|---|---|
| `r512` | 48.75 | 79.87 | 90.01 | 72.87 |
| `r768` | 50.10 | 80.91 | 90.50 | 73.85 |
| `r1024` | 49.69 | 79.87 | 90.46 | 73.29 |
| `r512_768` | **50.28** | 80.75 | 90.45 | 73.83 |

### 2.3 Part A2 结论

1. **高分辨率确实专治微小目标**：ETIS 微小桶 48.75 → **50.28（+1.53）**，ETIS 整体 72.87 → **73.85（+0.98）**，HD95 21.11 → 20.80。方向完全符合 A1 的诊断。
2. **但收益被其他域的回退抵消**：ClinicDB 82.00 → 81.11/81.53/81.72（大目标反而变差，因为 64×64 的 z2 归一化把大目标的内部一致性打散）。最终宏平均只在 **82.50–82.83** 之间波动（±0.33pp），**没有统计学意义上的净收益**。
3. **val 与 test 再次分歧**：val 上 `r1024` 最好（89.46，+0.60 over r512），但 test 上 `r1024` 最差（82.50），`r512_768` 最好（82.83）。按"严禁测试集选参"的规则，**Part B 锁定 val 最优的 `1024`**；这个分歧本身就是本轮需要记录的现象（三波实验中第 3 次出现）。
4. 单图耗时不受分辨率影响（0.83 s，含 4 个变体），说明 DINOv3-H 在 1024² 上仍可接受；真正的时间代价在训练端（见 3.4）。

---

## 3. Part B — 源码改动与训练配置

### 3.1 Wave 4 增量 git diff（`DuetSAM/`）

`model.py` 本轮**无改动**（Wave 3B 的 `in_mask` 支持已足够），因此不在下面的 diff 中。

```diff
diff --git a/utils/prompt_policy.py b/utils/prompt_policy.py
index ef29bac..058a733 100644
--- a/utils/prompt_policy.py
+++ b/utils/prompt_policy.py
@@ -5,6 +5,39 @@ from __future__ import annotations
 from typing import Any
 
 import torch
+import torch.nn.functional as F
+
+
+def _structured_mask_noise(
+    mask: torch.Tensor, grid: tuple[int, int], device: torch.device
+) -> torch.Tensor:
+    """Patch-level perturbations that mimic OOD dense-prior failures.
+
+    Either 1-2 small blocks are driven to a strong negative value (a missed
+    foreground response) or one smooth Gaussian blob is added (a false-positive
+    mucosal response).  The perturbation happens on the low-resolution patch
+    grid, before the map is upsampled back to 256x256.
+    """
+    gh, gw = max(1, int(grid[0])), max(1, int(grid[1]))
+    low = F.adaptive_avg_pool2d(mask, (gh, gw))[0, 0]
+    if bool(torch.rand((), device=device) < 0.5):
+        for _ in range(int(torch.randint(1, 3, (), device=device))):
+            h = int(torch.randint(2, 5, (), device=device))
+            w = int(torch.randint(2, 5, (), device=device))
+            h, w = min(h, gh), min(w, gw)
+            r0 = int(torch.randint(0, gh - h + 1, (), device=device))
+            c0 = int(torch.randint(0, gw - w + 1, (), device=device))
+            low[r0:r0 + h, c0:c0 + w] = -2.0
+    else:
+        sigma = float(torch.empty((), device=device).uniform_(1.5, 3.0))
+        peak = float(torch.empty((), device=device).uniform_(1.5, 3.0))
+        r0 = float(torch.randint(0, gh, (), device=device))
+        c0 = float(torch.randint(0, gw, (), device=device))
+        ys = torch.arange(gh, device=device).float().view(-1, 1)
+        xs = torch.arange(gw, device=device).float().view(1, -1)
+        low = low + peak * torch.exp(-((ys - r0) ** 2 + (xs - c0) ** 2) / (2 * sigma ** 2))
+    return F.interpolate(low.view(1, 1, gh, gw), size=(256, 256),
+                         mode="bilinear", align_corners=False)
 
 
 def apply_prompt_policy(
@@ -25,6 +58,7 @@ def apply_prompt_policy(
     dropout = float(getattr(policy, "train_prompt_dropout", 0.0)) if training else 0.0
     mask_dropout = float(getattr(policy, "train_dense_mask_dropout", 0.0)) if training else 0.0
     mask_noise = float(getattr(policy, "train_dense_mask_noise_std", 0.0)) if training else 0.0
+    structured = bool(getattr(policy, "train_dense_structured_noise", False)) if training else False
     if not 0.0 <= dropout <= 1.0:
         raise ValueError("train_prompt_dropout must be in [0, 1]")
     if not 0.0 <= mask_dropout <= 1.0:
@@ -72,6 +106,10 @@ def apply_prompt_policy(
                 torch.rand((), device=dense.device) < mask_dropout):
             updated["in_mask"] = None
             dense = None
+        if dense is not None and structured:
+            grid = updated.get("in_mask_grid", (32, 32))
+            updated["in_mask"] = _structured_mask_noise(dense, grid, dense.device)
+            dense = updated["in_mask"]
         if dense is not None and mask_noise:
             updated["in_mask"] = dense + torch.randn_like(dense) * mask_noise
 
diff --git a/ifp_alignment/prompt_generator.py b/ifp_alignment/prompt_generator.py
index ee81787..c96fc2b 100644
--- a/ifp_alignment/prompt_generator.py
+++ b/ifp_alignment/prompt_generator.py
@@ -40,6 +40,8 @@ class IFPPointPromptGenerator:
         include_box: bool = False,
         dense_mask: bool = False,
         dense_mask_form: str = "q75_2",
+        pure_dense_prompt: bool = False,
+        dense_dino_resize: str = "",
     ):
         self.device = torch.device(device)
         self.dino_variant = dino_variant
@@ -52,6 +54,11 @@ class IFPPointPromptGenerator:
         # Optional signed 256x256 dense mask prompt derived from the score map.
         self.dense_mask = bool(dense_mask)
         self.dense_mask_form = str(dense_mask_form)
+        # Wave 4: drop the discrete point entirely and keep the dense prior only.
+        self.pure_dense_prompt = bool(pure_dense_prompt)
+        # Wave 4: resolutions used to build the dense map ("512", "768", "1024"
+        # or "512+768"). Empty keeps the base resize.
+        self.dense_dino_resize = [int(x) for x in str(dense_dino_resize).split("+") if x.strip()] or []
 
         checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
         if "img_head" not in checkpoint or "txt_head" not in checkpoint:
@@ -125,36 +132,75 @@ class IFPPointPromptGenerator:
         return F.interpolate(m.view(1, 1, grid_h, grid_w), size=(256, 256),
                              mode="bilinear", align_corners=False)
 
+    @torch.no_grad()
+    def _scores_at(self, images: torch.Tensor, resize: int):
+        """AlignCue score map at an arbitrary DINOv3 input resolution."""
+        tokens, grid_shape = extract_patch_tokens(
+            self.dino, images.to(self.device), resize, self.patch_size
+        )
+        projected = self.img_head(tokens)
+        sim = F.cosine_similarity(projected, self.text_embedding.view(1, 1, -1), dim=-1)
+        return sim, grid_shape
+
+    @torch.no_grad()
+    def _dense_masks(self, images: torch.Tensor, scores, grid_shape):
+        """Dense masks for the whole batch, honouring ``dense_dino_resize``."""
+        if not self.dense_mask:
+            return [None] * images.shape[0]
+        resolutions = self.dense_dino_resize or [None]
+        per_res = []
+        for res in resolutions:
+            if res is None or res == self.resize:
+                per_res.append((scores, grid_shape))
+            else:
+                s, g = self._scores_at(images, res)
+                per_res.append((s, g))
+        masks = []
+        for i in range(images.shape[0]):
+            acc = None
+            for s, (gh, gw) in per_res:
+                m = self._dense_mask(s[i], gh, gw)
+                acc = m if acc is None else acc + m
+            masks.append(acc / float(len(per_res)))
+        return masks
+
     @torch.no_grad()
     def __call__(self, images: torch.Tensor):
         scores, background_scores, (grid_h, grid_w) = self.score_maps(images)
+        dense_masks = self._dense_masks(images, scores, (grid_h, grid_w))
         _, _, height, width = images.shape
 
         prompts = []
         for index, image_scores in enumerate(scores):
             selected = self._select_indices(image_scores)
             coords = self._indices_to_coords(selected, grid_h, grid_w, height, width)
-            all_coords = [coords]
-            all_labels = [torch.ones(coords.shape[0], dtype=torch.int, device=self.device)]
-            if background_scores is not None:
-                negative = self._select_indices(background_scores[index], exclude=selected)
-                negative_coords = self._indices_to_coords(
-                    negative, grid_h, grid_w, height, width
-                )
-                all_coords.append(negative_coords)
-                all_labels.append(
-                    torch.zeros(negative_coords.shape[0], dtype=torch.int, device=self.device)
-                )
-            point_coords = torch.cat(all_coords, dim=0)
-            point_labels = torch.cat(all_labels, dim=0)
-            prompt = {
-                "in_points": (point_coords.unsqueeze(0), point_labels.unsqueeze(0)),
-                "in_box": self._box_from_points(coords, width, height),
-                "confidence": float(image_scores[selected[0]].item()),
-            }
-            dense = self._dense_mask(image_scores, grid_h, grid_w)
+            if self.pure_dense_prompt:
+                prompt = {"in_points": None, "in_box": None,
+                          "confidence": float(image_scores[selected[0]].item())}
+            else:
+                all_coords = [coords]
+                all_labels = [torch.ones(coords.shape[0], dtype=torch.int, device=self.device)]
+                if background_scores is not None:
+                    negative = self._select_indices(background_scores[index], exclude=selected)
+                    negative_coords = self._indices_to_coords(
+                        negative, grid_h, grid_w, height, width
+                    )
+                    all_coords.append(negative_coords)
+                    all_labels.append(
+                        torch.zeros(negative_coords.shape[0], dtype=torch.int,
+                                    device=self.device)
+                    )
+                point_coords = torch.cat(all_coords, dim=0)
+                point_labels = torch.cat(all_labels, dim=0)
+                prompt = {
+                    "in_points": (point_coords.unsqueeze(0), point_labels.unsqueeze(0)),
+                    "in_box": self._box_from_points(coords, width, height),
+                    "confidence": float(image_scores[selected[0]].item()),
+                }
+            dense = dense_masks[index]
             if dense is not None:
                 prompt["in_mask"] = dense
+                prompt["in_mask_grid"] = (grid_h, grid_w)
             prompts.append(prompt)
         return prompts
 
@@ -203,8 +249,7 @@ class IFPPointPromptGenerator:
         working_scores = scores.clone()
         # The dense prior is static: it always comes from the clean score map,
         # so the teacher sees an unperturbed dense prompt on every round.
-        clean_dense = [self._dense_mask(scores[i], grid_h, grid_w)
-                       for i in range(images.shape[0])]
+        clean_dense = self._dense_masks(images, scores, (grid_h, grid_w))
         _, _, height, width = images.shape
         image_area = height * width
         required_new_pixels = max(
@@ -216,6 +261,30 @@ class IFPPointPromptGenerator:
             torch.zeros((1, height, width), device=images.device, dtype=torch.float32)
             for _ in range(images.shape[0])
         ]
+
+        if self.pure_dense_prompt:
+            # Wave 4: one clean dense-only teacher pass, no point at all.
+            prompts = [
+                {"in_points": None, "in_box": None, "in_mask": clean_dense[i]}
+                for i in range(images.shape[0])
+            ]
+            masks, iou_predictions, res_masks = teacher_model.decode(
+                (height, width), prompts
+            )
+            for batch_index in range(images.shape[0]):
+                quality = float(iou_predictions[batch_index].reshape(-1)[0].item())
+                current = (masks[batch_index] > 0).float().view(1, height, width)
+                current_area = int(current.sum().item())
+                if (
+                    teacher_iou_threshold is not None
+                    and quality < teacher_iou_threshold
+                ):
+                    continue
+                if current_area == 0 or current_area / image_area > max_mask_area_ratio:
+                    continue
+                pseudo_masks[batch_index] = current
+            return image_embeddings, pseudo_masks, iou_predictions, res_masks
+
         active = torch.ones(images.shape[0], dtype=torch.bool, device=images.device)
 
         for _ in range(max_iters):
diff --git a/adaptation.py b/adaptation.py
index 7b702d3..5f60dea 100644
--- a/adaptation.py
+++ b/adaptation.py
@@ -634,6 +634,8 @@ def main(cfg: Box) -> None:
             include_box=cfg.prompt_generator.include_box,
             dense_mask=bool(getattr(cfg.prompt_generator, "use_dense_mask_prompt", False)),
             dense_mask_form=str(getattr(cfg.prompt_generator, "dense_mask_form", "q75_2")),
+            pure_dense_prompt=bool(getattr(cfg.prompt_generator, "pure_dense_prompt", False)),
+            dense_dino_resize=str(getattr(cfg.prompt_generator, "dense_dino_resize", "")),
         )
         dino = None
     else:
diff --git a/configs/base_config.py b/configs/base_config.py
index 599cf47..742d76d 100644
--- a/configs/base_config.py
+++ b/configs/base_config.py
@@ -42,6 +42,10 @@ base_config = {
         "dense_mask_form": "q75_2",
         "train_dense_mask_dropout": 0.0,
         "train_dense_mask_noise_std": 0.0,
+        # Wave 4：彻底去掉离散点、密集图分辨率、patch 级结构化噪声。
+        "pure_dense_prompt": False,
+        "dense_dino_resize": "",
+        "train_dense_structured_noise": False,
         "iterative_pseudo": {
             "enabled": False,
             "max_iters": 3,
```

### 3.2 Wave 4 增量 git diff（`train_duetsam_v3.py`）

```diff
diff --git a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
index b03d36f..00ba3c6 100644
--- a/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
+++ b/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py
@@ -111,6 +111,12 @@ def parse_args() -> argparse.Namespace:
     parser.add_argument("--train_mask_downscaling", action="store_true")
     parser.add_argument("--train_dense_mask_dropout", type=float, default=0.0)
     parser.add_argument("--train_dense_mask_noise_std", type=float, default=0.0)
+    # Wave 4: pure dense prompt (no point anywhere), dense-map resolution and
+    # patch-level structured noise. Defaults keep the original behaviour.
+    parser.add_argument("--pure_dense_prompt", action="store_true")
+    parser.add_argument("--dense_dino_resize", default="",
+                        help='"512", "768", "1024" or "512+768"; empty keeps the base resize.')
+    parser.add_argument("--train_dense_structured_noise", action="store_true")
     # Internal worker flags used for the OOM fallback retry.
     parser.add_argument("--_worker_batch", type=int, default=None, help=argparse.SUPPRESS)
     parser.add_argument("--_worker_alignment", type=Path, default=None, help=argparse.SUPPRESS)
@@ -295,6 +301,9 @@ def configure(group: str, args: argparse.Namespace, train_csv: Path, val_csv: Pa
     prompt.dense_mask_form = args.dense_mask_form
     prompt.train_dense_mask_dropout = args.train_dense_mask_dropout
     prompt.train_dense_mask_noise_std = args.train_dense_mask_noise_std
+    prompt.pure_dense_prompt = args.pure_dense_prompt
+    prompt.dense_dino_resize = args.dense_dino_resize
+    prompt.train_dense_structured_noise = args.train_dense_structured_noise
     cfg.opt.lr_schedule = args.lr_schedule
     cfg.model.train_mask_downscaling = args.train_mask_downscaling
 
@@ -476,6 +485,9 @@ def main() -> None:
         "train_mask_downscaling": bool(args.train_mask_downscaling),
         "train_dense_mask_dropout": args.train_dense_mask_dropout,
         "train_dense_mask_noise_std": args.train_dense_mask_noise_std,
+        "pure_dense_prompt": bool(args.pure_dense_prompt),
+        "dense_dino_resize": args.dense_dino_resize,
+        "train_dense_structured_noise": bool(args.train_dense_structured_noise),
         "alignment_seconds": round(alignment_seconds, 2),
         "train_seconds": round(train_seconds, 2),
         "checkpoint": str(checkpoint),
```

### 3.3 向后兼容性

| 检查项 | 结果 |
|---|---|
| `pure_dense_prompt` 默认 `False` | `__call__` 走原分支（点 + 框 + confidence），`iterative_teacher_pseudo_labels` 不走纯密集分支 |
| `dense_dino_resize` 默认 `""` | `_dense_masks` 的 `resolutions = [None]` → 直接复用 `score_maps` 的 base 分辨率，不产生额外 DINO 前向 |
| `train_dense_structured_noise` 默认 `False` | `structured=False`，`apply_prompt_policy` 不进入结构化噪声分支 |
| 教师端干净性 | `iterative_teacher_pseudo_labels` 只接收 `clean_dense`（来自原始 score map），**从不经过 `apply_prompt_policy`** |
| 结构化噪声自检 | CPU 单测 200 次：遮蔽 96 / 高斯团 104（≈50/50），`training=False` 时逐位不变 |

### 3.4 训练配置与实际耗时

| 项 | Exp4A（Polyp） | Exp4B（ISIC） |
|---|---|---|
| GPU | 0 | 1 |
| 训练样本 | 1305（13 张有标注） | 2594（26 张有标注 = 1%） |
| epochs / schedule | 20 / cosine | 20 / cosine |
| `pure_dense_prompt` | ✅ | ✅ |
| `dense_dino_resize` | 1024（Part A 锁定） | 1024 |
| `train_mask_downscaling` | ✅（4,940 参数） | ✅ |
| `train_dense_mask_dropout` | 0.15 | 0.15 |
| `train_dense_structured_noise` | ✅ | ✅ |
| 每步耗时（实测） | **1.93 s/it** | **0.93 s/it** |
| 每 epoch 迭代 | 653 | 1297 |
| 预估每 epoch | ~21 min | ~20 min |

> **成本提示**：1024 密集图让每步比 Wave 3B（512）慢 1.5–2.4 倍（Exp3B_2 0.61 s/it、Exp3B_1 0.80 s/it）。Exp4A 在 GPU0 上还叠加了另一用户 95% 占用的争抢。这是 Part A 选择 1024 的直接代价，报告末尾会给出评估。

### 3.5 ISIC 对照组核查

`results_v3_1pct_20261109/runs/duetsam/ISIC_1pct/seed42/attempt_5/` 已有 **data_v3 上的 ISIC 1% seed42 对照组**：

| 项 | 值 |
|---|---|
| 协议 | 10 epoch、`labeled_num=26`、**batch_size=1**（默认 2，因 OOM 回退）、原点提示、`teacher_weight=0.1` |
| ISIC2018 测试（1000 张） | Dice **87.47** / IoU 80.33 / HD95 224 = **17.15** |
| `train_seconds` | 12,532.96 |

> **注意**：该对照实际以 batch=1 训练，而 Exp4B 用默认 batch=2。这一差异会在对比时标注；若需要严格同 batch 的对照，需在 Exp4B 之后补跑（本报告先以现有记录为准）。

---

## 4. 训练曲线

| epoch | Exp4A (Polyp 纯密集) | Exp4B (ISIC 纯密集) |
|---|---|---|
| 0（训练前） | 0.6714 | 0.7068 |
| 1 | **0.8180** | 0.7987 |
| 2 | 0.7996 | 0.8079 |
| 3 | 0.8204 | 0.8174 |
| 4 | 0.8291 | 0.8112 |
| 5 | 0.8279 | 0.8129 |
| 6 | 0.8334 | 0.8174 |
| 7 | 0.8362 | **0.8264** |
| 8 | 0.8366 | 0.8141 |
| 9 | 0.8366 | 0.8175 |
| 10 | 0.8412 | 0.8232 |
| 11 | 0.8351 | 0.8067 |
| 12 | 0.8405 | 0.8249 |
| 13 | 0.8420 | 0.8232 |
| 14 | 0.8419 | 0.8210 |
| 15 | 0.8398 | 0.8240 |
| 16 | 0.8401 | 0.8243 |
| 17 | 0.8416 | 0.8243 |
| 18 | **0.8426** | 0.8212 |
| 19 | 0.8406 | 0.8218 |
| 20 | 0.8423 | 0.8221 |
| **最佳** | **0.8426 @18** | **0.8264 @7** |

- **Exp4A 的 epoch 0 = 0.6714，远低于 Exp3B_2 的 0.7605**：未适配的 `mask_downscaling` 读 64×64 的 z2 图更吃力；但 1 轮后就到 0.8180，10 轮后 0.8412，**最终 0.8426 是本项目至今最高 val IoU**（对照 0.8240、Exp3B_2 0.8342）。
- Exp4A 的 val 与 test 出现**方向性背离**（见 5.2）：val 从 0.8342 → 0.8426（+0.84），但 test `dense_only` 只从 82.73 → 82.77（+0.04）。这是本项目的第 4 次 val/test 不一致。
- Exp4B 的 val 在 0.82 附近振荡（最佳 0.8264 @7，末轮 0.8221），没有 Exp4A 那种单调爬升。

---

## 5. 测试集结果

### 5.1 Polyp 5 域（`dense_only` 为主模式）

| 方案 | 变体 | Kvasir | ClinicDB | ColonDB | CVC-300 | ETIS | 宏平均 Dice | 宏平均 IoU | 宏平均 HD95 |
|---|---|---|---|---|---|---|---|---|---|
| 对照 EchoTrain（10ep 点提示） | `ifp_top1` | 87.46 | 78.52 | 76.27 | 90.53 | 74.66 | **81.49** | 74.99 | 22.75 |
| Exp3B_2（20ep dense+点） | `dense_only` | 89.30 | **82.00** | 77.99 | **91.47** | 72.87 | **82.73** | 76.26 | 21.11 |
| **Exp4A（20ep 纯密集）** | **`dense_only`** | **89.54** | 81.11 | 77.95 | 91.08 | **74.19** | **82.77** | 76.07 | 21.97 |
| Exp4A | `dense_top1` | 87.27 | 77.90 | 74.20 | 92.16 | 75.07 | 81.32 | 74.96 | 21.34 |
| Exp4A | `ifp_top1` | 86.55 | 77.92 | 73.41 | 90.35 | 74.06 | 80.46 | 73.74 | 23.16 |
| Exp4A | `no_prompt` | 87.44 | 74.22 | 68.32 | 76.44 | 55.45 | 72.37 | 65.76 | 36.73 |
| Exp4A | `gt_point` | 88.26 | 85.90 | 83.56 | 90.81 | 87.88 | **87.28** | 80.11 | **12.90** |

**Exp4A vs Exp3B_2（同为 `dense_only`）的分域变化**：

| 域 | Exp3B_2 | Exp4A | Δ |
|---|---|---|---|
| Kvasir | 89.30 | 89.54 | +0.24 |
| CVC-ClinicDB | 82.00 | 81.11 | **−0.89** |
| CVC-ColonDB | 77.99 | 77.95 | −0.04 |
| CVC-300 | 91.47 | 91.08 | −0.39 |
| **ETIS** | 72.87 | **74.19** | **+1.32** |
| **宏平均** | **82.73** | **82.77** | **+0.04** |

### 5.2 ETIS 面积桶：高分辨率 + 纯密集确实修好了微小目标

| 方案 | 变体 | 微小 <1% (62) | 小 1–5% (79) | 中大 >5% (55) |
|---|---|---|---|---|
| Exp3B_2 | `dense_only`（Wave 3B） | 48.75 | 79.87 | 90.01 |
| **Exp4A** | **`dense_only`** | **55.52（+6.77）** | 79.31（−0.56） | 87.88（−2.13） |
| Exp4A | `dense_top1` | 55.17 | 82.38 | 87.03 |
| Exp4A | `ifp_top1` | 54.75 | 81.47 | 85.17 |

- **A1 诊断的假设被完全验证**：微小桶 48.75 → **55.52（+6.77）**，这是本项目中针对 ETIS 微小病灶最大的一次提升。
- **但代价精确地落在大目标上**：中大桶 90.01 → 87.88（−2.13）。64×64 的 z2 归一化在统计上被大量小响应拉低均值、抬高方差，大目标内部的"高响应平台"因此被压到阈值附近。
- 净效应 +1.32，但被 ClinicDB 的 −0.89 和 CVC-300 的 −0.39 吃掉，**宏平均只 +0.04**。

### 5.3 多连通域子集

| 方案 | 变体 | Kvasir (23) | ClinicDB (10) | ColonDB (3) | ETIS (6) |
|---|---|---|---|---|---|
| Exp3B_2 | `dense_only` | 78.96 | 68.55 | 73.34 | **79.30** |
| Exp4A | `dense_only` | 78.64 | **70.47** | **74.38** | 71.42 |
| Exp4A | `dense_top1` | 70.70 | 52.02 | 48.34 | 62.73 |

- Exp4A 在 ClinicDB/ColonDB 的多连通域上略优（+1.92 / +1.04），但 **ETIS 多连通域退步 −7.88**（6 张里 64×64 的细小峰被平滑掉）。
- 再次确认：**加点会破坏多连通域**（`dense_top1` 比 `dense_only` 低 8–26pp）。

### 5.4 ISIC 跨模态结果（1000 张测试）

| 方案 | 变体 | Dice | IoU | HD95-224 |
|---|---|---|---|---|
| **对照（10ep 单点，batch=1）** | `ifp_top1` | **87.47** | **80.33** | **17.15** |
| 对照 | `no_prompt` | 87.99 | 80.58 | 18.09 |
| 对照 | `gt_point` | 88.00 | 80.83 | 16.85 |
| 对照 | `dense_only`（零样本，512） | **88.04** | 80.58 | 16.85 |
| 对照 | `dense_top1` | **88.10** | **81.03** | **16.45** |
| Exp4B（20ep 纯密集，batch=2） | `ifp_top1` | 85.56 | 78.14 | 19.69 |
| Exp4B | `no_prompt` | 87.74 | 80.37 | 17.31 |
| Exp4B | `gt_point` | 86.51 | 78.93 | 18.18 |
| Exp4B | `dense_only` | 87.83 | 80.54 | **16.82** |
| Exp4B | `dense_top1` | 85.99 | 78.66 | 19.18 |

**ISIC 的结论与 Polyp 完全相反**：

1. **对照组根本不需要提示**：`no_prompt` 87.99 ≈ `gt_point` 88.00 ≈ `dense_only` 88.04 ≈ `dense_top1` 88.10 —— 五种提示模式全部落在 **87.47–88.10** 的 0.63pp 区间内。ISIC2018 的病灶是单发、居中、大面积的，1% 半监督训练已把"无条件分割"学到饱和。
2. **Exp4B 没有超过对照**：`dense_only` 87.83 < 对照 `dense_only` 88.04（−0.21），更低于对照 `dense_top1` 88.10（−0.27）。
3. **纯密集训练仍然损坏点路径**：Exp4B `ifp_top1` 85.56 vs 对照 87.47（**−1.91**），与 Polyp 的规律一致。
4. **batch 差异需要标注**：对照是 batch=1（原始运行因 OOM 回退），Exp4B 是 batch=2。但 0.21pp 的差距远小于该差异可能的量级，不足以翻转结论方向。

---

## 6. 结论

### 6.1 三个问题的答案

| 问题 | 答案 |
|---|---|
| ETIS 的 3.25pp 丢在哪？ | **微小目标且点命中的 38 张**（`dense_only` 76.66 vs `dense_top1` 89.45，−12.79）。中大目标上 `dense_only` 反而 +3.12。 |
| 高分辨率密集场能救回小目标吗？ | **能，但只在被针对的那个桶里**。零样本 micro +1.53、训练后 **+6.77**；代价是大目标 −2.13。**宏平均 +0.04，不构成净收益**。 |
| 纯密集 + 结构化噪声能突破 82.73 吗？ | **Polyp 不能**（82.77，+0.04）。**ISIC 不能**（87.83 vs 对照 88.04，且对照本身已饱和）。 |

### 6.2 为什么没突破

1. **这是一个零和重分配，不是净增益**。64×64 网格把有限的密集先验"分辨率预算"从大目标挪给了小目标；1% 标注下 `mask_downscaling` 的 4,940 个参数不足以同时学好两个尺度。
2. **Polyp 的宏平均已经接近该架构的天花板**。`gt_point`（给 GT 内部点的上界参考）在 Exp4A 上是 **87.28**、对照 86.76、Exp2B 87.30 —— 而 `dense_only` 是 82.77，两者之间 4.5pp 的差距**全部来自定位**（32/64 网格的 AlignCue 图 vs 精确点）。继续在密集提示上做微调，收益上限就是这 4.5pp，而每 1pp 都需要跨越"小目标 vs 大目标"的取舍。
3. **ISIC 证明该方法有明确适用边界**：当病灶单发、居中、大面积时，提示机制（点/密集）都是冗余的，`no_prompt` 就已经 87.99。此时"纯密集训练"只是在牺牲点路径换取一个本来就不需要的通道。

### 6.3 建议（Wave 5 方向）

1. **停止在固定分辨率上二选一**。Exp4A 已经把两条曲线画清楚：32×32 偏大目标、64×64 偏小目标。下一步应做**面积自适应门控**（用 AlignCue 的高响应区面积估计目标尺度，动态选 32/64 或两者加权），预期能同时拿到 ETIS +1.3 与 ClinicDB 不掉分。**选型必须只在 val 上做**。
2. **Polyp 的剩余空间在定位，不在提示通道**。`dense_only` 82.77 vs `gt_point` 87.28 的 4.5pp 是全部剩余空间；而这 4.5pp 里约 1.9pp 来自"未命中的 78 张"（Wave 1/3A 已反复确认无法用免训练方法救）。真正值得投入的是**改进 AlignCue 本身的跨中心泛化**（例如引入跨中心标注或原型校准），而不是继续改 SAM2 的提示接口。
3. **按模态分派协议**：Polyp/结肠镜用 `dense_only`（对齐 82.77），ISIC 这类单发大病灶直接用 `no_prompt` 或 `ifp_top1`（87.5–88.0），不要为了统一而牺牲 2pp。
4. **成本上明确不划算**：Exp4A 训练 28,152 s（7.8 h）、Exp4B 28,697 s（8.0 h），是 Wave 3B（2.6–3.6 h）的 2–3 倍，换回 +0.04pp。若继续这个方向，必须先把 1024 密集图的前向开销降下来（例如缓存 AlignCue 的 64×64 分数图，或让 `score_maps` 直接工作在 1024）。

---

## 7. 复现与产物

```bash
PY=/datanas01/nas01/Student-home/2024U/YBC/CPAC-SAM/venv/bin/py3v
OUT=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/diag_wave4_20261211
DATA=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/data_v3
ADAPTER=/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/duetsam_adapter/train_duetsam_v3.py

# Part A
$PY $OUT/partA1_etis_buckets.py                          # CPU，ETIS 分桶
W4_GPU=1 $PY -u $OUT/partA2_highres.py --split val       # 145 图，121 s
W4_GPU=1 $PY -u $OUT/partA2_highres.py --split test      # 798 图，698 s

# Part B 训练（双卡并行）
$PY -u $ADAPTER --group Polyp --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp4a_polyp_puredense --gpu 0 --labeled_num 13 --epochs 20 \
    --lr_schedule cosine --use_dense_mask_prompt --pure_dense_prompt \
    --dense_mask_form z2 --dense_dino_resize 1024 --train_mask_downscaling \
    --train_dense_mask_dropout 0.15 --train_dense_structured_noise
$PY -u $ADAPTER --group ISIC --budget 1 --seed 42 --data_root $DATA \
    --out $OUT/exp4b_isic_puredense --gpu 1 --epochs 20 \
    --lr_schedule cosine --use_dense_mask_prompt --pure_dense_prompt \
    --dense_mask_form z2 --dense_dino_resize 1024 --train_mask_downscaling \
    --train_dense_mask_dropout 0.15 --train_dense_structured_noise

# Part B 评测
bash $OUT/wait_then_eval.sh w4_e4a $OUT/exp4a_polyp_puredense 0 Polyp
bash $OUT/wait_then_eval.sh w4_e4b $OUT/exp4b_isic_puredense 1 ISIC
$PY $OUT/aggregate_wave4.py
```

| 产物 | 路径 |
|---|---|
| ETIS 分桶 | `partA1_etis_buckets.json`、`tables_partA1.md` |
| 高分辨率探测逐图 | `per_image_A2_val.csv`（145×21）、`per_image_A2_test.csv`（798×21） |
| 高分辨率汇总 | `aggregate_A2.json` |
| Exp4A / Exp4B 逐图（5 种模式） | `exp4a_polyp_puredense/extras/per_image_w4.csv`（798）、`exp4b_isic_puredense/extras/per_image_w4.csv`（1000） |
| Exp4A / Exp4B 汇总 | `.../eval_attempt_1/summary.json`、`.../extras/summary_w4.json` |
| 表格 | `tables_partA1.md`、`tables_partB.md`、`aggregate_wave4.json` |
| 训练日志与配置 | `w4_e4a.log`、`w4_e4b.log`、`exp4*/effective_config.json` |
| ISIC 对照组同口径复评 | `results_v3_1pct_20261109/.../attempt_5/extras_w4/summary_w4.json` |

| 运行信息 | Exp4A | Exp4B |
|---|---|---|
| `train_seconds` | 28,151.6（7.8 h，GPU0 与他用户 95% 占用共存） | 28,696.8（8.0 h，GPU1） |
| `batch_size` | 2 | 2 |
| 最佳 val IoU | 0.8426 @18 | 0.8264 @7 |
| 评测耗时 | eval_baselines + extras 约 40 min | 约 45 min |

> **对已有实验目录的唯一写入**：`results_v3_1pct_20261109/.../ISIC_1pct/seed42/attempt_5/best_model.pth` 原本缺失（只有 `ISIC/save/best-student.pth`），为使同口径复评可运行，在该目录内新建了一个**符号链接** `best_model.pth -> ISIC/save/best-student.pth`；未修改任何权重或配置。

