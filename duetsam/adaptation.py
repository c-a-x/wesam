import os
import time
import json
import math
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import lightning as L
import torch.nn.functional as F
from box import Box
from lightning.fabric.fabric import _FabricOptimizer
from lightning.fabric.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from .configs.config import cfg
from .losses import DiceLoss, FocalLoss, ContraLoss
from .datasets import call_load_dataset
from .datasets.augmentation import strong_transforms as _strong_transforms
from .model import Model
from .utils.eval_utils import AverageMeter, calc_iou, validate
from .utils.tools import copy_model, create_csv, momentum_update, reduce_instances
from .ifp_alignment import build_prompt_generator
from .utils.prompt_policy import apply_prompt_policy


def _gt_positive_prompt(gt_mask: torch.Tensor, device: torch.device) -> dict | None:
    """Build one stable positive point from the interior of a GT mask."""
    mask = gt_mask.to(device=device, dtype=torch.float32)
    if mask.numel() == 0:
        return None
    while mask.ndim > 2:
        mask = mask.amax(dim=0)
    if mask.ndim != 2:
        return None
    mask = mask > 0
    if not bool(mask.any()):
        return None

    # Prefer pixels surviving a small erosion so the prompt is away from the
    # object boundary. Fall back to all foreground pixels for small objects.
    mask_4d = mask[None, None].float()
    eroded = -F.max_pool2d(-mask_4d, kernel_size=7, stride=1, padding=3)[0, 0] > 0.5
    candidates = torch.nonzero(mask & eroded, as_tuple=False)
    if candidates.numel() == 0:
        candidates = torch.nonzero(mask, as_tuple=False)

    center = candidates.float().mean(dim=0, keepdim=True)
    point_yx = candidates[((candidates.float() - center) ** 2).sum(dim=1).argmin()]
    point_xy = point_yx[[1, 0]].float().reshape(1, 1, 2)
    labels = torch.ones((1, 1), dtype=torch.int, device=device)
    return {"in_points": (point_xy, labels), "in_box": None}


def _replace_labeled_prompts(
    prompts: list[dict], gt_masks, has_gts: torch.Tensor, probability: float = 1.0,
) -> list[dict]:
    """Optionally replace labeled IFP points with GT interior points."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("labeled_gt_prompt_probability must be in [0, 1]")
    updated = list(prompts)
    for index, (gt_mask, has_gt) in enumerate(zip(gt_masks, has_gts)):
        if not bool(has_gt):
            continue
        if probability < 1.0 and bool(torch.rand((), device=gt_mask.device) >= probability):
            continue
        gt_prompt = _gt_positive_prompt(gt_mask, prompts[index]["in_points"][0].device)
        if gt_prompt is not None:
            updated[index] = gt_prompt
    return updated


def save_evaluated_checkpoint(
    fabric: L.Fabric,
    path: str,
    model: Model,
    *,
    source_model: str,
    epoch: int,
    mean_iou: float,
    mean_f1: float,
    optimizer: _FabricOptimizer | None = None,
) -> None:
    """Save an evaluated model together with enough metadata to select it later."""
    state = {
        "model": model,
        "source_model": source_model,
        "epoch": epoch,
        "mean_iou": float(mean_iou),
        "mean_f1": float(mean_f1),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer
    fabric.save(path, state)


# ============================================================
# Wave 5: Weighted losses for soft-TTA teacher + Copy-Paste
# ============================================================
import math as _math
import torchvision.transforms.functional as _TF


class _WeightedBCE(nn.Module):
    """Binary cross-entropy with optional per-pixel weight.

    ``logits`` raw SAM2 decoder logits (1, H, W).
    ``target`` teacher probability map in [0, 1] (1, H, W).
    ``weight`` per-pixel weight in [0, 1], None = uniform.
    """
    def forward(self, logits, target, weight=None):
        # Clone tensors produced in inference_mode so autograd can track them.
        target = target.detach().clone() if target is not None else None
        if weight is not None:
            weight = weight.detach().clone()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if weight is not None:
            w = weight.to(bce.dtype)
            return (bce * w).sum() / w.sum().clamp(min=1.0)
        return bce.mean()


class _WeightedSoftDice(nn.Module):
    """Soft Dice Loss with optional per-pixel weight."""
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, target, weight=None):
        target = target.detach().clone() if target is not None else None
        if weight is not None:
            weight = weight.detach().clone()
        pred = torch.sigmoid(logits)
        p = pred.view(-1)
        t = target.view(-1)
        if weight is not None:
            w = weight.to(p.dtype).view(-1)
        else:
            w = torch.ones_like(p)
        wt = w * t
        wp = w * p
        inter = (wt * wp).sum()
        union = wt.sum() + wp.sum()
        return 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)


class _LabeledForegroundCache:
    """Cache of labeled-target foreground crops for Copy-Paste augmentation."""
    def __init__(self):
        self.items: list[tuple] = []  # (crop_img cpu, crop_mask cpu)

    def populate(self, images, gt_masks, has_gts):
        """Extract labeled foreground crops from one batch."""
        for img, gt, has in zip(images, gt_masks, has_gts):
            if not bool(has):
                continue
            mask = gt.float()
            if mask.ndim == 3 and mask.shape[0] > 1:
                mask = (mask.sum(dim=0) > 0).float()
            else:
                mask = mask.squeeze(0)
            ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
            if ys.numel() < 16:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            h, w = y1 - y0, x1 - x0
            if h < 4 or w < 4:
                continue
            crop_img = img[:, y0:y1, x0:x1].contiguous().cpu()
            crop_mask = mask[y0:y1, x0:x1].contiguous().cpu()
            self.items.append((crop_img, crop_mask))

    @property
    def numel(self) -> int:
        return len(self.items)


def _scale_copypaste_single(
    image_strong: torch.Tensor,
    teacher_p: torch.Tensor,
    teacher_w: torch.Tensor,
    cache: _LabeledForegroundCache,
    *,
    copy_area_range=(0.004, 0.12),
    isic_scale_range=(0.5, 1.0),
    dataset: str = "Polyp",
    prob: float = 0.5,
):
    """Scale-aware Copy-Paste for a single unlabeled image.

    Returns (image_mix, target_mix, weight_mix, pasted_mask_512) or None.
    """
    if cache.numel == 0 or float(torch.rand(())) >= prob:
        return None
    H, W = image_strong.shape[-2:]
    image_area = H * W
    crop_img, crop_mask = cache.items[int(torch.randint(0, cache.numel, ()))]

    if float(torch.rand(())) < 0.5:
        crop_img = torch.flip(crop_img, [-1])
        crop_mask = torch.flip(crop_mask, [-1])
    if float(torch.rand(())) < 0.5:
        crop_img = torch.flip(crop_img, [-2])
        crop_mask = torch.flip(crop_mask, [-2])

    fg_area = float((crop_mask > 0.5).float().sum().item())
    if fg_area < 16:
        return None
    if dataset.upper() == "ISIC":
        scale_factor = float(torch.empty(1).uniform_(*isic_scale_range).item())
    else:
        target_ratio = float(torch.empty(1).uniform_(*copy_area_range).item())
        scale_factor = _math.sqrt(target_ratio * image_area / max(1, fg_area))
    crop_h, crop_w = crop_img.shape[-2:]
    new_h = max(4, min(H - 8, int(round(crop_h * scale_factor))))
    new_w = max(4, min(W - 8, int(round(crop_w * scale_factor))))

    ci = F.interpolate(
        crop_img.unsqueeze(0).float(), size=(new_h, new_w),
        mode="bilinear", align_corners=False,
    )[0].to(image_strong.device)
    cm = F.interpolate(
        crop_mask.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w),
        mode="bilinear", align_corners=False,
    )[0, 0].to(image_strong.device)

    y0 = int(torch.randint(0, max(1, H - new_h), ()))
    x0 = int(torch.randint(0, max(1, W - new_w), ()))
    y1, x1 = y0 + new_h, x0 + new_w

    image_mix = image_strong.clone()
    image_mix[:, y0:y1, x0:x1] = (
        image_mix[:, y0:y1, x0:x1] * (1 - cm) + ci * cm
    )

    pasted_mask = torch.zeros(
        H, W, dtype=torch.float32, device=image_strong.device
    )
    pasted_mask[y0:y1, x0:x1] = cm

    target_mix = torch.where(
        pasted_mask.unsqueeze(0) > 0.5,
        torch.tensor(1.0, device=teacher_p.device),
        teacher_p,
    )
    weight_mix = torch.where(
        pasted_mask.unsqueeze(0) > 0.5,
        torch.tensor(1.0, device=teacher_w.device),
        teacher_w,
    )
    return image_mix, target_mix, weight_mix, pasted_mask.unsqueeze(0)


def _unsupervised_objective_enabled(cfg) -> bool:
    return any(
        float(getattr(cfg, name, 0.0) or 0.0) > 0.0
        for name in ("teacher_weight", "anchor_weight", "anchor_soft_weight", "contrast_weight")
    )


def _split_teacher_student_prompts(clean_prompts, student_base, policy, image_shape):
    """Return (teacher_prompts, student_prompts) with strictly separate objects.

    The Teacher always keeps the untouched generator output; only the student
    copy goes through ``apply_prompt_policy`` (dropout / jitter / dense noise).
    """
    if clean_prompts is None:
        return None, None
    student = apply_prompt_policy(student_base, policy, image_shape, training=True)
    if student is not None:
        assert student is not student_base, (
            "apply_prompt_policy returned the same list object; Teacher/Student "
            "prompts would alias each other"
        )
    return clean_prompts, student


def _flip_prompts_horizontal(prompts, width: int):
    """Horizontal-flip prompts: mirror dense maps and map x -> (W - 1 - x)."""
    if prompts is None:
        return None
    flipped = []
    for p in prompts:
        if not isinstance(p, dict):
            flipped.append(p)
            continue
        q = dict(p)
        if p.get("in_mask") is not None:
            q["in_mask"] = torch.flip(p["in_mask"], [-1])
        if p.get("in_points") is not None:
            # Horizontal flip must mirror x only; y must stay untouched.
            coords, labels = p["in_points"]
            coords_flip = coords.clone()
            coords_flip[..., 0] = (width - 1) - coords_flip[..., 0]
            q["in_points"] = (coords_flip, labels)
        if p.get("in_box") is not None:
            box = p["in_box"].clone()
            x0 = box[..., 0].clone()
            x1 = box[..., 2].clone()
            box[..., 0] = (width - 1) - x1
            box[..., 2] = (width - 1) - x0
            q["in_box"] = box
        flipped.append(q)
    return flipped


def _wta_select(pred: torch.Tensor, target_bin: torch.Tensor):
    """Winner-Takes-All over multimask candidates.

    Returns ``(selected_logits (1,H,W), true_ious (1,C) or None, best_index)``.
    Single-candidate tensors pass through unchanged.
    """
    if pred.dim() == 3 and pred.shape[0] > 1:
        with torch.no_grad():
            target = target_bin.expand(pred.shape[0], -1, -1)
            true_ious = calc_iou(pred.detach(), target).view(1, -1)
            best = int(torch.argmax(true_ious[0]).item())
        return pred[best:best + 1], true_ious, best
    return pred, None, 0


def _apply_strong_photometric(image_chw: torch.Tensor) -> torch.Tensor:
    """Re-apply the dataset's photometric strong transforms to a CHW tensor."""
    arr = image_chw.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    out = _strong_transforms(image=arr)["image"]
    tensor = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).float() / 255.0
    return tensor.to(image_chw.device)


def _copypaste_sample(
    image_weak: torch.Tensor,
    target_p: torch.Tensor,
    target_w: torch.Tensor,
    cache: "_LabeledForegroundCache",
    prompt_factory,
    policy,
    image_shape,
    *,
    dataset: str = "Polyp",
    prob: float = 0.5,
):
    """Scale-aware Copy-Paste for one unlabeled image.

    The lesion is pasted onto the *clean* weak view, the dense prompt is
    rebuilt from that mixed clean image, the conflicting single point is
    removed, and only then is the photometric strong view produced.

    Returns ``(weak_mix, strong_mix, prompt, target, weight)`` or ``None``.
    """
    result = _scale_copypaste_single(
        image_weak, target_p, target_w, cache, dataset=dataset, prob=prob
    )
    if result is None:
        return None
    weak_mix, target_mix, weight_mix, _pasted = result
    prompt = None
    if prompt_factory is not None:
        cp_clean = prompt_factory(weak_mix.unsqueeze(0))
        if cp_clean:
            cp_prompt = dict(cp_clean[0])
            # Two lesions in one image: the single point can only hit one of them.
            cp_prompt["in_points"] = None
            cp_prompt["in_box"] = None
            prompt = apply_prompt_policy(
                [cp_prompt], policy, image_shape, training=True
            )[0]
    strong_mix = _apply_strong_photometric(weak_mix)
    return weak_mix, strong_mix, prompt, target_mix, weight_mix


def _dual_quality_gate(P, orig_p, hf_p, mean_pred_iou: float,
                       min_pred_iou: float, min_view_iou: float):
    """Dual-quality TTA gate: probability peak, foreground share, predicted IoU
    and cross-view mask agreement. Returns ``(keep, view_iou)``.
    """
    orig_bin = (orig_p > 0.5).float()
    hf_bin = (hf_p > 0.5).float()
    inter = (orig_bin * hf_bin).sum()
    union = (orig_bin + hf_bin - orig_bin * hf_bin).sum()
    view_iou = float(inter / (union + 1e-7)) if float(union) > 0 else 0.0
    if float(P.max().item()) < 0.5:
        return False, view_iou
    if float((P > 0.5).float().mean().item()) > 0.7:
        return False, view_iou
    if min_pred_iou > 0 and mean_pred_iou < min_pred_iou:
        return False, view_iou
    if min_view_iou > 0 and view_iou < min_view_iou:
        return False, view_iou
    return True, view_iou


def train_sam(
    cfg: Box,
    fabric: L.Fabric,
    model: Model,
    dino,
    teacher_model: Model,
    anchor_model: Model,
    optimizer: _FabricOptimizer,
    scheduler: _FabricOptimizer,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    image_prompt_path, mask_prompt_path, prompt_generator=None,
    eval_prompt_generator=None,
):
    """The SAM training loop."""

    focal_loss = FocalLoss()
    dice_loss = DiceLoss()
    contra_loss = ContraLoss()
    best_student_iou = float("-inf")
    verify_update = bool(getattr(cfg, "verify_decoder_update", False))
    update_verified = False
    # Anchor plan (soft-reference regularisation): after ``anchor_snapshot_epoch``
    # epochs the student is frozen into a fixed anchor; from the next epoch its
    # foreground probabilities are used as a stop-grad MSE target on the
    # unlabeled branch.
    anchor_soft_weight = float(getattr(cfg, "anchor_soft_weight", 0.0) or 0.0)
    anchor_snapshot_epoch = max(0, int(getattr(cfg, "anchor_snapshot_epoch", 1) or 0))
    unsup_enabled = _unsupervised_objective_enabled(cfg)

    # --- Wave 5 flags (all default False → original behaviour 100% retained) ---
    soft_tta_enabled = bool(getattr(cfg, "soft_tta_teacher", False))
    copypaste_enabled = bool(getattr(cfg, "enable_scale_copypaste", False))
    copypaste_prob = float(getattr(cfg, "copypaste_prob", 0.5) or 0.5)
    # Wave 7: dual-quality TTA gate (0.0 disables each criterion).
    soft_tta_min_pred_iou = float(getattr(cfg, "soft_tta_min_pred_iou", 0.0) or 0.0)
    soft_tta_min_view_iou = float(getattr(cfg, "soft_tta_min_view_iou", 0.0) or 0.0)
    wbce = _WeightedBCE().to(fabric.device) if soft_tta_enabled else None
    wdice = _WeightedSoftDice().to(fabric.device) if soft_tta_enabled else None
    labeled_cache = _LabeledForegroundCache() if copypaste_enabled else None
    # Optional: also expose soft_probs / soft_weights alongside soft_masks
    # for the rest of the training loop. We lazily construct them below.

    for epoch in range(1, cfg.num_epochs + 1):
        # The Student must be in training mode after its validation pass.
        model.train()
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
        batch_time = AverageMeter()
        data_time = AverageMeter()
        focal_losses = AverageMeter()
        dice_losses = AverageMeter()
        iou_losses = AverageMeter()
        iou_sup_losses = AverageMeter()
        teacher_losses = AverageMeter()
        anchor_losses = AverageMeter()
        anchor_soft_losses = AverageMeter()
        contra_losses = AverageMeter()
        sup_losses = AverageMeter()
        ifp_consistency_losses = AverageMeter()
        ifp_consistency_counts = AverageMeter()
        labeled_counts = AverageMeter()
        unlabeled_counts = AverageMeter()
        pseudo_counts = AverageMeter()
        gated_counts = AverageMeter()
        total_losses = AverageMeter()
        end = time.time()
        num_iter = len(train_dataloader)

        for iter, data in enumerate(train_dataloader):

            data_time.update(time.time() - end)
            images_weak, images_strong, bboxes, gt_masks, has_gts = data
            batch_size = images_weak.size(0)
            # Wave 7: per-batch gate counter, incremented during the TTA pass and
            # reported by the existing Gated Pseudo meter.
            gated_count = 0
            num_insts = sum(len(gt_mask) for gt_mask in gt_masks)
            if num_insts > cfg.max_nums:
                print(num_insts)
                bboxes, gt_masks = reduce_instances(bboxes, gt_masks, cfg.max_nums)

            hybrid_enabled = float(
                getattr(cfg, "ifp_consistency_weight", 0.0) or 0.0
            ) > 0.0
            if hybrid_enabled:
                # Main teacher/student path deliberately receives no prompt.
                # IFP is an auxiliary branch only, so prompt errors cannot
                # overwrite the no-prompt pseudo-label target.
                clean_prompts = None
                student_prompts = None
                ifp_prompts = (prompt_generator(images_weak, gt_masks)
                               if getattr(prompt_generator, "requires_gt_masks", False)
                               else prompt_generator(images_weak))
                ifp_prompts = apply_prompt_policy(
                    ifp_prompts, cfg.prompt_generator,
                    images_weak.shape[-2:], training=True
                )
            else:
                # Wave 5-Fix (Bug 1): the Teacher must always see the clean
                # generator output. Prompt corruption is a Student-only trick.
                clean_prompts = (prompt_generator(images_weak, gt_masks)
                                 if getattr(prompt_generator, "requires_gt_masks", False)
                                 else prompt_generator(images_weak))
                student_base = clean_prompts
                if (
                    cfg.prompt_generator.backend != "no-prompt"
                    and cfg.prompt_generator.labeled_prompt_mode in {"gt", "mixed"}
                ):
                    student_base = _replace_labeled_prompts(
                        clean_prompts, gt_masks, has_gts,
                        cfg.prompt_generator.labeled_gt_prompt_probability,
                    )
                clean_prompts, student_prompts = _split_teacher_student_prompts(
                    clean_prompts, student_base, cfg.prompt_generator,
                    images_weak.shape[-2:],
                )

            has_unlabeled = any(not bool(has_gt) for has_gt in has_gts)
            # The EMA Teacher is not passed through ``fabric.setup()``, so it
            # needs Fabric's autocast context explicitly. Student forward is
            # autocast by the Fabric-wrapped module itself.
            with torch.inference_mode(), fabric.autocast():
                if has_unlabeled and unsup_enabled:
                    if teacher_model is None:
                        raise RuntimeError("Unlabeled samples require an EMA Teacher model.")
                    if anchor_model is not None:
                        anchor_image_embeds, anchor_masks, anchor_iou_predictions, anchor_res_masks = anchor_model(images_weak, clean_prompts)
                        # Do not keep the frozen anchor's activation cache alive.
                        anchor_model.image_embeddings = None
                        anchor_model.vision_pos_enc = None
                        anchor_model.high_res_feats = None
                    else:
                        anchor_image_embeds = None
                        anchor_masks = [None] * batch_size
                        anchor_res_masks = [None] * batch_size
                    if (
                        prompt_generator is not None
                        and cfg.prompt_generator.iterative_pseudo.enabled
                        and not soft_tta_enabled
                    ):
                        iterative_cfg = cfg.prompt_generator.iterative_pseudo
                        (
                            _soft_image_embeds,
                            soft_masks,
                            _soft_iou_predictions,
                            _soft_res_masks,
                        ) = prompt_generator.iterative_teacher_pseudo_labels(
                            teacher_model,
                            images_weak,
                            max_iters=iterative_cfg.max_iters,
                            teacher_iou_threshold=iterative_cfg.teacher_iou_threshold,
                            min_new_pixels=iterative_cfg.min_new_pixels,
                            min_new_area_ratio=iterative_cfg.min_new_area_ratio,
                            max_mask_area_ratio=iterative_cfg.max_mask_area_ratio,
                            min_overlap_ratio=iterative_cfg.min_overlap_ratio,
                            max_new_area_ratio=iterative_cfg.max_new_area_ratio,
                        )
                    else:
                        # Non-iterative Teacher (direct forward).
                        if soft_tta_enabled and has_unlabeled:
                            # TTA: average original + horizontal-flip views.
                            # Bug 2 fix: the flipped view mirrors in_mask AND
                            # maps every point x to (W - 1 - x); otherwise a
                            # laterally offset polyp keeps a point that now
                            # lands on background and the teacher collapses.
                            _, orig_logits, orig_ious, _ = teacher_model(images_weak, clean_prompts)
                            hflip_imgs = torch.flip(images_weak, [-1])
                            hflip_prompts = _flip_prompts_horizontal(
                                clean_prompts, images_weak.shape[-1]
                            )
                            _, hflip_logits, hflip_ious, _ = teacher_model(hflip_imgs, hflip_prompts)
                            soft_masks = []
                            soft_probs = []
                            soft_weights = []
                            for i in range(batch_size):
                                orig_p = torch.sigmoid(orig_logits[i].detach().clone().float())
                                hf_p = torch.sigmoid(
                                    torch.flip(hflip_logits[i].detach().clone().float(), [-1])
                                )
                                P = 0.5 * (orig_p + hf_p)
                                W = (2.0 * (P - 0.5).abs()).clamp(0.0, 1.0)
                                mean_pred_iou = 0.5 * (
                                    float(orig_ious[i].reshape(-1)[0].item())
                                    + float(hflip_ious[i].reshape(-1)[0].item())
                                )
                                keep, view_iou = _dual_quality_gate(
                                    P, orig_p, hf_p, mean_pred_iou,
                                    soft_tta_min_pred_iou, soft_tta_min_view_iou,
                                )
                                if not keep:
                                    # Gated samples must skip pseudo supervision AND
                                    # Copy-Paste in the same step.
                                    gated_count += 1
                                    soft_probs.append(None)
                                    soft_weights.append(None)
                                    soft_masks.append(None)
                                    continue
                                soft_probs.append(P)
                                soft_weights.append(W)
                                soft_masks.append((P > 0.5).float())
                        else:
                            _, soft_masks, _, _ = teacher_model(images_weak, clean_prompts)
                            soft_probs = [
                                torch.sigmoid(m.detach().clone().float()) if m is not None else None
                                for m in soft_masks
                            ]
                            soft_weights = [None] * batch_size
                    # The teacher cache is not needed after producing masks;
                    # retaining it increases the peak when the student runs.
                    teacher_model.image_embeddings = None
                    teacher_model.vision_pos_enc = None
                    teacher_model.high_res_feats = None
                else:
                    anchor_image_embeds = None
                    anchor_masks = [None] * batch_size
                    anchor_res_masks = [None] * batch_size
                    soft_masks = [None] * batch_size
                    soft_probs = [None] * batch_size
                    soft_weights = [None] * batch_size

            # Ensure soft_probs / soft_weights are always defined after the
            # teacher pass. The iterative_pseudo path above only sets soft_masks;
            # we build soft_probs from soft_masks here so downstream code
            # (loss loop + Copy-Paste) can rely on them.
            if soft_tta_enabled:
                for idx in range(batch_size):
                    if soft_probs[idx] is None and soft_masks[idx] is not None:
                        # iterative path: soft_masks[idx] is hard-binary from
                        # the prompt_generator; build soft probabilities by
                        # treating teacher logits as the sigmoid of that mask.
                        soft_probs[idx] = soft_masks[idx].float()
                    if soft_weights[idx] is None and soft_probs[idx] is not None:
                        soft_weights[idx] = (
                            2.0 * (soft_probs[idx] - 0.5).abs()
                        ).clamp(0.0, 1.0)
            else:
                if "soft_probs" not in locals() or any(
                    p is None for p in soft_probs
                ):
                    soft_probs = [
                        torch.sigmoid(m.detach().clone().float()) if m is not None else None
                        for m in soft_masks
                    ]
                    soft_weights = [None] * batch_size

            # ----------------------------------------------------------
            # Wave 5: scale-aware Copy-Paste on unlabeled strong views
            # ----------------------------------------------------------
            # Keep populating until we have enough labeled foreground crops
            # (cap at 30). Each batch that contains labeled samples adds more.
            if copypaste_enabled and labeled_cache.numel < 30:
                prev = labeled_cache.numel
                labeled_cache.populate(
                    images_weak.cpu(), gt_masks,
                    torch.tensor([bool(h) for h in has_gts]),
                )
                if labeled_cache.numel != prev and fabric.global_rank == 0:
                    fabric.print(
                        f"[copypaste] labeled foreground cache: "
                        f"{labeled_cache.numel} crops"
                    )

            cp_applied_mask = [False] * batch_size  # per-bool
            if copypaste_enabled and labeled_cache.numel > 0 and has_unlabeled:
                # Bug 3 fix: paste onto the CLEAN weak view, rebuild the dense
                # field from that mixed weak image, drop the conflicting point,
                # and only then re-apply photometric strong corruption. Only
                # the indices that actually receive a pasted lesion are touched.
                weak_mix_list = list(images_weak.unbind(0))
                strong_mix_list = list(images_strong.unbind(0))
                mix_targets = [None] * batch_size
                mix_weights = [None] * batch_size
                for i in range(batch_size):
                    if bool(has_gts[i]):
                        continue
                    P = soft_probs[i] if soft_probs[i] is not None else (
                        soft_masks[i].float()
                        if soft_masks[i] is not None
                        else None
                    )
                    W = soft_weights[i]
                    if P is None:
                        continue
                    if W is None:
                        W = torch.ones_like(P)
                    prompt_factory = None
                    if prompt_generator is not None:
                        requires_gt = bool(
                            getattr(prompt_generator, "requires_gt_masks", False)
                        )

                        def prompt_factory(tensor, _i=i, _req=requires_gt):
                            return (
                                prompt_generator(tensor, [gt_masks[_i]])
                                if _req else prompt_generator(tensor)
                            )

                    cp_out = _copypaste_sample(
                        weak_mix_list[i], P, W, labeled_cache,
                        prompt_factory, cfg.prompt_generator,
                        images_weak.shape[-2:],
                        dataset=str(getattr(cfg, "dataset", "Polyp")),
                        prob=copypaste_prob,
                    )
                    if cp_out is None:
                        continue
                    weak_mix, strong_mix, cp_prompt, target_mix, weight_mix = cp_out
                    if student_prompts is not None:
                        student_prompts[i] = cp_prompt
                    weak_mix_list[i] = weak_mix
                    strong_mix_list[i] = strong_mix
                    mix_targets[i] = target_mix
                    mix_weights[i] = weight_mix
                    cp_applied_mask[i] = True

                if any(cp_applied_mask):
                    images_weak = torch.stack(weak_mix_list, dim=0)
                    images_strong = torch.stack(strong_mix_list, dim=0)
                    for i in range(batch_size):
                        if cp_applied_mask[i]:
                            # Teacher output for this image no longer describes
                            # the mixed input; the synthesized target replaces it.
                            if clean_prompts is not None:
                                clean_prompts[i] = None
                            soft_probs[i] = mix_targets[i]
                            soft_weights[i] = mix_weights[i]

            if hybrid_enabled:
                # Main no-prompt path is computed exactly as in the
                # no-prompt baseline. The auxiliary IFP path runs under
                # no_grad() and no longer updates the shared encoder/LoRA.
                # The auxiliary loss therefore cannot change the main
                # solution; it is used only for soft diagnostic gating.
                pred_image_embeds = model.encode(images_strong)
                pred_masks, iou_predictions, pred_res_masks = model.decode(
                    images_strong.shape[-2:], None, prompt_mode="none"
                )
                with torch.no_grad():
                    ifp_masks, _, _ = model.decode(
                        images_strong.shape[-2:], ifp_prompts, prompt_mode="point"
                    )
            else:
                pred_image_embeds, pred_masks, iou_predictions, pred_res_masks = model(images_strong, student_prompts)   # student
            if cfg.contrast_weight <= 0 and not hybrid_enabled:
                # Avoid keeping a large feature tensor alive through the loss
                # loop when contrastive alignment is disabled.
                pred_image_embeds = None

            num_masks = sum(len(pred_mask) for pred_mask in pred_masks)
            loss_focal = torch.tensor(0., device=fabric.device)
            loss_dice = torch.tensor(0., device=fabric.device)
            loss_iou = torch.tensor(0., device=fabric.device)
            loss_anchor = torch.tensor(0., device=fabric.device)
            loss_anchor_soft = torch.tensor(0., device=fabric.device)
            loss_contra = torch.tensor(0., device=fabric.device)
            loss_iou_cal_unsup = torch.tensor(0., device=fabric.device)
            mm_enabled = bool(getattr(cfg, "train_multimask_iou", False))
            mm_weight = float(getattr(cfg, "multimask_iou_weight", 0.5) or 0.0)
            unlabeled_count = 0
            pseudo_count = 0
            unlabeled_indices = []
            agreement_gate = float(
                getattr(
                    cfg.prompt_generator.iterative_pseudo,
                    "min_student_teacher_iou",
                    0.0,
                )
                or 0.0
            )

            for i, (pred_mask, soft_mask, anchor_mask, iou_prediction) in enumerate(zip(pred_masks, soft_masks, anchor_masks, iou_predictions)):
                if bool(has_gts[i]):
                    continue
                if not unsup_enabled:
                    continue

                unlabeled_count += 1
                unlabeled_indices.append(i)
                # Multimask supervision is multi-channel; anchor terms keep
                # the legacy single-mask interface.
                pred_single = (
                    pred_mask[0:1]
                    if pred_mask.dim() == 3 and pred_mask.shape[0] > 1
                    else pred_mask
                )

                # Anchor soft-reference term: dense, stop-grad MSE between the
                # student's strong-view probability map and the frozen anchor's
                # weak-view probability map. Weak and strong views share the
                # same geometry (strong = photometric only), so no warping is
                # required. Applied before pseudo-label gating so that samples
                # rejected by the teacher gate still receive a constraint.
                if anchor_soft_weight > 0 and anchor_mask is not None:
                    p_student = torch.sigmoid(pred_single)
                    p_anchor = torch.sigmoid(anchor_mask).detach()
                    loss_anchor_soft += F.mse_loss(p_student, p_anchor, reduction="mean")

                if cfg.anchor_weight > 0:
                    if anchor_mask is None:
                        raise RuntimeError("Anchor loss requires an Anchor model.")
                    loss_anchor += dice_loss(pred_single, (anchor_mask > 0.).float())

                if soft_tta_enabled:
                    # Wave 5: use soft probability + pixel weight, never
                    # hard-threshold the teacher output.
                    P_u = soft_probs[i]
                    W_u = soft_weights[i]
                    if P_u is None:
                        continue
                    if W_u is None:
                        W_u = torch.ones_like(P_u)
                    # Bug 5 fix: reject samples whose teacher signal is too
                    # weak, or whose foreground covers an implausible share of
                    # the frame (degenerate whole-image pseudo label).
                    if float(P_u.max().item()) < 0.5:
                        continue
                    if float((P_u > 0.5).float().mean().item()) > 0.7:
                        continue
                    target_bin = (P_u > 0.5).float()
                    if agreement_gate > 0.0:
                        agreement = float(calc_iou(pred_mask, target_bin).reshape(-1)[0].item())
                        if agreement < agreement_gate:
                            gated_count += 1
                            continue
                    pseudo_count += 1
                    pred_sel, true_ious, best_k = _wta_select(pred_mask, target_bin)
                    loss_focal += wbce(pred_sel, P_u, W_u)
                    loss_dice += wdice(pred_sel, P_u, W_u)
                    iou_sel = iou_prediction
                    if mm_enabled and true_ious is not None:
                        loss_iou_cal_unsup += F.mse_loss(iou_prediction, true_ious)
                        iou_sel = iou_prediction[:, best_k:best_k + 1]
                    batch_iou = calc_iou(pred_sel, target_bin)
                    loss_iou += F.mse_loss(iou_sel, batch_iou, reduction="sum")
                else:
                    # Legacy: hard-threshold teacher logits, drop empty masks.
                    soft_mask = (soft_mask > 0.0).float()
                    if soft_mask.sum().item() == 0:
                        continue
                    if agreement_gate > 0.0:
                        agreement = float(calc_iou(pred_mask, soft_mask).reshape(-1)[0].item())
                        if agreement < agreement_gate:
                            gated_count += 1
                            continue
                    pseudo_count += 1
                    pred_sel, true_ious, best_k = _wta_select(pred_mask, soft_mask)
                    loss_focal += focal_loss(pred_sel, soft_mask)
                    loss_dice += dice_loss(pred_sel, soft_mask)
                    iou_sel = iou_prediction
                    if mm_enabled and true_ious is not None:
                        loss_iou_cal_unsup += F.mse_loss(iou_prediction, true_ious)
                        iou_sel = iou_prediction[:, best_k:best_k + 1]
                    batch_iou = calc_iou(pred_sel, soft_mask)
                    loss_iou += F.mse_loss(iou_sel, batch_iou, reduction="sum")

            # ContraLoss needs cross-image negatives. Calling it once per
            # image always gives a zero loss because its similarity matrix is
            # 1x1. Restrict it to the unlabeled subset to keep anchor/student
            # alignment independent of the GT-supervised samples.
            if cfg.contrast_weight > 0 and len(unlabeled_indices) >= 2:
                if anchor_image_embeds is None:
                    raise RuntimeError("Contrast loss requires an Anchor model.")
                indices = torch.tensor(unlabeled_indices, device=pred_image_embeds.device)
                loss_contra = contra_loss(
                    pred_image_embeds.index_select(0, indices),
                    anchor_image_embeds.index_select(0, indices),
                    torch.cat([pred_res_masks[i] for i in unlabeled_indices], dim=0),
                    torch.cat([anchor_res_masks[i] for i in unlabeled_indices], dim=0).detach(),
                )

            if pseudo_count > 0:
                loss_focal = loss_focal / pseudo_count
                loss_dice = loss_dice / pseudo_count
                loss_iou = loss_iou / pseudo_count
                loss_iou_cal_unsup = loss_iou_cal_unsup / pseudo_count
            if unlabeled_count > 0:
                loss_anchor = loss_anchor / unlabeled_count
                loss_anchor_soft = loss_anchor_soft / unlabeled_count

            # GT 监督 loss: only exposed labeled samples use ground-truth masks.
            loss_sup = torch.tensor(0., device=fabric.device)
            # Plan A: teach SAM2's IoU-prediction head what a good mask is by
            # regressing it against GT IoU on labeled samples. Only active when
            # cfg.supervised_iou_weight > 0 (default 0 keeps the old protocol).
            loss_iou_sup = torch.tensor(0., device=fabric.device)
            loss_iou_cal_sup = torch.tensor(0., device=fabric.device)
            supervised_iou_weight = float(getattr(cfg, "supervised_iou_weight", 0.0) or 0.0)
            labeled_count = 0
            for i, (pred_mask_i, gt_mask_item, has_gt) in enumerate(zip(pred_masks, gt_masks, has_gts)):
                if not bool(has_gt):
                    continue
                if gt_mask_item.dim() == 3 and gt_mask_item.shape[0] > 1:
                    gt_combined = (gt_mask_item.sum(dim=0) > 0).float()
                else:
                    gt_combined = gt_mask_item.squeeze(0).float()
                gt_target = gt_combined.unsqueeze(0)
                pred_sel, true_ious, best_k = _wta_select(pred_mask_i, gt_target)
                loss_sup += focal_loss(pred_sel, gt_combined) + dice_loss(pred_sel, gt_combined)
                if mm_enabled and true_ious is not None:
                    # Calibrate all 3 IoU logits against their true Dice IoU.
                    loss_iou_cal_sup += F.mse_loss(iou_predictions[i], true_ious)
                if supervised_iou_weight > 0:
                    gt_iou = calc_iou(pred_sel, gt_target)
                    iou_sel = (
                        iou_predictions[i][:, best_k:best_k + 1]
                        if mm_enabled and true_ious is not None
                        else iou_predictions[i]
                    )
                    loss_iou_sup += F.mse_loss(iou_sel, gt_iou, reduction='sum')
                labeled_count += 1

            if labeled_count > 0:
                loss_sup = loss_sup / labeled_count
                loss_iou_cal_sup = loss_iou_cal_sup / labeled_count
                if supervised_iou_weight > 0:
                    loss_iou_sup = loss_iou_sup / labeled_count

            # Auxiliary consistency branch: IFP is fully detached from the
            # optimiser in v3. We still report its disagreement with the main
            # no-prompt target as a diagnostic, but add NO gradient term.
            loss_ifp_consistency = torch.tensor(0., device=fabric.device)
            ifp_consistency_count = 0
            if hybrid_enabled:
                with torch.no_grad():
                    for i, ifp_mask_i in enumerate(ifp_masks):
                        if bool(has_gts[i]):
                            gt_mask_item = gt_masks[i]
                            if gt_mask_item.dim() == 3 and gt_mask_item.shape[0] > 1:
                                target_i = (gt_mask_item.sum(dim=0) > 0).float()
                            else:
                                target_i = gt_mask_item.squeeze(0).float()
                        else:
                            if soft_masks[i] is None:
                                continue
                            target_i = (soft_masks[i] > 0).float()
                        if target_i.sum().item() == 0:
                            continue
                        loss_ifp_consistency += (
                            focal_loss(ifp_mask_i, target_i) +
                            dice_loss(ifp_mask_i, target_i)
                        )
                        ifp_consistency_count += 1
                    if ifp_consistency_count > 0:
                        loss_ifp_consistency = loss_ifp_consistency / ifp_consistency_count

            # The former 20x focal term made a single bad pseudo-mask produce
            # a much larger update than several correctly supervised samples.
            teacher_loss = loss_focal + loss_dice + 0.1 * loss_iou
            rampup_epochs = max(int(cfg.unsupervised_rampup_epochs), 1)
            unsup_ramp = min(1.0, epoch / rampup_epochs)
            loss_total = (unsup_ramp * cfg.teacher_weight * teacher_loss +
                          unsup_ramp * cfg.anchor_weight * loss_anchor +
                          unsup_ramp * anchor_soft_weight * loss_anchor_soft +
                          unsup_ramp * cfg.contrast_weight * loss_contra +
                          cfg.supervised_weight * loss_sup +
                          supervised_iou_weight * loss_iou_sup +
                          mm_weight * loss_iou_cal_sup +
                          unsup_ramp * mm_weight * loss_iou_cal_unsup)
            # v3 auxiliary branch is diagnostic-only and contributes no
            # gradient to the main no-prompt objective.
            # A batch can contain only unlabeled images whose Teacher masks
            # were all rejected. It has no supervised or pseudo-label signal.
            if loss_total.requires_grad:
                fabric.backward(loss_total)
                witness = None
                if verify_update and not update_verified and any(group["lr"] > 0 for group in optimizer.param_groups):
                    decoder = dict(model.model.sam_mask_decoder.named_parameters())
                    grads = {name: param.grad for name, param in decoder.items() if param.grad is not None}
                    train_decoder = not cfg.model.freeze.mask_decoder
                    if train_decoder:
                        assert grads, "解冻 Decoder 没有梯度"
                        assert all(bool(torch.isfinite(grad).all()) for grad in grads.values()), "Decoder 梯度非有限值"
                        name = max(grads, key=lambda key: float(grads[key].abs().max()))
                        grad_max = float(grads[name].abs().max())
                        assert grad_max > 0, "Decoder 梯度全为零"
                    else:
                        assert not grads, "冻结 Decoder 意外获得梯度"
                        name, grad_max = "mask_tokens.weight", 0.0
                    param = decoder[name]
                    teacher_param = (dict(teacher_model.model.sam_mask_decoder.named_parameters())[name]
                                     if teacher_model is not None else None)
                    witness = (name, param, param.detach().clone(), teacher_param,
                               teacher_param.detach().clone() if teacher_param is not None else None, grad_max)
                optimizer.step()
                if teacher_model is not None:
                    momentum_update(model, teacher_model, momentum=cfg.ema_rate)
                if witness is not None:
                    name, param, before, teacher_param, teacher_before, grad_max = witness
                    delta = float((param.detach() - before).abs().max())
                    assert (delta == 0 if cfg.model.freeze.mask_decoder else delta > 0), "Decoder 更新与冻结配置不符"
                    ema_error = None
                    if teacher_param is not None:
                        assert not teacher_param.requires_grad and teacher_param.grad is None
                        expected = teacher_before.clone()
                        if not cfg.model.freeze.mask_decoder:
                            expected.mul_(cfg.ema_rate).add_(param.detach(), alpha=1 - cfg.ema_rate)
                        ema_error = float((teacher_param.detach() - expected).abs().max())
                        assert torch.allclose(teacher_param, expected, atol=1e-7, rtol=1e-5), "Teacher Decoder EMA 更新不符"
                    evidence = {"epoch": epoch, "batch": iter + 1, "decoder_frozen": bool(cfg.model.freeze.mask_decoder),
                                "parameter": name, "gradient_max_abs": grad_max, "student_update_max_abs": delta,
                                "teacher_ema_max_abs_error": ema_error,
                                "learning_rates": {group.get("name", str(index)): group["lr"]
                                                   for index, group in enumerate(optimizer.param_groups)}}
                    Path(cfg.out_dir, "decoder_update_check.json").write_text(json.dumps(evidence, indent=2) + "\n")
                    fabric.print(f"[decoder-update-check] {json.dumps(evidence)}")
                    update_verified = True
                scheduler.step()
            optimizer.zero_grad()
            model.image_embeddings = None
            model.vision_pos_enc = None
            model.high_res_feats = None

            batch_time.update(time.time() - end)
            end = time.time()

            focal_losses.update(loss_focal.item(), batch_size)
            dice_losses.update(loss_dice.item(), batch_size)
            iou_losses.update(loss_iou.item(), batch_size)
            teacher_losses.update(teacher_loss.item(), batch_size)
            anchor_losses.update(loss_anchor.item(), batch_size)
            anchor_soft_losses.update(loss_anchor_soft.item(), batch_size)
            contra_losses.update(loss_contra.item(), batch_size)
            sup_losses.update(loss_sup.item(), batch_size)
            ifp_consistency_losses.update(loss_ifp_consistency.item(), batch_size)
            ifp_consistency_counts.update(ifp_consistency_count, batch_size)
            labeled_counts.update(labeled_count, batch_size)
            unlabeled_counts.update(unlabeled_count, batch_size)
            pseudo_counts.update(pseudo_count, batch_size)
            gated_counts.update(gated_count, batch_size)
            total_losses.update(loss_total.item(), batch_size)

            fabric.print(f'Epoch: [{epoch}][{iter + 1}/{len(train_dataloader)}]'
                         f' | Time [{batch_time.val:.3f}s ({batch_time.avg:.3f}s)]'
                         f' | Data [{data_time.val:.3f}s ({data_time.avg:.3f}s)]'
                         f' | Focal Loss [{focal_losses.val:.4f} ({focal_losses.avg:.4f})]'
                         f' | Dice Loss [{dice_losses.val:.4f} ({dice_losses.avg:.4f})]'
                         f' | IoU Loss [{iou_losses.val:.4f} ({iou_losses.avg:.4f})]'
                         f' | Teacher Loss [{teacher_losses.val:.4f} ({teacher_losses.avg:.4f})]'
                         f' | Anchor Loss [{anchor_losses.val:.4f} ({anchor_losses.avg:.4f})]'
                         f' | Anchor Soft [{anchor_soft_losses.val:.4f} ({anchor_soft_losses.avg:.4f})]'
                         f' | Contrast Loss [{contra_losses.val:.4f} ({contra_losses.avg:.4f})]'
                         f' | Supervised Loss [{sup_losses.val:.4f} ({sup_losses.avg:.4f})]'
                         f' | IFP Consistency [{ifp_consistency_losses.val:.4f} ({ifp_consistency_losses.avg:.4f})]'
                         f' | IFP Count [{ifp_consistency_counts.val:.0f} ({ifp_consistency_counts.avg:.2f})]'
                         f' | Labeled Count [{labeled_counts.val:.0f} ({labeled_counts.avg:.2f})]'
                         f' | Unlabeled Count [{unlabeled_counts.val:.0f} ({unlabeled_counts.avg:.2f})]'
                         f' | Valid Pseudo [{pseudo_counts.val:.0f} ({pseudo_counts.avg:.2f})]'
                         f' | Gated Pseudo [{gated_counts.val:.0f} ({gated_counts.avg:.2f})]'
                         f' | Total Loss [{total_losses.val:.4f} ({total_losses.avg:.4f})]'
                         f' | Supervised IoU Loss [{iou_sup_losses.val:.4f} ({iou_sup_losses.avg:.4f})]')

            iou_sup_losses.update(loss_iou_sup.item(), batch_size)
            loss_logger = {"Focal Loss": focal_losses.avg, "Dice Loss": dice_losses.avg,
                "IoU Loss": iou_losses.avg, "Teacher Loss": teacher_losses.avg,
                "Anchor Loss": anchor_losses.avg, "Contrast Loss": contra_losses.avg,
                "Anchor Soft Loss": anchor_soft_losses.avg,
                "Supervised Loss": sup_losses.avg, "IFP Consistency": ifp_consistency_losses.avg,
                "IFP Count": ifp_consistency_counts.avg, "Labeled Count": labeled_counts.avg,
                "Unlabeled Count": unlabeled_counts.avg, "Valid Pseudo": pseudo_counts.avg,
                "Gated Pseudo": gated_counts.avg,
                "Total Loss": total_losses.avg}
            fabric.log_dict(loss_logger, num_iter * (epoch - 1) + iter)

        if epoch % cfg.eval_interval == 0:
            student_iou, student_f1 = validate(
                fabric, cfg, model, dino, val_dataloader, image_prompt_path, mask_prompt_path,
                f"{cfg.name}_student", epoch,
                prompt_generator=eval_prompt_generator,
            )
            save_dir = os.path.join(cfg.out_dir, "save")
            if student_iou > best_student_iou:
                save_evaluated_checkpoint(
                    fabric, os.path.join(save_dir, "best-student.pth"), model,
                    source_model="student", epoch=epoch, mean_iou=student_iou,
                    mean_f1=student_f1, optimizer=optimizer,
                )
                best_student_iou = student_iou



def configure_opt(cfg: Box, model: Model, steps_per_epoch: int | None = None):

    schedule = str(getattr(cfg.opt, "lr_schedule", "step"))
    floor = float(getattr(cfg.opt, "cosine_floor", 0.05))
    total_steps = None
    if schedule == "cosine" and steps_per_epoch:
        total_steps = max(1, int(cfg.num_epochs) * int(steps_per_epoch))

    def lr_lambda(step):
        if step < cfg.opt.warmup_steps:
            return step / cfg.opt.warmup_steps
        if total_steps is not None:
            progress = min(
                1.0,
                (step - cfg.opt.warmup_steps) / max(1, total_steps - cfg.opt.warmup_steps),
            )
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        elif step < cfg.opt.steps[0]:
            return 1.0
        elif step < cfg.opt.steps[1]:
            return 1 / cfg.opt.decay_factor
        else:
            return 1 / (cfg.opt.decay_factor**2)

    trainable = [(name, param) for name, param in model.model.named_parameters() if param.requires_grad]
    decoder = [param for name, param in trainable if name.startswith("sam_mask_decoder.")]
    dense_prompt = [param for name, param in trainable
                    if name.startswith("sam_prompt_encoder.")]
    other = [param for name, param in trainable
             if not name.startswith("sam_mask_decoder.")
             and not name.startswith("sam_prompt_encoder.")]
    groups = [{"params": other, "lr": cfg.opt.learning_rate, "name": "encoder_lora"}]
    if decoder:
        decoder_lr = getattr(cfg.opt, "decoder_learning_rate", None)
        decoder_lr = cfg.opt.learning_rate * 0.1 if decoder_lr is None else float(decoder_lr)
        groups.append({"params": decoder, "lr": decoder_lr, "name": "mask_decoder"})
    if dense_prompt:
        # 只有显式解冻时才非空（约 4.9K 参数），沿用 decoder 的学习率。
        decoder_lr = getattr(cfg.opt, "decoder_learning_rate", None)
        decoder_lr = cfg.opt.learning_rate * 0.1 if decoder_lr is None else float(decoder_lr)
        groups.append({"params": dense_prompt, "lr": decoder_lr, "name": "dense_prompt"})
    optimizer = torch.optim.Adam(groups, weight_decay=cfg.opt.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return optimizer, scheduler


def corrupt_main(cfg):
    for corrupt in cfg.corruptions:
        cfg.corrupt = corrupt
        cfg.name = corrupt
        main(cfg)


def main(cfg: Box) -> None:
    # IFP supplies point prompts at runtime; legacy file-based prompt paths
    # are optional and remain unused by this retained workflow.
    image_prompt_path = getattr(cfg, "image_prompt_path", None)
    mask_prompt_path = getattr(cfg, "mask_prompt_path", None)
    cfg.out_dir = os.path.join(cfg.out_dir, cfg.dataset)

    gpu_ids = cfg.gpu_ids.split(',')
    num_devices = len(gpu_ids)

    fabric = L.Fabric(accelerator="auto",
                      devices=num_devices,
                      strategy="auto",
                      precision=getattr(cfg, "precision", "32-true"),
                      loggers=[TensorBoardLogger(cfg.out_dir)])
    fabric.launch()
    fabric.seed_everything(int(cfg.semi.seed) + fabric.global_rank)

    prompt_generator = None
    if cfg.prompt_generator.backend in {"ifp", "dino-prototype", "clip-only", "no-prompt", "gt-oracle"}:
        prompt_generator = build_prompt_generator(
            cfg.prompt_generator.backend,
            fabric.device,
            checkpoint_path=cfg.prompt_generator.alignment_checkpoint,
            background_checkpoint_path=cfg.prompt_generator.background_alignment_checkpoint or None,
            text_prompts=cfg.prompt_generator.text_prompts,
            background_text_prompts=cfg.prompt_generator.background_text_prompts or None,
            dino_variant=cfg.prompt_generator.dino_variant,
            clip_variant=cfg.prompt_generator.clip_variant,
            ifp_root=cfg.prompt_generator.ifp_root,
            resize=cfg.prompt_generator.resize or None,
            score_threshold=cfg.prompt_generator.score_threshold,
            max_positive_points=cfg.prompt_generator.max_positive_points,
            min_positive_points=cfg.prompt_generator.min_positive_points,
            include_box=cfg.prompt_generator.include_box,
            dense_mask=bool(getattr(cfg.prompt_generator, "use_dense_mask_prompt", False)),
            dense_mask_form=str(getattr(cfg.prompt_generator, "dense_mask_form", "q75_2")),
            pure_dense_prompt=bool(getattr(cfg.prompt_generator, "pure_dense_prompt", False)),
            dense_dino_resize=str(getattr(cfg.prompt_generator, "dense_dino_resize", "")),
        )
        dino = None
    else:
        raise ValueError(f"Unsupported prompt backend: {cfg.prompt_generator.backend}")

    hybrid_enabled = float(getattr(cfg, "ifp_consistency_weight", 0.0) or 0.0) > 0.0
    eval_prompt_generator = None if hybrid_enabled else prompt_generator

    if fabric.global_rank == 0:
        os.makedirs(os.path.join(cfg.out_dir, "save"), exist_ok=True)
        create_csv(os.path.join(cfg.out_dir, "metrics.csv"), csv_head=cfg.csv_keys)

    with fabric.device:
        model = Model(cfg)
        model.setup()

    load_datasets = call_load_dataset(cfg)
    train_data, val_data = load_datasets(cfg, model.image_size)
    optimizer, scheduler = configure_opt(cfg, model, steps_per_epoch=len(train_data))
    if bool(getattr(cfg, "verify_decoder_update", False)):
        decoder_params = list(model.model.sam_mask_decoder.parameters())
        assert all(param.requires_grad == (not cfg.model.freeze.mask_decoder) for param in decoder_params)
        hashes = {}
        for group_name, predicate in (
            ("encoder_lora", lambda name: "linear_a" in name or "linear_b" in name),
            ("mask_decoder", lambda name: name.startswith("sam_mask_decoder.")),
        ):
            digest = hashlib.sha256()
            for name, param in model.model.named_parameters():
                if predicate(name):
                    digest.update(name.encode())
                    digest.update(param.detach().float().cpu().contiguous().numpy().tobytes())
            hashes[group_name] = digest.hexdigest()
        runtime = {
            "decoder_frozen": bool(cfg.model.freeze.mask_decoder), "image_size": model.image_size,
            "decoder_parameters": sum(param.numel() for param in decoder_params),
            "decoder_trainable_parameters": sum(param.numel() for param in decoder_params if param.requires_grad),
            "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
            "optimizer_groups": [{"name": group.get("name"), "base_lr": group["initial_lr"],
                                  "parameters": sum(param.numel() for param in group["params"])}
                                 for group in optimizer.param_groups],
            "initial_sha256": hashes, "training_batches_per_epoch": len(train_data),
        }
        Path(cfg.out_dir, "training_setup.json").write_text(json.dumps(runtime, indent=2) + "\n")
        fabric.print(f"[training-setup] {json.dumps(runtime)}")

    train_data = fabric._setup_dataloader(train_data)
    val_data = fabric._setup_dataloader(val_data)
    model, optimizer = fabric.setup(model, optimizer)

    if cfg.resume and cfg.model.ckpt is not None:
        full_checkpoint = fabric.load(cfg.model.ckpt)
        model.load_state_dict(full_checkpoint["model"])
        optimizer.load_state_dict(full_checkpoint["optimizer"])

    fully_supervised = cfg.semi.labeled_ratio >= 1.0
    # The Anchor has no role when neither of its losses is enabled. Avoid
    # keeping a full frozen SAM2 copy and running its inference in that case.
    needs_anchor = cfg.anchor_weight > 0 or cfg.contrast_weight > 0
    anchor_model = None if fully_supervised or not needs_anchor else copy_model(model)
    teacher_model = None if fully_supervised else copy_model(model)
    if teacher_model is not None:
        # Module ②: the Teacher must stay in eval mode, otherwise its decoder
        # would emit the 3 training candidates instead of one selected mask and
        # silently broadcast them into the pseudo-label target.
        teacher_model.eval()

    validate(
        fabric, cfg, model, dino, val_data, image_prompt_path, mask_prompt_path, name=cfg.name, epoch=0,
        prompt_generator=eval_prompt_generator,
    )
    train_sam(
        cfg, fabric, model, dino, teacher_model, anchor_model, optimizer, scheduler, train_data, val_data,
        image_prompt_path, mask_prompt_path, prompt_generator=prompt_generator,
        eval_prompt_generator=eval_prompt_generator,
    )

    final_test_list = str(getattr(cfg.datasets[cfg.dataset], "final_test_list", ""))
    if final_test_list:
        best_path = os.path.join(cfg.out_dir, "save", "best-student.pth")
        checkpoint = fabric.load(best_path)
        model.load_state_dict(checkpoint["model"])
        cfg.datasets[cfg.dataset].test_list = final_test_list
        _, test_data = load_datasets(cfg, model.image_size)
        test_data = fabric._setup_dataloader(test_data)
        validate(
            fabric, cfg, model, dino, test_data, image_prompt_path, mask_prompt_path,
            name=f"{cfg.name}_final_test_best_student",
            epoch=int(checkpoint.get("epoch", cfg.num_epochs)),
            prompt_generator=eval_prompt_generator,
        )

    del model, teacher_model, anchor_model, train_data, val_data


def cli() -> None:
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu_ids
    main(cfg)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    cli()
