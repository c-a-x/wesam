"""Prompt robustness policy shared by training and evaluation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _structured_mask_noise(
    mask: torch.Tensor, grid: tuple[int, int], device: torch.device
) -> torch.Tensor:
    """Patch-level perturbations that mimic OOD dense-prior failures.

    Either 1-2 small blocks are driven to a strong negative value (a missed
    foreground response) or one smooth Gaussian blob is added (a false-positive
    mucosal response).  The perturbation happens on the low-resolution patch
    grid, before the map is upsampled back to 256x256.
    """
    gh, gw = max(1, int(grid[0])), max(1, int(grid[1]))
    low = F.adaptive_avg_pool2d(mask, (gh, gw))[0, 0]
    if bool(torch.rand((), device=device) < 0.5):
        for _ in range(int(torch.randint(1, 3, (), device=device))):
            h = int(torch.randint(2, 5, (), device=device))
            w = int(torch.randint(2, 5, (), device=device))
            h, w = min(h, gh), min(w, gw)
            r0 = int(torch.randint(0, gh - h + 1, (), device=device))
            c0 = int(torch.randint(0, gw - w + 1, (), device=device))
            low[r0:r0 + h, c0:c0 + w] = -2.0
    else:
        sigma = float(torch.empty((), device=device).uniform_(1.5, 3.0))
        peak = float(torch.empty((), device=device).uniform_(1.5, 3.0))
        r0 = float(torch.randint(0, gh, (), device=device))
        c0 = float(torch.randint(0, gw, (), device=device))
        ys = torch.arange(gh, device=device).float().view(-1, 1)
        xs = torch.arange(gw, device=device).float().view(1, -1)
        low = low + peak * torch.exp(-((ys - r0) ** 2 + (xs - c0) ** 2) / (2 * sigma ** 2))
    return F.interpolate(low.view(1, 1, gh, gw), size=(256, 256),
                         mode="bilinear", align_corners=False)


def apply_prompt_policy(
    prompts: list[dict[str, Any] | None] | None, policy: Any,
    image_shape: tuple[int, int], *, training: bool,
) -> list[dict[str, Any] | None] | None:
    """Apply confidence fallback and optional train-time prompt corruption.

    Point corruption and dense-mask corruption are handled independently: a
    dropped point keeps the dense prior (``in_mask``) and a dropped dense prior
    keeps the point.  Only when a prompt carries neither is it collapsed to
    ``None``, which keeps the historic behaviour for point-only prompts.
    """
    if prompts is None:
        return None
    threshold = getattr(policy, "fallback_confidence_threshold", None)
    jitter = float(getattr(policy, "train_point_jitter_pixels", 0.0)) if training else 0.0
    dropout = float(getattr(policy, "train_prompt_dropout", 0.0)) if training else 0.0
    mask_dropout = float(getattr(policy, "train_dense_mask_dropout", 0.0)) if training else 0.0
    mask_noise = float(getattr(policy, "train_dense_mask_noise_std", 0.0)) if training else 0.0
    structured = bool(getattr(policy, "train_dense_structured_noise", False)) if training else False
    if not 0.0 <= dropout <= 1.0:
        raise ValueError("train_prompt_dropout must be in [0, 1]")
    if not 0.0 <= mask_dropout <= 1.0:
        raise ValueError("train_dense_mask_dropout must be in [0, 1]")

    height, width = image_shape
    result: list[dict[str, Any] | None] = []
    for prompt in prompts:
        if prompt is None:
            result.append(None)
            continue

        updated = dict(prompt)
        points = updated.get("in_points")
        dense = updated.get("in_mask")

        confidence = updated.get("confidence")
        if threshold is not None and confidence is not None and float(confidence) < float(threshold):
            # Historic behaviour drops the whole prompt; with a dense prior the
            # mask is kept and only the unreliable point is removed.
            if dense is None:
                result.append(None)
                continue
            updated["in_points"] = None
            updated["in_box"] = None
            points = None

        if dropout and points is not None and bool(torch.rand((), device=points[0].device) < dropout):
            if dense is None:
                result.append(None)
                continue
            updated["in_points"] = None
            updated["in_box"] = None
            points = None

        if points is not None and jitter:
            coords, labels = points
            coords = coords.clone()
            coords.add_(torch.empty_like(coords).uniform_(-jitter, jitter))
            coords[..., 0].clamp_(0, width - 1)
            coords[..., 1].clamp_(0, height - 1)
            updated["in_points"] = (coords, labels)

        if dense is not None and mask_dropout and bool(
                torch.rand((), device=dense.device) < mask_dropout):
            updated["in_mask"] = None
            dense = None
        if dense is not None and structured:
            grid = updated.get("in_mask_grid", (32, 32))
            updated["in_mask"] = _structured_mask_noise(dense, grid, dense.device)
            dense = updated["in_mask"]
        if dense is not None and mask_noise:
            updated["in_mask"] = dense + torch.randn_like(dense) * mask_noise

        result.append(updated)
    return result
