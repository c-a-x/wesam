#!/usr/bin/env python3
"""Evaluate frozen SAM2 with GT interior points (no training at all).

Purpose: isolate how much of the "GT-point oracle" score comes from the trained
weights versus from reading the GT mask at test time. run_gt_oracle_full.py
trains with backend="gt-oracle" (teacher_weight=0, semi disabled), so its 82.12
IoU on ISIC mixes both effects. This script keeps SAM2 at its pretrained
weights and only swaps the prompt source, giving the pure "GT point + frozen
model" upper reference.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import cfg  # noqa: E402
from datasets.ISIC import ISICDataset  # noqa: E402
from datasets.tools import ResizeAndPad  # noqa: E402
from model import Model  # noqa: E402
from utils.eval_utils import AverageMeter, combine_instance_masks, remove_padding  # noqa: E402


def collate_export(batch):
    names, paddings, original_images, _, _, images, _, masks = zip(*batch)
    return names, paddings, original_images, torch.stack(images), masks


def gt_point_prompt(gt_mask: torch.Tensor, device) -> dict:
    """One positive point sampled from the GT mask interior.

    ``in_points`` must be a (coords, labels) tuple: model.decode() unpacks
    in_points[0] as coordinates and in_points[1] as labels.
    """
    if gt_mask.dim() == 3:
        gt_mask = gt_mask.squeeze(0)
    ys, xs = torch.nonzero(gt_mask > 0, as_tuple=True)
    if ys.numel() == 0:
        h, w = gt_mask.shape[-2], gt_mask.shape[-1]
        coords = torch.tensor([[[w / 2, h / 2]]], device=device, dtype=torch.float32)
    else:
        index = torch.randint(0, ys.numel(), (1,), device=ys.device)
        y = int(ys[index].item())
        x = int(xs[index].item())
        coords = torch.tensor([[[float(x), float(y)]]], device=device, dtype=torch.float32)
    labels = torch.ones((1, 1), device=device, dtype=torch.long)
    return {"in_points": (coords, labels)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-list", type=Path, required=True)
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--logit-threshold", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "cuda" else ""
    device = torch.device(args.device)

    cfg.gpu_ids = "0"
    cfg.dataset = "ISIC"
    cfg.visual = True
    cfg.datasets["ISIC"].root_dir = str(args.root_dir)
    cfg.datasets["ISIC"].test_list = str(args.test_list)
    cfg.out_dir = str(args.result_dir)
    cfg.load_type = "soft"
    cfg.prompt = "point"
    cfg.prompt_generator.backend = "no-prompt"

    # Pretrained SAM2 weights only: Model.setup() applies cfg.load_type="soft".
    model = Model(cfg)
    model.setup()
    model.to(device).eval()

    dataset = ISICDataset(
        cfg,
        root_dir=cfg.datasets[cfg.dataset].root_dir,
        list_file=str(args.test_list),
        transform=ResizeAndPad(model.image_size),
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_export)

    output_dir = args.result_dir / "pred_masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = args.result_dir / "prediction_metrics.csv"
    ious, f1s = AverageMeter(), AverageMeter()

    with per_image_path.open("w", newline="", encoding="utf-8") as handle, torch.no_grad():
        writer = csv.DictWriter(handle, fieldnames=("image", "IoU", "F1", "prediction"))
        writer.writeheader()
        for names, paddings, original_images, images, gt_masks in dataloader:
            images = images.to(device)
            prompts = [gt_point_prompt(mask.to(device), device) for mask in gt_masks]
            _, pred_masks, _, _ = model(images, prompts)
            for name, padding, original_image, pred_mask, gt_mask in zip(
                names, paddings, original_images, pred_masks, gt_masks
            ):
                target = combine_instance_masks(gt_mask).to(device)
                prediction = (pred_mask >= args.logit_threshold).int()
                stats = smp.metrics.get_stats(prediction, target.int(), mode="binary", threshold=0.5)
                image_iou = float(smp.metrics.iou_score(*stats, reduction="micro-imagewise"))
                image_f1 = float(smp.metrics.f1_score(*stats, reduction="micro-imagewise"))
                ious.update(image_iou, 1)
                f1s.update(image_f1, 1)
                mask = remove_padding(prediction.squeeze(0).cpu(), padding).numpy().astype("uint8")
                height, width = original_image.shape[:2]
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) * 255
                path = output_dir / f"{name}.png"
                Image.fromarray(mask).save(path)
                writer.writerow({"image": name, "IoU": f"{image_iou:.6f}",
                                 "F1": f"{image_f1:.6f}", "prediction": str(path.relative_to(args.result_dir))})

    summary = {
        "setting": "frozen SAM2 (no training) + one GT interior point per image",
        "test_manifest": str(args.test_list),
        "num_images": len(dataset),
        "mean_iou": round(float(ious.avg), 6),
        "mean_f1": round(float(f1s.avg), 6),
        "mask_logit_threshold": args.logit_threshold,
        "seed": args.seed,
    }
    (args.result_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
