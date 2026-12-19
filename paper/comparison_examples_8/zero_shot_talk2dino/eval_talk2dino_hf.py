#!/usr/bin/env python3
"""Zero-shot Talk2DINO (official HF checkpoint) on ISIC-2018 and five polyp domains.

Cross-validates eval_talk2dino_zero.py (hand-assembled local weights) against the
official HuggingFace release lorebianchi98/Talk2DINO-ViTB (DINOv2 ViT-B/14+reg,
CLIP ViT-B/16, COCO-pretrained projection), downloaded via the hf-mirror.com
mirror into Talk2DINO/hf_checkpoint.

Same two threshold-free protocols as the local-weight run:
  A: mask = argmax(cos(patch, fg_text), cos(patch, bg_text))
  B: mask = cos(patch, fg_text) > 0
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_talk2dino_zero import BG_PROMPTS, DATASETS, DEVICE, FG_PROMPTS, OUT_DIR, dice_iou  # noqa: E402

MODEL_DIR = Path("/datanas01/nas01/Student-home/2024U/YBC/Talk2DINO/hf_checkpoint")
BATCH = 16


def load_model():
    sys.path.insert(0, str(HERE))
    from t2d_pkg.configuration_talk2dino import Talk2DINOConfig
    from t2d_pkg.modeling_talk2dino import Talk2DINO
    from safetensors.torch import load_file

    cfg = Talk2DINOConfig(**json.load(open(MODEL_DIR / "config.json")))
    model = Talk2DINO(cfg)
    sd = load_file(MODEL_DIR / "model.safetensors")
    model.to_empty(device=DEVICE)
    model.load_state_dict(sd, strict=False)
    return model.to(DEVICE).eval()


@torch.no_grad()
def text_vec(model, prompts):
    feats = model.encode_text(prompts)  # [N, 768] projected
    return F.normalize(feats.float().mean(dim=0, keepdim=True), dim=-1)


@torch.no_grad()
def sim_maps(model, images):
    """[B, H, W] foreground/background similarity maps for a list of PIL images."""
    tokens = model.encode_image(images)  # [B, 1369, 768]
    return tokens


def main():
    t0 = time.time()
    print("loading official HF Talk2DINO-ViTB ...", flush=True)
    model = load_model()
    print(f"model ready ({time.time()-t0:.0f}s)", flush=True)

    results = []
    for ds_name, img_dir, mask_dir, img_ext, mask_suffix in DATASETS:
        images = sorted(img_dir.glob(f"*{img_ext}"))
        fg_vec = text_vec(model, FG_PROMPTS[ds_name])
        bg_vec = text_vec(model, BG_PROMPTS[ds_name])
        stats = {"A": [], "B": []}
        for start in range(0, len(images), BATCH):
            batch_paths = images[start:start + BATCH]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            sizes = [im.size for im in imgs]
            tokens = sim_maps(model, imgs).float()  # [B, 1369, 768]
            tn = F.normalize(tokens, dim=-1)
            sim_fg = (fg_vec @ tn.transpose(1, 2)).squeeze(1).reshape(-1, 37, 37)  # [B,37,37]
            sim_bg = (bg_vec @ tn.transpose(1, 2)).squeeze(1).reshape(-1, 37, 37)
            for j, img_path in enumerate(batch_paths):
                W, H = sizes[j]
                up_fg = F.interpolate(sim_fg[j:j+1, None], size=(H, W), mode="bilinear",
                                      align_corners=False)[0, 0].cpu().numpy()
                up_bg = F.interpolate(sim_bg[j:j+1, None], size=(H, W), mode="bilinear",
                                      align_corners=False)[0, 0].cpu().numpy()
                gt = np.asarray(Image.open(mask_dir / (img_path.stem + mask_suffix)).convert("L")) > 127
                for proto, pred in (("A", up_fg > up_bg), ("B", up_fg > 0.0)):
                    d, i = dice_iou(pred, gt)
                    stats[proto].append((d, i))
            done = min(start + BATCH, len(images))
            if done % 100 < BATCH or done == len(images):
                print(f"  {ds_name}: {done}/{len(images)} ({time.time()-t0:.0f}s)", flush=True)

        for proto in ("A", "B"):
            arr = np.array(stats[proto]) * 100.0
            results.append({
                "dataset": ds_name, "protocol": proto, "n": len(arr),
                "dice": f"{arr[:, 0].mean():.2f}", "iou": f"{arr[:, 1].mean():.2f}",
                "dice_std": f"{arr[:, 0].std():.2f}", "iou_std": f"{arr[:, 1].std():.2f}",
            })
            print(f"{ds_name:20s} proto {proto}: Dice {arr[:,0].mean():6.2f}  IoU {arr[:,1].mean():6.2f}  (n={len(arr)})", flush=True)

    for proto in ("A", "B"):
        sel = [r for r in results if r["protocol"] == proto]
        results.append({
            "dataset": "Mean (6 datasets)", "protocol": proto, "n": sum(r["n"] for r in sel),
            "dice": f"{np.mean([float(r['dice']) for r in sel]):.2f}",
            "iou": f"{np.mean([float(r['iou']) for r in sel]):.2f}",
            "dice_std": "-", "iou_std": "-",
        })

    out_csv = OUT_DIR / "results_talk2dino_hf.csv"
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "protocol", "n", "dice", "iou", "dice_std", "iou_std"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nsaved: {out_csv}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
