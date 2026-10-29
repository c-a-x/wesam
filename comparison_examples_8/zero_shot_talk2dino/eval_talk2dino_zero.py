#!/usr/bin/env python3
"""Zero-shot Talk2DINO baseline on ISIC-2018 and five polyp domains.

Standalone evaluation (no SAM2, no semi-supervised training, no medical
fine-tuning): the COCO-pretrained Talk2DINO projection (DINOv3-ViTB config,
weights shipped in the Talk2DINO repo) maps CLIP ViT-B/16 text embeddings
into the local DINOv3-ViTB patch space; the per-patch cosine similarity to
the foreground / background text gives the segmentation mask.

Protocol (threshold-free, no test-set tuning):
  A (primary): mask = argmax(cos(patch, fg_text), cos(patch, bg_text))
  B (secondary): mask = cos(patch, fg_text) > 0

Backbones are all local:
  DINOv3-ViTB  DuetSAM/assets/DINO/dinov3/dinov3_vitb16_pretrain_lvd1689m-*.pth
  CLIP ViT-B/16 DuetSAM/assets/CLIP/openai/ViT-B-16.pt (OpenAI original)
  Projection   Talk2DINO/repo/weights/dinov3_vitb_mlp_infonce.pth

Outputs: results_talk2dino_zero.csv  (per dataset x protocol: mean Dice/IoU %)
         examples/*.png              (a few similarity-map sanity checks)
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WESAM2 = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM")
sys.path.insert(0, str(WESAM2))
from ifp_alignment.common import load_dino_model, extract_patch_tokens  # noqa: E402
import clip  # noqa: E402

T2D = Path("/datanas01/nas01/Student-home/2024U/YBC/Talk2DINO/repo")
CFG = T2D / "configs" / "dinov3_vitb_mlp_infonce.yaml"
WTS = T2D / "weights" / "dinov3_vitb_mlp_infonce.pth"
CLIP_PATH = WESAM2 / "assets" / "CLIP" / "openai" / "ViT-B-16.pt"
DATA = WESAM2 / "Data"
OUT_DIR = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/comparison_examples_8/zero_shot_talk2dino")

DEVICE = "cuda:0"
RESIZE = 512           # DINOv3-ViTB input (patch 16 -> 32x32 grid)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

FG_PROMPTS = {
    "ISIC2018": ["a dermoscopic photo of a skin lesion"],
    "Kvasir": ["a colonoscopy image of a polyp",
               "an endoscopic view showing a colorectal polyp",
               "a gastrointestinal endoscopy image with a visible polyp"],
    "CVC-ClinicDB": ["a colonoscopy image of a polyp",
                     "an endoscopic view showing a colorectal polyp",
                     "a gastrointestinal endoscopy image with a visible polyp"],
    "CVC-ColonDB": ["a colonoscopy image of a polyp",
                    "an endoscopic view showing a colorectal polyp",
                    "a gastrointestinal endoscopy image with a visible polyp"],
    "CVC-300": ["a colonoscopy image of a polyp",
                "an endoscopic view showing a colorectal polyp",
                "a gastrointestinal endoscopy image with a visible polyp"],
    "ETIS-LaribPolypDB": ["a colonoscopy image of a polyp",
                          "an endoscopic view showing a colorectal polyp",
                          "a gastrointestinal endoscopy image with a visible polyp"],
}
BG_PROMPTS = {
    "ISIC2018": ["a dermoscopic photo of healthy skin",
                 "a clinical photograph of normal skin"],
    "Kvasir": ["a colonoscopy image of normal tissue",
               "an endoscopic view of healthy mucosa"],
    "CVC-ClinicDB": ["a colonoscopy image of normal tissue",
                     "an endoscopic view of healthy mucosa"],
    "CVC-ColonDB": ["a colonoscopy image of normal tissue",
                    "an endoscopic view of healthy mucosa"],
    "CVC-300": ["a colonoscopy image of normal tissue",
                "an endoscopic view of healthy mucosa"],
    "ETIS-LaribPolypDB": ["a colonoscopy image of normal tissue",
                          "an endoscopic view of healthy mucosa"],
}
DATASETS = [
    ("ISIC2018", DATA / "ISIC2018" / "test" / "images", DATA / "ISIC2018" / "test" / "masks", ".jpg", "_segmentation.png"),
    ("Kvasir", DATA / "kvasir-seg/organized/Kvasir/test/images", DATA / "kvasir-seg/organized/Kvasir/test/masks", ".png", ".png"),
    ("CVC-ClinicDB", DATA / "kvasir-seg/organized/CVC-ClinicDB/test/images", DATA / "kvasir-seg/organized/CVC-ClinicDB/test/masks", ".png", ".png"),
    ("CVC-ColonDB", DATA / "kvasir-seg/organized/CVC-ColonDB/test/images", DATA / "kvasir-seg/organized/CVC-ColonDB/test/masks", ".png", ".png"),
    ("CVC-300", DATA / "kvasir-seg/organized/CVC-300/test/images", DATA / "kvasir-seg/organized/CVC-300/test/masks", ".png", ".png"),
    ("ETIS-LaribPolypDB", DATA / "kvasir-seg/organized/ETIS-LaribPolypDB/test/images", DATA / "kvasir-seg/organized/ETIS-LaribPolypDB/test/masks", ".png", ".png"),
]


class ProjectionLayer(nn.Module):
    """Minimal replica of Talk2DINO src.model.ProjectionLayer (CLIP text -> DINO space)."""

    def __init__(self, act, hidden_layer: bool, dino_embed_dim: int = 768, clip_embed_dim: int = 512):
        super().__init__()
        self.linear_layer = nn.Linear(clip_embed_dim, dino_embed_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(dino_embed_dim, dino_embed_dim) for _ in range(1 if hidden_layer else 0)]
        )
        self.act = act

    def project_clip_txt(self, textual_embedding: torch.Tensor) -> torch.Tensor:
        x = self.linear_layer(textual_embedding.float())
        for hidden_layer in self.hidden_layers:
            if self.act is not None:
                x = self.act(x)
            x = hidden_layer(x)
        return x

    def load_state_dict(self, state_dict, strict=True):
        if "linear_layer2.weight" in state_dict:
            state_dict["hidden_layers.0.weight"] = state_dict.pop("linear_layer2.weight")
            state_dict["hidden_layers.0.bias"] = state_dict.pop("linear_layer2.bias")
        super().load_state_dict(state_dict, strict)


def load_projection() -> ProjectionLayer:
    # config: act tanh, hidden_layer True, dino_embed_dim 768 (clip_embed_dim defaults to 512)
    proj = ProjectionLayer(act=nn.Tanh(), hidden_layer=True, dino_embed_dim=768, clip_embed_dim=512)
    state = torch.load(WTS, map_location="cpu", weights_only=False)
    proj.load_state_dict(state)
    return proj.to(DEVICE).eval()


@torch.no_grad()
def projected_text(proj, clip_model, prompts):
    """CLIP text features -> Talk2DINO projection -> normalized [1, 768]."""
    tokens = clip.tokenize(prompts).to(DEVICE)
    feats = clip_model.encode_text(tokens).float().mean(dim=0, keepdim=True)
    return F.normalize(proj.project_clip_txt(feats), dim=-1)


@torch.no_grad()
def patch_tokens(dino, img_tensor):
    """DINOv3 patch tokens [gh*gw, 768] and the (gh, gw) grid."""
    x = F.interpolate(img_tensor, size=(RESIZE, RESIZE), mode="bicubic", align_corners=False)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    tokens, (gh, gw) = extract_patch_tokens(dino, x, RESIZE, 16)
    return F.normalize(tokens[0], dim=-1), (gh, gw)


def dice_iou(pred: np.ndarray, gt: np.ndarray):
    p = pred.astype(bool)
    g = gt.astype(bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    dice = 2.0 * inter / (p.sum() + g.sum()) if (p.sum() + g.sum()) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    return dice, iou


def main():
    t0 = time.time()
    print("loading backbones ...", flush=True)
    dino = load_dino_model("dino3b", DEVICE, ifp_root=str(WESAM2 / "assets"))
    clip_model, _ = clip.load(str(CLIP_PATH), device=DEVICE)
    clip_model = clip_model.float().eval()
    proj = load_projection()
    print(f"backbones ready ({time.time()-t0:.0f}s)", flush=True)

    (OUT_DIR / "examples").mkdir(parents=True, exist_ok=True)
    results = []
    examples_saved = 0

    for ds_name, img_dir, mask_dir, img_ext, mask_suffix in DATASETS:
        images = sorted(img_dir.glob(f"*{img_ext}"))
        fg_vec = projected_text(proj, clip_model, FG_PROMPTS[ds_name])
        bg_vec = projected_text(proj, clip_model, BG_PROMPTS[ds_name])
        stats = {"A": [], "B": []}
        for idx, img_path in enumerate(images):
            mask_path = mask_dir / (img_path.stem + mask_suffix)
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            tensor = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(DEVICE)
            tokens, (gh, gw) = patch_tokens(dino, tensor)
            sim_fg = (fg_vec @ tokens.T).reshape(gh, gw)
            sim_bg = (bg_vec @ tokens.T).reshape(gh, gw)
            both = F.interpolate(torch.stack([sim_fg, sim_bg])[None], size=(H, W),
                                 mode="bilinear", align_corners=False)[0].cpu().numpy()
            up_fg, up_bg = both[0], both[1]
            gt = np.asarray(Image.open(mask_path).convert("L")) > 127
            for proto, pred in (("A", up_fg > up_bg), ("B", up_fg > 0.0)):
                d, i = dice_iou(pred, gt)
                stats[proto].append((d, i))
            if examples_saved < 3:
                vis = np.zeros((H, W, 3), dtype=np.uint8)
                vis[..., 0] = (np.clip(up_fg, -1, 1) * 127 + 128).astype(np.uint8)
                vis[..., 1] = (np.clip(up_bg, -1, 1) * 127 + 128).astype(np.uint8)
                overlay = (np.asarray(img) * 0.5 + vis * 0.5).astype(np.uint8)
                Image.fromarray(overlay).save(OUT_DIR / "examples" / f"{ds_name}_{img_path.stem}_fgR_bgG.png")
                examples_saved += 1
            if (idx + 1) % 100 == 0:
                print(f"  {ds_name}: {idx+1}/{len(images)} ({time.time()-t0:.0f}s)", flush=True)

        for proto in ("A", "B"):
            arr = np.array(stats[proto]) * 100.0
            results.append({
                "dataset": ds_name, "protocol": proto, "n": len(arr),
                "dice": f"{arr[:, 0].mean():.2f}", "iou": f"{arr[:, 1].mean():.2f}",
                "dice_std": f"{arr[:, 0].std():.2f}", "iou_std": f"{arr[:, 1].std():.2f}",
            })
            print(f"{ds_name:20s} proto {proto}: Dice {arr[:,0].mean():6.2f}  IoU {arr[:,1].mean():6.2f}  (n={len(arr)})", flush=True)

    # unweighted mean over the six datasets, matching the paper's "Mean" convention
    for proto in ("A", "B"):
        sel = [r for r in results if r["protocol"] == proto]
        results.append({
            "dataset": "Mean (6 datasets)", "protocol": proto, "n": sum(r["n"] for r in sel),
            "dice": f"{np.mean([float(r['dice']) for r in sel]):.2f}",
            "iou": f"{np.mean([float(r['iou']) for r in sel]):.2f}",
            "dice_std": "-", "iou_std": "-",
        })

    out_csv = OUT_DIR / "results_talk2dino_zero.csv"
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "protocol", "n", "dice", "iou", "dice_std", "iou_std"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nsaved: {out_csv}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
