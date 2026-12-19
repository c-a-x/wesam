"""Probe: can a background (negative) point fix the residual bad masks?

For every accepted-but-poison pseudo-label whose IFP point hits the GT mask,
decode three variants on the same teacher/student backbone:

  a) foreground point only (the current protocol)
  b) foreground + heuristic background point (lowest IFP foreground score
     outside the GT)
  c) foreground + oracle background point (inside the false-positive region
     mask & ~GT; an upper bound of what a perfect background point could do)

Usage:
    python bg_point_probe.py --dataset isic --tag 10pct --head <ifp head>
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
from pathlib import Path

import torch

from configs.config import cfg
from datasets.ISIC import ISICDataset
from datasets.tools import ResizeAndPad
from ifp_alignment import build_prompt_generator
from pseudolabel_diag import (
    ACCEPT_MAX_AREA, ACCEPT_MIN_AREA, IFP_ROOT, ISIC_PROMPTS, ISIC_ROOT,
    POISON_IOU, binary_from, build_model, mask_iou,
)


@torch.no_grad()
def decode_prompt(model, image_shape, coords: torch.Tensor, labels: torch.Tensor):
    """Decode masks for one batch with per-row (coord, label) point prompts."""
    device = coords.device
    points = coords.reshape(1, -1, 2)
    point_labels = labels.reshape(1, -1)
    sparse, dense = model.model.sam_prompt_encoder(
        points=(points, point_labels), boxes=None, masks=None
    )
    image_pe = model.model.sam_prompt_encoder.get_dense_pe()
    low_res, _iou_predictions, _, _ = model.model.sam_mask_decoder(
        image_embeddings=model.image_embeddings,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=False,
        high_res_features=model.high_res_feats,
    )
    masks = torch.nn.functional.interpolate(
        low_res, image_shape, mode="bilinear", align_corners=False
    ).squeeze(1)
    return masks


@torch.no_grad()
def probe_one(model, generator, image, gt, device):
    """image: (3,H,W) tensor, gt: (H,W) binary tensor."""
    image = image.unsqueeze(0).to(device)
    gt = gt.to(device)
    scores, _, (grid_h, grid_w) = generator.score_maps(image)
    _, _, height, width = image.shape
    top = torch.topk(scores, k=1, dim=1)
    fg = generator._indices_to_coords(top.indices[:, 0], grid_h, grid_w, height, width)[0]
    shape = (height, width)
    pos_label = torch.ones(1, dtype=torch.int, device=device)
    neg_label = torch.zeros(1, dtype=torch.int, device=device)
    pair_labels = torch.tensor([1, 0], dtype=torch.int, device=device)

    model.encode(image)
    fg_only = decode_prompt(model, shape, fg.reshape(1, 2), pos_label)
    fg_binary = binary_from(fg_only[0])
    iou_base = mask_iou(fg_binary, gt)

    # Heuristic background point: lowest foreground-score patch outside GT.
    grid_outside = torch.nn.functional.interpolate(
        (gt == 0).float()[None, None], size=(grid_h, grid_w), mode="nearest")[0, 0] > 0
    masked_scores = scores[0].clone()
    masked_scores[~grid_outside.reshape(-1)] = torch.inf
    bg_index = int(torch.argmin(masked_scores).item())
    bg = generator._indices_to_coords(
        torch.tensor([bg_index], device=device), grid_h, grid_w, height, width)[0]

    model.encode(image)
    fg_bg_mask = decode_prompt(model, shape, torch.stack([fg, bg]), pair_labels)
    fg_bg_binary = binary_from(fg_bg_mask[0])
    iou_bg = mask_iou(fg_bg_binary, gt)

    # Oracle background point: inside the false-positive region.
    iou_oracle = None
    fp = fg_binary * (gt == 0).float()
    if int(fp.sum().item()) > 0:
        gy, gx = torch.nonzero(fp > 0, as_tuple=True)
        pick = int(torch.randint(0, gy.numel(), (1,)).item())
        oracle = torch.tensor([float(gx[pick]), float(gy[pick])], device=device)
        model.encode(image)
        fg_oracle_mask = decode_prompt(
            model, shape, torch.stack([fg, oracle]), pair_labels)
        iou_oracle = mask_iou(binary_from(fg_oracle_mask[0]), gt)

    return {
        "iou_base": iou_base, "iou_bg": iou_bg, "iou_oracle": iou_oracle,
        "empty_bg": int(fg_bg_binary.sum().item() == 0),
        "ratio_base": float(fg_binary.sum().item()) / max(float(gt.sum().item()), 1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("isic", "polyp"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--student-ckpt", default=None)
    parser.add_argument("--lists-dir", default=None)
    parser.add_argument("--records", default="output_current/pseudolabel_diag_20260930")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")

    records = Path(args.records) / f"{args.dataset}_{args.tag}.csv"
    probe_split = "train" if args.dataset == "isic" else "train_combined"
    rows = [r for r in csv.DictReader(open(records)) if r["split"] == probe_split]
    # CSV rows follow dataset order (shuffle=False, one row per image), so the
    # row position is the dataset index.
    targets = {
        i for i, r in enumerate(rows)
        if float(r["pred_iou"]) >= 0.8
        and ACCEPT_MIN_AREA <= float(r["mask_area_ratio"]) <= ACCEPT_MAX_AREA
        and float(r["true_iou"]) < POISON_IOU and r["point_hit"] == "True"
    }
    print(f"[probe] {len(targets)} accepted poison images with a hit point", flush=True)

    if args.dataset == "isic":
        root, splits, prompts = ISIC_ROOT, {
            "train": str(ISIC_ROOT / "manifests/train.csv")}, ISIC_PROMPTS
    else:
        root = Path("Data/kvasir-seg/organized")
        splits = {"train_combined": str(Path(args.lists_dir) / "train_combined.csv")}
        prompts = [
            "a colonoscopy image of a polyp",
            "an endoscopic view showing a colorectal polyp",
            "a gastrointestinal endoscopy image with a visible polyp",
        ]

    model = build_model(device, args.student_ckpt)
    generator = build_prompt_generator(
        "ifp", device, checkpoint_path=args.head, text_prompts=prompts,
        dino_variant="dino3h", clip_variant="clipl", ifp_root=str(IFP_ROOT),
        max_positive_points=1, min_positive_points=1, include_box=False,
    )

    results = []
    for _split, manifest in splits.items():
        data = ISICDataset(cfg, str(root), manifest, transform=ResizeAndPad(1024))
        for index, name in enumerate(data.name_list):
            if index not in targets:
                continue
            image, _bboxes, masks = data[index]
            gt = (masks.sum(dim=0) > 0).float()
            results.append(probe_one(model, generator, image, gt, device))
            if len(results) % 50 == 0:
                print(f"[probe] {len(results)}/{len(targets)} done", flush=True)

    if not results:
        print("no results")
        return
    n = len(results)
    base = statistics.mean(r["iou_base"] for r in results)
    bg = statistics.mean(r["iou_bg"] for r in results)
    over = [r for r in results if r["ratio_base"] > 1.5]
    under = [r for r in results if r["ratio_base"] < 0.67]
    print(f"\n=== {args.dataset}/{args.tag}: n={n} accepted poison with hit point ===")
    print(f"mean true IoU: fg only {base:.3f} -> +heuristic bg {bg:.3f}"
          f"  (delta {bg - base:+.3f})")
    oracles = [r["iou_oracle"] for r in results if r["iou_oracle"] is not None]
    if oracles:
        print(f"oracle bg point (n={len(oracles)}): mean true IoU "
              f"{statistics.mean(oracles):.3f} (delta "
              f"{statistics.mean(oracles) - base:+.3f}); fixed to good: "
              f"{sum(1 for v in oracles if v >= POISON_IOU)}/{len(oracles)}")
    fixed_bg = sum(1 for r in results if r["iou_base"] < POISON_IOU <= r["iou_bg"])
    broke_bg = sum(1 for r in results if r["iou_bg"] < r["iou_base"] - 0.05)
    print(f"heuristic bg: poison->good {fixed_bg}/{n} ({fixed_bg/n:.1%}); "
          f"made worse (>0.05 IoU drop) {broke_bg}/{n} ({broke_bg/n:.1%}); "
          f"empty mask {sum(r['empty_bg'] for r in results)}/{n}")
    for label, subset in (("over-seg(>1.5x GT)", over), ("under-seg(<0.67x GT)", under)):
        if subset:
            b = statistics.mean(r["iou_base"] for r in subset)
            g = statistics.mean(r["iou_bg"] for r in subset)
            print(f"  {label}: n={len(subset)}, mean true IoU {b:.3f} -> {g:.3f} ({g-b:+.3f})")


if __name__ == "__main__":
    main()
