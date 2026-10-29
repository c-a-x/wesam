"""Probe: can IFP top-k multi-point prompts fix the residual bad masks?

Mirror of bg_point_probe.py for the opposite failure mode (under-segmentation).
For every accepted-but-poison pseudo-label whose IFP point hits the GT mask,
decode, on one cached image embedding:

  a) top-1 IFP point only (the current protocol)
  b) top-3 IFP points, all positive
  c) top-5 IFP points, all positive
  d) top-1 + oracle point inside the missed GT region (GT & ~mask)
  e) oracle point at the GT interior only (absolute ceiling, uses GT)

Usage:
    python multipoint_probe.py --dataset isic --tag 10pct --head <ifp head>
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
from pathlib import Path

import torch

from adaptation import _gt_positive_prompt
from bg_point_probe import decode_prompt
from configs.config import cfg
from datasets.ISIC import ISICDataset
from datasets.tools import ResizeAndPad
from ifp_alignment import build_prompt_generator
from pseudolabel_diag import (
    ACCEPT_MAX_AREA, ACCEPT_MIN_AREA, IFP_ROOT, ISIC_PROMPTS, ISIC_ROOT,
    POISON_IOU, binary_from, build_model, mask_iou,
)


@torch.no_grad()
def probe_one(model, generator, image, gt, device):
    image = image.unsqueeze(0).to(device)
    gt = gt.to(device)
    scores, _, (grid_h, grid_w) = generator.score_maps(image)
    _, _, height, width = image.shape
    shape = (height, width)
    top = torch.topk(scores, k=min(5, scores.shape[1]), dim=1)
    coords = [
        generator._indices_to_coords(top.indices[:, r], grid_h, grid_w, height, width)[0]
        for r in range(top.indices.shape[1])
    ]
    hits = [bool(gt[int(round(float(c[1]))), int(round(float(c[0])))] > 0) for c in coords]

    model.encode(image)

    def dec(cs, labels):
        return decode_prompt(model, shape, torch.stack(cs),
                             torch.tensor(labels, dtype=torch.int, device=device))

    base = dec([coords[0]], [1])[0]
    base_binary = binary_from(base)
    iou_base = mask_iou(base_binary, gt)
    iou_top3 = mask_iou(binary_from(dec(coords[:3], [1, 1, 1])[0]), gt)
    iou_top5 = mask_iou(binary_from(dec(coords, [1] * len(coords))[0]), gt)

    # Oracle extra point inside the missed GT region.
    iou_oracle_fn = None
    fn = gt * (base_binary == 0).float()
    if int(fn.sum().item()) > 0:
        gy, gx = torch.nonzero(fn > 0, as_tuple=True)
        pick = int(torch.randint(0, gy.numel(), (1,)).item())
        fn_point = torch.tensor([float(gx[pick]), float(gy[pick])], device=device)
        mask = dec([coords[0], fn_point], [1, 1])[0]
        iou_oracle_fn = mask_iou(binary_from(mask), gt)

    # Absolute ceiling: a single point at the GT interior.
    gt_prompt = _gt_positive_prompt(gt, device)
    if gt_prompt is not None:
        gt_point = gt_prompt["in_points"][0].reshape(-1, 2)[0]
        mask = dec([gt_point], [1])[0]
        iou_oracle_gt = mask_iou(binary_from(mask), gt)
    else:
        iou_oracle_gt = None

    return {
        "iou_base": iou_base, "iou_top3": iou_top3, "iou_top5": iou_top5,
        "iou_oracle_fn": iou_oracle_fn, "iou_oracle_gt": iou_oracle_gt,
        "hits": sum(hits), "ratio_base": float(base_binary.sum().item())
        / max(float(gt.sum().item()), 1.0),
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
        for index in targets:
            image, _bboxes, masks = data[index]
            gt = (masks.sum(dim=0) > 0).float()
            results.append(probe_one(model, generator, image, gt, device))
            if len(results) % 50 == 0:
                print(f"[probe] {len(results)}/{len(targets)} done", flush=True)

    if not results:
        print("no results")
        return
    n = len(results)

    def agg(key, label):
        values = [r[key] for r in results if r[key] is not None]
        if not values:
            return
        fixed = sum(1 for r in results
                    if r[key] is not None and r["iou_base"] < POISON_IOU <= r[key])
        print(f"{label:28s}: mean true IoU {statistics.mean(values):.3f} "
              f"(delta {statistics.mean(values) - statistics.mean(r['iou_base'] for r in results):+.3f}), "
              f"poison->good {fixed}/{n} ({fixed/n:.1%})")

    print(f"\n=== {args.dataset}/{args.tag}: n={n} accepted poison with hit point ===")
    print(f"baseline (top-1 point) mean true IoU: "
          f"{statistics.mean(r['iou_base'] for r in results):.3f}")
    print(f"IFP top-k points inside GT: mean {statistics.mean(r['hits'] for r in results):.2f}/5")
    agg("iou_top3", "top-3 IFP points")
    agg("iou_top5", "top-5 IFP points")
    agg("iou_oracle_fn", "oracle point in missed GT")
    agg("iou_oracle_gt", "oracle GT-interior point")
    over = [r for r in results if r["ratio_base"] > 1.5]
    under = [r for r in results if r["ratio_base"] < 0.67]
    for label, subset in (("under-seg(<0.67x GT)", under), ("over-seg(>1.5x GT)", over)):
        if subset:
            print(f"  {label}: n={len(subset)}, top-3 delta "
                  f"{statistics.mean(r['iou_top3'] for r in subset) - statistics.mean(r['iou_base'] for r in subset):+.3f}, "
                  f"oracle-GT delta "
                  f"{statistics.mean([r['iou_oracle_gt'] for r in subset if r['iou_oracle_gt'] is not None]) - statistics.mean(r['iou_base'] for r in subset):+.3f}")


if __name__ == "__main__":
    main()
