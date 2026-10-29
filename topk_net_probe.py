"""Net-effect probe: top-1 vs top-k IFP points over the WHOLE unlabeled pool.

The poison-subset probe showed top-5 fixes 21-27% of bad masks, but multi-point
prompts can also degrade good masks. This compares the full distribution:
mean true IoU and good rate for top-1, top-3 and top-5 IFP points.
"""

from __future__ import annotations

import argparse
import os
import statistics
from pathlib import Path

import torch

from bg_point_probe import decode_prompt
from configs.config import cfg
from datasets.ISIC import ISICDataset
from datasets.tools import ResizeAndPad
from ifp_alignment import build_prompt_generator
from pseudolabel_diag import (
    IFP_ROOT, ISIC_PROMPTS, ISIC_ROOT, POISON_IOU, binary_from, build_model,
    mask_iou,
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

    def dec(cs):
        labels = torch.ones(len(cs), dtype=torch.int, device=device)
        return decode_prompt(model, shape, torch.stack(cs), labels)[0]

    base = binary_from(dec([coords[0]]))
    top3 = binary_from(dec(coords[:3]))
    top5 = binary_from(dec(coords))
    return {
        "iou_base": mask_iou(base, gt),
        "iou_top3": mask_iou(top3, gt),
        "iou_top5": mask_iou(top5, gt),
        "hits": sum(hits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("isic", "polyp"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--student-ckpt", default=None)
    parser.add_argument("--lists-dir", default=None)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")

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
        for index in range(len(data)):
            if args.max_images and index >= args.max_images:
                break
            image, _bboxes, masks = data[index]
            gt = (masks.sum(dim=0) > 0).float()
            results.append(probe_one(model, generator, image, gt, device))
            if len(results) % 200 == 0:
                print(f"[probe] {len(results)} done", flush=True)

    n = len(results)
    base_mean = statistics.mean(r["iou_base"] for r in results)
    print(f"\n=== {args.dataset}/{args.tag}: full pool n={n} ===")
    for key, label in (("iou_base", "top-1"), ("iou_top3", "top-3"), ("iou_top5", "top-5")):
        values = [r[key] for r in results]
        good = sum(1 for v in values if v >= POISON_IOU) / n
        print(f"{label:6s}: mean true IoU {statistics.mean(values):.4f} "
              f"(delta {statistics.mean(values) - base_mean:+.4f}), good rate {good:.4f}")
    print(f"IFP top-5 points inside GT: {statistics.mean(r['hits'] for r in results):.2f}/5")
    good_base = [r for r in results if r["iou_base"] >= POISON_IOU]
    bad_base = [r for r in results if r["iou_base"] < POISON_IOU]
    damaged = sum(1 for r in good_base if r["iou_top5"] < r["iou_base"] - 0.05)
    fixed = sum(1 for r in bad_base if r["iou_top5"] >= POISON_IOU)
    print(f"good-under-top-1 damaged by top-5: {damaged}/{len(good_base)} "
          f"({damaged/max(1,len(good_base)):.1%})")
    print(f"bad-under-top-1 fixed by top-5:   {fixed}/{len(bad_base)} "
          f"({fixed/max(1,len(bad_base)):.1%})")


if __name__ == "__main__":
    main()
