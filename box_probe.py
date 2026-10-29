"""Probe: can a box prompt (derived from the IFP support region or from the
current mask itself) fix the residual bad masks?

Same target selection as self_repair_probe (accepted poison with a hit point,
plus a good-image subset for damage). Decodes on cached embeddings:

  base      : top-1 IFP point (current protocol)
  box_supp  : bounding box of IFP high-support cells (score >= 0.5 * max)
  box_self  : bounding box of the current mask dilated by 10%
  box_oracle: bounding box of GT (ceiling)

Usage:
    python box_probe.py --dataset polyp --records-csv polyp_student1pct.csv \
        --head <head> --student-ckpt <ckpt> --lists-dir <lists>
"""

from __future__ import annotations

import argparse
import csv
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
    top = torch.topk(scores, k=1, dim=1)
    fg = generator._indices_to_coords(top.indices[:, 0], grid_h, grid_w, height, width)[0]
    sg = scores[0].reshape(grid_h, grid_w)
    cell_h, cell_w = height / grid_h, width / grid_w

    model.encode(image)

    def dec_box(box):
        # SAM2 box prompt: two corner points with labels 2/3.
        prompts = [{
            "in_points": (box.reshape(1, -1, 2),
                          torch.tensor([[2, 3]], dtype=torch.int, device=device)),
            "in_box": None}]
        masks, _, _ = model.decode(shape, prompts, prompt_mode="point+box")
        return masks[0]

    base = decode_prompt(model, shape, fg.reshape(1, 2),
                         torch.ones(1, dtype=torch.int, device=device))[0]
    base_bin = binary_from(base)
    iou_base = mask_iou(base_bin, gt)

    def box_from_cells(mask_cells):
        ys, xs = torch.nonzero(mask_cells, as_tuple=True)
        if ys.numel() == 0:
            return None
        y0 = float(ys.min()) * cell_h
        y1 = (float(ys.max()) + 1) * cell_h
        x0 = float(xs.min()) * cell_w
        x1 = (float(xs.max()) + 1) * cell_w
        return torch.tensor([x0, y0, x1, y1], device=device)

    iou_box_supp = None
    supp = sg >= 0.5 * float(sg.max().item())
    box = box_from_cells(supp)
    if box is not None:
        iou_box_supp = mask_iou(binary_from(dec_box(box)), gt)

    iou_box_self = None
    mask_grid = torch.nn.functional.interpolate(
        base_bin.reshape(1, 1, height, width), size=(grid_h, grid_w),
        mode="nearest")[0, 0] > 0
    if bool(mask_grid.any()):
        box = box_from_cells(mask_grid)
        if box is not None:
            pad_x, pad_y = 0.1 * (box[2] - box[0]), 0.1 * (box[3] - box[1])
            box = torch.stack([
                torch.clamp(box[0] - pad_x, min=0), torch.clamp(box[1] - pad_y, min=0),
                torch.clamp(box[2] + pad_x, max=width), torch.clamp(box[3] + pad_y, max=height)])
            iou_box_self = mask_iou(binary_from(dec_box(box)), gt)

    iou_box_oracle = None
    ys, xs = torch.nonzero(gt > 0, as_tuple=True)
    if ys.numel():
        iou_box_oracle = mask_iou(binary_from(dec_box(torch.tensor(
            [float(xs.min()), float(ys.min()), float(xs.max()) + 1,
             float(ys.max()) + 1], device=device))), gt)

    return {
        "iou_base": iou_base, "iou_box_supp": iou_box_supp,
        "iou_box_self": iou_box_self, "iou_box_oracle": iou_box_oracle,
        "base_over_gt": float(base_bin.sum().item()) / max(float(gt.sum().item()), 1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("isic", "polyp"), required=True)
    parser.add_argument("--records-csv", required=True)
    parser.add_argument("--records-dir",
                        default="output_current/pseudolabel_diag_20260930")
    parser.add_argument("--head", required=True)
    parser.add_argument("--student-ckpt", default=None)
    parser.add_argument("--lists-dir", default=None)
    parser.add_argument("--max-good", type=int, default=250)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")

    rows = [r for r in csv.DictReader(open(Path(args.records_dir) / args.records_csv))
            if r.get("true_iou")]
    probe_split = "train" if args.dataset == "isic" else "train_combined"
    rows = [r for r in rows if r["split"] == probe_split]

    def accepted(r):
        return (float(r["pred_iou"]) >= 0.8
                and ACCEPT_MIN_AREA <= float(r["mask_area_ratio"]) <= ACCEPT_MAX_AREA)

    bad_idx = [i for i, r in enumerate(rows)
               if accepted(r) and float(r["true_iou"]) < POISON_IOU
               and r["point_hit"] == "True"]
    good_idx = [i for i, r in enumerate(rows)
                if accepted(r) and float(r["true_iou"]) >= POISON_IOU]
    stride = max(1, len(good_idx) // max(args.max_good, 1))
    good_idx = good_idx[::stride][: args.max_good]
    print(f"[probe] {len(bad_idx)} bad + {len(good_idx)} good targets", flush=True)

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
        for index, group in ([(i, "bad") for i in bad_idx]
                             + [(i, "good") for i in good_idx]):
            image, _bboxes, masks = data[index]
            gt = (masks.sum(dim=0) > 0).float()
            rec = probe_one(model, generator, image, gt, device)
            rec["group"] = group
            results.append(rec)
            if len(results) % 100 == 0:
                print(f"[probe] {len(results)} done", flush=True)

    out = str(Path(args.records_dir) / f"box_{args.dataset}_{args.records_csv}")
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[done] wrote {out}")

    bad = [r for r in results if r["group"] == "bad"]
    good = [r for r in results if r["group"] == "good"]
    base_b = statistics.mean(r["iou_base"] for r in bad)
    base_g = statistics.mean(r["iou_base"] for r in good)

    def line(key, label):
        vb = [r[key] for r in bad if r[key] is not None]
        vg = [r[key] for r in good if r[key] is not None]
        mb = statistics.mean(vb) if vb else float("nan")
        mg = statistics.mean(vg) if vg else float("nan")
        fixed = sum(1 for r in bad if r[key] is not None
                    and r["iou_base"] < POISON_IOU <= r[key])
        broke = sum(1 for r in good if r[key] is not None
                    and r[key] < r["iou_base"] - 0.05)
        print(f"{label:10s} bad: {mb:.3f} ({mb - base_b:+.3f}) good: {mg:.3f} "
              f"({mg - base_g:+.3f}) | repair {fixed}/{len(bad)} "
              f"({fixed / max(len(bad), 1):.1%}) damage {broke}/{len(good)} "
              f"({broke / max(len(good), 1):.1%})")

    print(f"\n=== box prompt probe {args.dataset} ({args.records_csv}) "
          f"n_bad={len(bad)} n_good={len(good)} ===")
    print(f"baseline mean true IoU: bad {base_b:.3f} / good {base_g:.3f}")
    line("iou_box_supp", "box_supp")
    line("iou_box_self", "box_self")
    line("iou_box_oracle", "box_oracle")


if __name__ == "__main__":
    main()
