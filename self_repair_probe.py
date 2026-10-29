"""Probe: GT-free self-repair of rough-boundary pseudo-labels.

For images whose top-1 IFP point hits GT, decode variants that use ONLY
image-text alignment (the IFP score map) and the current mask itself -- no GT:

  base    : top-1 point (current protocol)
  pos_out : top-1 + positive point at the highest IFP score OUTSIDE the mask
            (targets under-segmentation: lesion parts the mask missed)
  neg_in  : top-1 + negative point at the LOWEST IFP score INSIDE the mask
            (targets over-segmentation: mask area the alignment does not
            support; excludes a disk around the foreground point)
  combo   : extent-proxy rule: compare mask area with the IFP high-support
            area (cells with score >= 0.5 * max). If the mask covers >1.25x
            the supported area -> neg_in; if it covers <0.8x -> pos_out;
            otherwise keep the base mask. This is the deployable rule.
  oracle  : GT references (point in missed GT region / in false-positive
            region) -- upper bound only, not deployable.

Runs on both accepted-poison images (repair) and accepted-good images
(damage), so the net effect on the pseudo-label stream is measurable.

Usage:
    python self_repair_probe.py --dataset isic --records-csv isic_10pct.csv \
        --head <ifp head> [--student-ckpt ...] [--max-good 250]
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
def probe_one(model, generator, image, gt, device):
    """image: (3,H,W), gt: (H,W) binary. Returns per-variant IoUs + meta."""
    image = image.unsqueeze(0).to(device)
    gt = gt.to(device)
    scores, _, (grid_h, grid_w) = generator.score_maps(image)
    _, _, height, width = image.shape
    shape = (height, width)
    cell_area = (height / grid_h) * (width / grid_w)

    top = torch.topk(scores, k=1, dim=1)
    fg = generator._indices_to_coords(top.indices[:, 0], grid_h, grid_w, height, width)[0]
    fg_cell = int(top.indices[0, 0].item())

    model.encode(image)

    def dec(coords, labels):
        return decode_prompt(
            model, shape, torch.stack(coords),
            torch.tensor(labels, dtype=torch.int, device=device))[0]

    base = dec([fg], [1])
    base_bin = binary_from(base)
    iou_base = mask_iou(base_bin, gt)
    mask_area = float(base_bin.sum().item())

    # Grid-space mask view (nearest downsample of the decoded mask).
    mask_grid = torch.nn.functional.interpolate(
        base_bin[None, None].float(), size=(grid_h, grid_w), mode="nearest")[0, 0] > 0
    score_grid = scores[0].reshape(grid_h, grid_w)

    # IFP high-support area (extent proxy), threshold 0.5 * global max.
    support = score_grid >= 0.5 * float(score_grid.max().item())
    support_area = float(support.sum().item()) * cell_area
    area_ratio = mask_area / max(support_area, 1.0)

    def cell_to_coords(cell: int) -> torch.Tensor:
        return generator._indices_to_coords(
            torch.tensor([cell], device=device), grid_h, grid_w, height, width)[0]

    # pos_out: highest IFP score among cells outside the mask.
    outside = ~mask_grid
    iou_pos_out = None
    if bool(outside.any()):
        masked = score_grid.clone()
        masked[~outside] = -1.0
        pos_cell = int(torch.argmax(masked).item())
        iou_pos_out = mask_iou(binary_from(dec([fg, cell_to_coords(pos_cell)], [1, 1])), gt)

    # neg_in: lowest IFP score inside the mask, excluding a disk around fg.
    inside = mask_grid.clone()
    fy, fx = divmod(fg_cell, grid_w)
    radius = max(2, int(0.1 * max(grid_h, grid_w)))
    ys, xs = torch.meshgrid(
        torch.arange(grid_h, device=device), torch.arange(grid_w, device=device),
        indexing="ij")
    near_fg = ((ys - fy) ** 2 + (xs - fx) ** 2) <= radius ** 2
    inside = inside & ~near_fg
    iou_neg_in = None
    if bool(inside.any()):
        masked = score_grid.clone()
        masked[~inside] = 2.0
        neg_cell = int(torch.argmin(masked).item())
        iou_neg_in = mask_iou(
            binary_from(dec([fg, cell_to_coords(neg_cell)], [1, 0])), gt)

    # Deployable combo rule (GT-free extent proxy).
    if not support.any():
        iou_combo = iou_base
    elif area_ratio > 1.25 and iou_neg_in is not None:
        iou_combo = iou_neg_in
    elif area_ratio < 0.8 and iou_pos_out is not None:
        iou_combo = iou_pos_out
    else:
        iou_combo = iou_base

    # Oracle references (GT; ceiling only).
    iou_oracle_fn = None
    fn = gt * (base_bin == 0).float()
    if int(fn.sum().item()) > 0:
        gy, gx = torch.nonzero(fn > 0, as_tuple=True)
        pick = int(torch.randint(0, gy.numel(), (1,)).item())
        oracle = torch.tensor([float(gx[pick]), float(gy[pick])], device=device)
        iou_oracle_fn = mask_iou(binary_from(dec([fg, oracle], [1, 1])), gt)
    iou_oracle_fp = None
    fp = base_bin * (gt == 0).float()
    if int(fp.sum().item()) > 0:
        gy, gx = torch.nonzero(fp > 0, as_tuple=True)
        pick = int(torch.randint(0, gy.numel(), (1,)).item())
        oracle = torch.tensor([float(gx[pick]), float(gy[pick])], device=device)
        iou_oracle_fp = mask_iou(binary_from(dec([fg, oracle], [1, 0])), gt)

    return {
        "iou_base": iou_base, "iou_pos_out": iou_pos_out,
        "iou_neg_in": iou_neg_in, "iou_combo": iou_combo,
        "iou_oracle_fn": iou_oracle_fn, "iou_oracle_fp": iou_oracle_fp,
        "area_ratio": area_ratio, "mask_area": mask_area,
        "gt_area": float(gt.sum().item()),
        "base_over_gt": mask_area / max(float(gt.sum().item()), 1.0),
    }


from bg_point_probe import decode_prompt  # noqa: E402  (shared decode helper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("isic", "polyp"), required=True)
    parser.add_argument("--records-csv", required=True,
                        help="diag CSV inside --records-dir to select targets from")
    parser.add_argument("--records-dir",
                        default="output_current/pseudolabel_diag_20260930")
    parser.add_argument("--head", required=True)
    parser.add_argument("--student-ckpt", default=None)
    parser.add_argument("--lists-dir", default=None)
    parser.add_argument("--max-good", type=int, default=250,
                        help="cap on accepted-good images (damage measurement)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", default=None)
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

    out = args.out or str(
        Path(args.records_dir) / f"self_repair_{args.dataset}_{args.records_csv}")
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
              f"({mg - base_g:+.3f}) | repair {fixed}/{len(bad)} ({fixed / max(len(bad), 1):.1%})"
              f" damage {broke}/{len(good)} ({broke / max(len(good), 1):.1%})")

    print(f"\n=== self-repair probe {args.dataset} ({args.records_csv}) "
          f"n_bad={len(bad)} n_good={len(good)} ===")
    print(f"baseline mean true IoU: bad {base_b:.3f} / good {base_g:.3f}")
    line("iou_pos_out", "pos_out")
    line("iou_neg_in", "neg_in")
    line("iou_combo", "combo")
    line("iou_oracle_fn", "oracle_fn")
    line("iou_oracle_fp", "oracle_fp")
    over = [r for r in results if r["base_over_gt"] > 1.5]
    under = [r for r in results if r["base_over_gt"] < 0.67]
    for label, subset in (("over-seg(>1.5x GT)", over), ("under-seg(<0.67x GT)", under)):
        if subset:
            b = statistics.mean(r["iou_base"] for r in subset)
            c = statistics.mean(r["iou_combo"] for r in subset)
            print(f"  {label}: n={len(subset)}, base {b:.3f} -> combo {c:.3f} ({c - b:+.3f})"
                  f" | area_ratio median {statistics.median(r['area_ratio'] for r in subset):.2f}")


if __name__ == "__main__":
    main()
