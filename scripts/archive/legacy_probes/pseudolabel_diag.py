"""Direction A diagnostics: does SAM2's predicted IoU separate "good mask" from "right object"?

For every image with ground truth we record, using the exact fair-protocol
IFP point prompt (one positive point, no box):

  * whether the IFP top-1 point hits the ground-truth mask (semantic hit)
  * SAM2's own predicted IoU for the resulting mask (the current pseudo-label
    confidence used by iterative_teacher_pseudo_labels, threshold 0.8)
  * the true IoU of that mask against ground truth
  * cheap alternative signals: mask probability entropy, multi-prompt
    consistency (small point jitter and IFP top-k patches), IFP score margin

Usage:
    python pseudolabel_diag.py collect --dataset isic --tag 10pct --head ... 
    python pseudolabel_diag.py analyze --records-dir output_current/pseudolabel_diag_20260930
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from configs.config import cfg
from datasets.ISIC import ISICDataset
from datasets.tools import ResizeAndPad, collate_fn
from ifp_alignment import build_prompt_generator
from model import Model

PROJECT_ROOT = Path(__file__).resolve().parent
IFP_ROOT = PROJECT_ROOT / "assets"
ISIC_ROOT = PROJECT_ROOT / "Data" / "ISIC2018"
POLYP_ROOT = PROJECT_ROOT / "Data" / "kvasir-seg" / "organized"
ISIC_PROMPTS = [
    "a dermoscopic photo of a skin lesion",
    "a close-up photo of a mole on human skin",
    "a medical photo of melanoma on the skin",
]
POLYP_PROMPTS = [
    "a colonoscopy image of a polyp",
    "an endoscopic view showing a colorectal polyp",
    "a gastrointestinal endoscopy image with a visible polyp",
]

# Fair protocol pseudo-label accept rule (run_semisup_manifest.configure with
# iterative_pseudo.max_iters = 1): SAM2 predicted IoU >= 0.8 and mask area
# ratio in [min_new_area_ratio, max_mask_area_ratio].
ACCEPT_IOU = 0.8
ACCEPT_MIN_AREA = 0.001
ACCEPT_MAX_AREA = 0.6
POISON_IOU = 0.5  # true IoU below this counts as a corrupt pseudo-label

JITTER_PIXELS = 12.0  # in the 1024 padded model space


def build_model(device: torch.device, student_ckpt: str | None) -> Model:
    cfg.visual = False
    model = Model(cfg)
    model.setup()
    model.to(device).eval()
    if student_ckpt:
        state = torch.load(student_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if missing:
            print(f"[warn] missing keys when loading student: {len(missing)}", flush=True)
        if unexpected:
            print(f"[warn] unexpected keys: {len(unexpected)}", flush=True)
        print(f"[student] loaded {student_ckpt} (epoch={state.get('epoch')})", flush=True)
    return model


def binary_from(logits: torch.Tensor) -> torch.Tensor:
    return (torch.sigmoid(logits) >= 0.5).float()


def mask_iou(pred_binary: torch.Tensor, target_binary: torch.Tensor) -> float:
    inter = float((pred_binary * target_binary).sum().item())
    union = float(pred_binary.sum().item() + target_binary.sum().item() - inter)
    return inter / max(union, 1.0)


def entropy_of(logits: torch.Tensor) -> float:
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    ent = -(p * p.log() + (1 - p) * (1 - p).log())
    return float(ent.mean().item())


def point_coords(generator, images: torch.Tensor):
    """Top-3 IFP points and their scores, per image (model pixel space)."""
    scores, _, (grid_h, grid_w) = generator.score_maps(images)
    _, _, height, width = images.shape
    top = torch.topk(scores, k=min(3, scores.shape[1]), dim=1)
    coords = [
        generator._indices_to_coords(top.indices[:, rank], grid_h, grid_w, height, width)
        for rank in range(top.indices.shape[1])
    ]
    return top.values, coords


def batched_decode(model: Model, image_shape, coords: torch.Tensor, repeat: int = 1):
    """Decode one positive point per row of ``coords`` in a single decoder call.

    Uses the embeddings currently cached on ``model`` (set by ``model.encode``).
    ``repeat`` tiles the cached embeddings so that ``coords`` rows laid out
    variant-major (each variant covering the whole encoded batch in order)
    line up with image-major embedding blocks.
    """
    device = coords.device
    labels = torch.ones((coords.shape[0], 1), dtype=torch.int, device=device)
    sparse, dense = model.model.sam_prompt_encoder(
        points=(coords.reshape(-1, 1, 2), labels), boxes=None, masks=None
    )
    image_pe = model.model.sam_prompt_encoder.get_dense_pe()
    embeddings = model.image_embeddings
    high_res_features = model.high_res_feats
    if repeat > 1:
        embeddings = embeddings.repeat(repeat, 1, 1, 1)
        high_res_features = [feat.repeat(repeat, 1, 1, 1) for feat in high_res_features]
    low_res, iou_predictions, _, _ = model.model.sam_mask_decoder(
        image_embeddings=embeddings,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=False,
        high_res_features=high_res_features,
    )
    masks = F.interpolate(low_res, image_shape, mode="bilinear", align_corners=False)
    return masks.squeeze(1), iou_predictions.reshape(-1)


def accepted_protocol(row) -> bool:
    return (row["pred_iou"] >= ACCEPT_IOU
            and ACCEPT_MIN_AREA <= row["mask_area_ratio"] <= ACCEPT_MAX_AREA)


@torch.no_grad()
def collect(dataset: str, tag: str, head: str, records_dir: Path, args) -> None:
    device = torch.device("cuda")
    if dataset == "isic":
        root, splits, prompts = ISIC_ROOT, {
            "train": str(ISIC_ROOT / "manifests/train.csv"),
            "validation": str(ISIC_ROOT / "manifests/validation.csv"),
            "test": str(ISIC_ROOT / "manifests/test.csv"),
        }, ISIC_PROMPTS
        in_domain_splits = {"train"}
    else:
        root = POLYP_ROOT
        lists = Path(args.lists_dir)
        splits = {p.stem: str(p) for p in sorted(lists.glob("*.csv"))}
        prompts = POLYP_PROMPTS
        in_domain_splits = {"train_combined", "validation_combined",
                            "test_Kvasir", "test_CVC-ClinicDB"}
    if args.splits:
        keep = {name.strip() for name in args.splits.split(",") if name.strip()}
        splits = {name: path for name, path in splits.items() if name in keep}

    model = build_model(device, args.student_ckpt)
    generator = build_prompt_generator(
        "ifp", device, checkpoint_path=head, text_prompts=prompts,
        dino_variant="dino3h", clip_variant="clipl", ifp_root=str(IFP_ROOT),
        max_positive_points=1, min_positive_points=1, include_box=False,
    )
    out_csv = records_dir / f"{dataset}_{tag}.csv"
    records_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    seen = 0
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        for split, manifest in splits.items():
            data = ISICDataset(cfg, str(root), manifest, transform=ResizeAndPad(1024))
            loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                                num_workers=0, collate_fn=collate_fn)
            split_seen = 0
            for images, _bboxes, masks in loader:
                if args.max_images and seen >= args.max_images:
                    break
                seen += images.shape[0]
                split_seen += images.shape[0]
                images = images.to(device)
                gt_masks = torch.stack([(m.sum(dim=0) > 0).float().to(device) for m in masks])
                top_values, coords = point_coords(generator, images)

                model.encode(images)
                image_shape = images.shape[-2:]
                base_masks, base_iou_pred = batched_decode(model, image_shape, coords[0])

                # Prompt-consistency variants on a stride subsample: two
                # jittered points and the IFP rank-2/3 patches, decoded as one
                # flattened batch.
                stride = max(1, args.variant_stride)
                sub = list(range(0, images.shape[0], stride))
                variant_masks = None
                if sub:
                    sub_idx = torch.tensor(sub, device=device)
                    model.encode(images[sub_idx])
                    variants = [coords[0][sub_idx]]
                    for dx, dy in ((JITTER_PIXELS, 0), (-JITTER_PIXELS, 0),
                                   (0, JITTER_PIXELS), (0, -JITTER_PIXELS)):
                        jittered = coords[0][sub_idx].clone()
                        jittered[:, 0] = (jittered[:, 0] + dx).clamp(0, image_shape[1] - 1)
                        jittered[:, 1] = (jittered[:, 1] + dy).clamp(0, image_shape[0] - 1)
                        variants.append(jittered)
                    variants += [coords[1][sub_idx], coords[2][sub_idx]]
                    stacked = torch.cat([v.reshape(-1, 2) for v in variants], dim=0)
                    var_masks, _ = batched_decode(model, image_shape, stacked,
                                                 repeat=len(variants))
                    variant_masks = var_masks.view(len(variants), len(sub), *image_shape)
                sub_pos = {image_index: pos for pos, image_index in enumerate(sub)}

                for i in range(images.shape[0]):
                    pred = base_masks[i]
                    gt = gt_masks[i]
                    pred_binary = binary_from(pred)
                    true_iou = mask_iou(pred_binary, gt)
                    point = coords[0][i]
                    py = int(point[1].round().item())
                    px = int(point[0].round().item())
                    hit = bool(gt[py, px].item() > 0)
                    if hit:
                        miss_dist = 0.0
                    else:
                        gy, gx = torch.nonzero(gt > 0, as_tuple=True)
                        d2 = (gx.float() - point[0]) ** 2 + (gy.float() - point[1]) ** 2
                        miss_dist = float(d2.min().sqrt().item()) / 1024.0
                    jitter_consistency = topk_consistency = multi_consistency = ""
                    if i in sub_pos and variant_masks is not None:
                        pos = sub_pos[i]
                        cvals = [mask_iou(pred_binary, binary_from(variant_masks[j][pos]))
                                 for j in range(1, variant_masks.shape[0])]
                        jitter_consistency = round(sum(cvals[:4]) / 4.0, 5)
                        topk_consistency = round(sum(cvals[4:]) / 2.0, 5)
                        multi_consistency = round(sum(cvals) / len(cvals), 5)
                    area = float(pred_binary.sum().item())
                    row = {
                        "dataset": dataset, "tag": tag, "split": split,
                        "in_domain": split in in_domain_splits,
                        "image": data.name_list[i],
                        "point_hit": hit,
                        "miss_dist_rel": round(miss_dist, 5),
                        "pred_iou": round(float(base_iou_pred[i].item()), 5),
                        "ifp_score": round(float(top_values[i, 0].item()), 5),
                        "ifp_margin": round(float(top_values[i, 0].item() - top_values[i, 1].item()), 5),
                        "true_iou": round(true_iou, 5),
                        "mask_area_ratio": round(area / (1024 * 1024), 6),
                        "gt_area_ratio": round(float(gt.sum().item()) / (1024 * 1024), 6),
                        "mask_entropy": round(entropy_of(pred), 5),
                        "jitter_consistency": jitter_consistency,
                        "topk_consistency": topk_consistency,
                        "multi_consistency": multi_consistency,
                    }
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                del variant_masks
                model.image_embeddings = None
                model.vision_pos_enc = None
                model.high_res_feats = None
                torch.cuda.empty_cache()
                handle.flush()
            print(f"[{dataset}/{tag}] {split}: {split_seen} images done", flush=True)
    print(f"[done] wrote {out_csv}", flush=True)


def load_records(records_dir: Path):
    rows = []
    for path in sorted(records_dir.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(list(csv.DictReader(handle)))
    for row in rows:
        for key in ("point_hit", "in_domain"):
            row[key] = row[key] == "True"
        for key in ("pred_iou", "ifp_score", "ifp_margin", "true_iou",
                    "mask_area_ratio", "gt_area_ratio", "mask_entropy",
                    "jitter_consistency", "topk_consistency", "multi_consistency",
                    "miss_dist_rel"):
            row[key] = float(row[key]) if row[key] != "" else None
        row["pred_x_ifp"] = row["pred_iou"] * row["ifp_score"]
    return rows


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    if not values:
        return float("nan")
    return sum(values) / len(values)


def share(rows, predicate):
    if not rows:
        return float("nan")
    return sum(1 for r in rows if predicate(r)) / len(rows)


def auc(pos, neg, key):
    data = sorted([(r[key], 1) for r in pos] + [(r[key], 0) for r in neg])
    ranks = []
    i = 0
    while i < len(data):
        j = i
        while j < len(data) and data[j][0] == data[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2.0
        ranks.extend((avg_rank, data[k][1]) for k in range(i, j))
        i = j
    n_pos = sum(1 for _, y in ranks if y == 1)
    n_neg = len(ranks) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sum_pos = sum(r for r, y in ranks if y == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def analyze(records_dir: Path) -> None:
    rows = load_records(records_dir)
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["tag"], row["split"]), []).append(row)

    lines = []
    out = lines.append
    out("# Direction A pseudo-label diagnostics")
    out("")
    out(f"poison = true IoU < {POISON_IOU}; wrong-target = IFP point misses GT and true IoU < {POISON_IOU}; "
        f"rough-boundary = point hits GT and true IoU < {POISON_IOU}.")
    out(f"protocol operating point: pred IoU >= {ACCEPT_IOU} and area in "
        f"[{ACCEPT_MIN_AREA}, {ACCEPT_MAX_AREA}].")
    out("")

    for (dataset, tag, split), group in sorted(groups.items()):
        accepted = [r for r in group if accepted_protocol(r)]
        poison = [r for r in accepted if r["true_iou"] < POISON_IOU]
        wrong = [r for r in poison if not r["point_hit"]]
        rough = [r for r in poison if r["point_hit"]]
        out(f"## {dataset} / {tag} / {split} (n={len(group)}, in_domain={group[0]['in_domain']})")
        out(f"- point hit rate: {share(group, lambda r: r['point_hit']):.3f}; "
            f"mean true IoU: {mean(group, 'true_iou'):.3f}; mean pred IoU: {mean(group, 'pred_iou'):.3f}")
        iou_pass = [r for r in group if r["pred_iou"] >= ACCEPT_IOU]
        out(f"- protocol accepted: {len(accepted)} ({share(group, accepted_protocol):.3f}); "
            f"accepted mean true IoU: {mean(accepted, 'true_iou'):.3f}; "
            f"pred-IoU pass {len(iou_pass)}, of which area-rejected {len(iou_pass) - len(accepted)}")
        out(f"- accepted poison: {len(poison)} ({share(accepted, lambda r: r['true_iou'] < POISON_IOU):.3f} of accepted) "
            f"-> wrong-target {len(wrong)} ({len(wrong)/max(1,len(poison)):.3f} of poison), "
            f"rough-boundary {len(rough)} ({len(rough)/max(1,len(poison)):.3f} of poison)")
        hit_good = [r for r in group if r["point_hit"] and r["true_iou"] >= POISON_IOU]
        hit_bad = [r for r in group if r["point_hit"] and r["true_iou"] < POISON_IOU]
        miss_good = [r for r in group if not r["point_hit"] and r["true_iou"] >= POISON_IOU]
        miss_bad = [r for r in group if not r["point_hit"] and r["true_iou"] < POISON_IOU]
        out(f"- 2x2 hit x quality: hit&good {len(hit_good)}, hit&bad {len(hit_bad)}, "
            f"miss&good {len(miss_good)}, miss&bad {len(miss_bad)}")
        misses = [r for r in group if not r["point_hit"]]
        hits = [r for r in group if r["point_hit"]]
        out(f"- P(poison|miss)={share(misses, lambda r: r['true_iou'] < POISON_IOU):.3f} (n={len(misses)}); "
            f"P(poison|hit)={share(hits, lambda r: r['true_iou'] < POISON_IOU):.3f} (n={len(hits)})")
        good = [r for r in accepted if r["true_iou"] >= POISON_IOU]
        if poison and good:
            out(f"- accepted pred IoU: good {mean(good,'pred_iou'):.3f} vs poison {mean(poison,'pred_iou'):.3f}; "
                f"true IoU: good {mean(good,'true_iou'):.3f} vs poison {mean(poison,'true_iou'):.3f}")
        sizes = sorted(r["gt_area_ratio"] for r in group)
        t1, t2 = sizes[len(sizes)//3], sizes[2*len(sizes)//3]
        small = [r for r in group if r["gt_area_ratio"] <= t1]
        large = [r for r in group if r["gt_area_ratio"] >= t2]
        if small and large:
            sa = [r for r in small if accepted_protocol(r)]
            la = [r for r in large if accepted_protocol(r)]
            out(f"- small-GT tertile (n={len(small)}): hit {share(small, lambda r: r['point_hit']):.3f}, "
                f"accepted {len(sa)}, P(poison|accepted) {share(sa, lambda r: r['true_iou'] < POISON_IOU):.3f}, "
                f"mean pred IoU {mean(sa, 'pred_iou'):.3f}")
            out(f"- large-GT tertile (n={len(large)}): hit {share(large, lambda r: r['point_hit']):.3f}, "
                f"accepted {len(la)}, P(poison|accepted) {share(la, lambda r: r['true_iou'] < POISON_IOU):.3f}, "
                f"mean pred IoU {mean(la, 'pred_iou'):.3f}")
        out("")

    out("## Risk-coverage (pooled per dataset)")
    signals = ["pred_iou", "ifp_score", "ifp_margin", "mask_entropy",
               "jitter_consistency", "topk_consistency", "pred_x_ifp"]
    for dataset in sorted({r["dataset"] for r in rows}):
      for tag in sorted({r["tag"] for r in rows if r["dataset"] == dataset}):
        pool = [r for r in rows if r["dataset"] == dataset and r["tag"] == tag]
        out(f"### {dataset} / {tag} (n={len(pool)})")
        out("| coverage | " + " | ".join(signals) + " |")
        out("|" + "---|" * (len(signals) + 1))
        for cov in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
            k = max(1, round(len(pool) * cov))
            cells = []
            for sig in signals:
                available = [r for r in pool if r[sig] is not None]
                ranked = sorted(available, key=lambda r: r[sig], reverse=(sig != "mask_entropy"))
                top = ranked[:k]
                cells.append(f"{mean(top, 'true_iou'):.3f}/{share(top, lambda r: r['true_iou'] < POISON_IOU):.3f}")
            out(f"| {cov:.0%} | " + " | ".join(cells) + " |")
        out("")
        out("cell = mean true IoU / poison rate of the top-coverage ranked by that signal")
        out("")
        good = [r for r in pool if r["true_iou"] >= POISON_IOU]
        poison = [r for r in pool if r["true_iou"] < POISON_IOU]
        if poison and good:
            out(f"### {dataset} / {tag}: AUC for detecting poison (true IoU < {POISON_IOU})")
            for sig in signals:
                # entropy is positively associated with poison (higher entropy,
                # more likely a corrupt mask), so rank it in the natural direction.
                sign = 1.0
                pos = [{**r, sig: r[sig] * sign} for r in poison if r[sig] is not None]
                neg = [{**r, sig: r[sig] * sign} for r in good if r[sig] is not None]
                value = auc(pos, neg, sig)
                out(f"- {sig}: {max(value, 1 - value):.3f}")
            out("")

        protocol_accepted = [r for r in pool if accepted_protocol(r)]
        p = len(protocol_accepted) / len(pool)
        out(f"### {dataset} / {tag}: matched coverage {p:.3f} (protocol accept rate, n={len(protocol_accepted)})")
        out("| filter | mean true IoU | poison rate | wrong-target rate |")
        out("|---|---|---|---|")
        rows_sig = {"protocol (pred IoU>=0.8 & area)": protocol_accepted}
        for sig in signals:
            available = [r for r in pool if r[sig] is not None]
            k = max(1, round(len(available) * p))
            ranked = sorted(available, key=lambda r: r[sig], reverse=(sig != "mask_entropy"))
            rows_sig[sig] = ranked[:k]
        for name, group in rows_sig.items():
            out(f"| {name} | {mean(group, 'true_iou'):.3f} | "
                f"{share(group, lambda r: r['true_iou'] < POISON_IOU):.3f} | "
                f"{share(group, lambda r: not r['point_hit'] and r['true_iou'] < POISON_IOU):.3f} |")
        out("")
        acc_good = [r for r in protocol_accepted if r["true_iou"] >= POISON_IOU]
        acc_poison = [r for r in protocol_accepted if r["true_iou"] < POISON_IOU]
        if acc_good and acc_poison:
            out(f"### {dataset} / {tag}: accepted profiles (good vs poison)")
            out(f"- GT area ratio: good {mean(acc_good, 'gt_area_ratio'):.4f} vs poison {mean(acc_poison, 'gt_area_ratio'):.4f}")
            out(f"- mask entropy: good {mean(acc_good, 'mask_entropy'):.3f} vs poison {mean(acc_poison, 'mask_entropy'):.3f}")
            out(f"- pred IoU: good {mean(acc_good, 'pred_iou'):.3f} vs poison {mean(acc_poison, 'pred_iou'):.3f}")
            jg = [r for r in acc_good if r["jitter_consistency"] is not None]
            jp = [r for r in acc_poison if r["jitter_consistency"] is not None]
            if jg and jp:
                out(f"- jitter consistency: good {mean(jg, 'jitter_consistency'):.3f} vs poison {mean(jp, 'jitter_consistency'):.3f}")
            out("")

    tags = sorted({r["tag"] for r in rows})
    student_tags = [t for t in tags if "student" in t]
    if student_tags:
        out("## Persistence: pseudo-label quality frozen vs trained student")
        for dataset in sorted({r["dataset"] for r in rows}):
            for base in [t for t in tags if "student" not in t]:
                students = list(student_tags)
                for student in students:
                    for split in sorted({r["split"] for r in rows if r["dataset"] == dataset}):
                        a = [r for r in rows if r["dataset"] == dataset and r["tag"] == base and r["split"] == split]
                        b = [r for r in rows if r["dataset"] == dataset and r["tag"] == student and r["split"] == split]
                        if not a or not b:
                            continue
                        def op(group):
                            acc = [r for r in group if accepted_protocol(r)]
                            pois = [r for r in acc if r["true_iou"] < POISON_IOU]
                            wrong = [r for r in pois if not r["point_hit"]]
                            return (share(group, accepted_protocol), mean(acc, "true_iou"),
                                    share(acc, lambda r: r["true_iou"] < POISON_IOU),
                                    share(acc, lambda r: not r["point_hit"] and r["true_iou"] < POISON_IOU),
                                    share(group, lambda r: r["point_hit"]))
                        ca, cb = op(a), op(b)
                        out(f"- {dataset}/{split}: frozen accept {ca[0]:.3f} trueIoU {ca[1]:.3f} "
                            f"poison {ca[2]:.3f} wrong {ca[3]:.3f} hit {ca[4]:.3f} | "
                            f"student accept {cb[0]:.3f} trueIoU {cb[1]:.3f} "
                            f"poison {cb[2]:.3f} wrong {cb[3]:.3f} hit {cb[4]:.3f}")
        out("")

    report = "\n".join(lines)
    (records_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "analyze"))
    parser.add_argument("--dataset", choices=("isic", "polyp"))
    parser.add_argument("--tag", default="10pct")
    parser.add_argument("--head", type=str)
    parser.add_argument("--lists-dir", type=str)
    parser.add_argument("--student-ckpt", type=str, default=None)
    parser.add_argument("--records-dir", type=str,
                        default=str(PROJECT_ROOT / "output_current" / "pseudolabel_diag_20260930"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--variant-stride", type=int, default=4)
    parser.add_argument("--splits", type=str, default="",
                        help="Comma-separated split names to keep; default keeps all.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.command == "collect":
        if not (args.dataset and args.head):
            raise SystemExit("collect requires --dataset and --head")
        collect(args.dataset, args.tag, args.head, Path(args.records_dir), args)
    else:
        analyze(Path(args.records_dir))


if __name__ == "__main__":
    main()
