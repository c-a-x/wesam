"""Inference-only paired text aggregation ablation of fixed v3 current checkpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ablate.run_dsfa_comparison import (
    DATASETS, EVAL_IMAGE_SIZE, PROJECT_ROOT, SharedFeatures, build_frozen_sam,
    load_specs, read_manifest, save_json, token_targets, update_state,
)

SOURCE = PROJECT_ROOT / "outputs/legacydsfa_comparison_v3_valselect_seed1337"
OUTPUT = PROJECT_ROOT / "outputs/legacytext_aggregation_ablation_seed1337"
VARIANTS = ("project_then_mean", "mean_then_project")
METRICS = ("point_hit", "dice", "iou", "foreground_score", "background_score")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def text_aggregations(text_head, prompts):
    import torch.nn.functional as F
    return {
        "project_then_mean": F.normalize(text_head(prompts).mean(dim=0), dim=0),
        "mean_then_project": F.normalize(text_head(prompts.mean(dim=0, keepdim=True)).mean(dim=0), dim=0),
    }


def load_paired_head(checkpoint_path, shared, dataset):
    import torch
    from duetsam.ifp_alignment.common import projection_head_from_state_dict
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    image_head = projection_head_from_state_dict(checkpoint["img_head"]).to(shared.device).eval()
    text_head = projection_head_from_state_dict(checkpoint["txt_head"]).to(shared.device).eval()
    image_head.requires_grad_(False)
    text_head.requires_grad_(False)
    with torch.no_grad():
        texts = text_aggregations(text_head, shared.prompt_text[dataset].to(shared.device))
    return image_head, texts


def evaluate_paired(dataset, rows, checkpoint, shared, sam, outdir, identity):
    import cv2
    import torch
    import torch.nn.functional as F
    from duetsam.datasets.tools import ResizeAndPad
    from duetsam.ifp_alignment.common import extract_patch_tokens
    outdir.mkdir(parents=True, exist_ok=True)
    save_json(outdir / "protocol.json", identity)
    image_head, texts = load_paired_head(checkpoint, shared, dataset)
    transform = ResizeAndPad(sam.image_size)
    image_results, paired = [], []
    with torch.no_grad():
        for row_index, row in enumerate(rows):
            image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
            target = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)
            if image is None or target is None:
                raise FileNotFoundError(f"Cannot read evaluation pair: {row}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            if target.shape != (height, width):
                raise ValueError(f"Image/mask size mismatch: {row}")
            padding, tensor, _ = transform(image, [], visual=True)
            tensor = tensor.unsqueeze(0).to(shared.device)
            left, top, right, bottom = padding
            valid_h = sam.image_size - top - bottom
            valid_w = sam.image_size - left - right
            gt = torch.from_numpy(target > 0).to(shared.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens, (gh, gw) = extract_patch_tokens(shared.dino, tensor, 512, 16)
                sam.encode(tensor)
            # One shared projection of RAW float32 tokens; no DSFA input normalization.
            visual = image_head(tokens.float())
            valid = None
            if identity["mask_padding"]:
                valid, _ = token_targets(target, padding, (gh, gw), sam.image_size)
            pair = {}
            for variant, text in texts.items():
                scores = F.cosine_similarity(visual, text.view(1, 1, -1), dim=-1)
                selection_scores = scores if valid is None else scores.masked_fill(
                    ~valid.to(shared.device)[None], -torch.inf)
                index = int(selection_scores[0].argmax())
                px = ((index % gw) + 0.5) * sam.image_size / gw
                py = ((index // gw) + 0.5) * sam.image_size / gh
                x = (px - left) * width / valid_w
                y = (py - top) * height / valid_h
                inside = 0 <= x < width and 0 <= y < height
                hit = int(inside and bool(gt[int(y), int(x)]))
                point = torch.tensor([[[px, py]]], device=shared.device)
                prompt = {"in_points": (point, torch.ones((1, 1), dtype=torch.int,
                                                        device=shared.device)), "in_box": None}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions, _, _ = sam.decode(tensor.shape[-2:], [prompt], prompt_mode="point")
                logits = predictions[0].float()[..., top:top + valid_h, left:left + valid_w]
                logits = F.interpolate(logits.unsqueeze(0), (height, width), mode="bilinear",
                                       align_corners=False)[0, 0]
                binary = logits >= 0
                intersection = int((binary & gt).sum())
                pred_area, gt_area = int(binary.sum()), int(gt.sum())
                union = pred_area + gt_area - intersection
                dice = 2 * intersection / (pred_area + gt_area) if pred_area + gt_area else 1.0
                iou = intersection / union if union else 1.0
                score_map = F.interpolate(scores.reshape(1, 1, gh, gw),
                                          (sam.image_size, sam.image_size), mode="bilinear",
                                          align_corners=False)
                score_map = score_map[..., top:top + valid_h, left:left + valid_w]
                score_map = F.interpolate(score_map, (height, width), mode="bilinear",
                                          align_corners=False)[0, 0]
                result = {"variant": variant, "image_index": row_index, **row,
                          "width": width, "height": height, "point_x": x, "point_y": y,
                          "point_in_image": int(inside), "point_hit": hit, "dice": dice, "iou": iou,
                          "foreground_score": float(score_map[gt].mean()) if gt_area else None,
                          "background_score": float(score_map[~gt].mean()) if gt_area < height * width else None}
                image_results.append(result)
                pair[variant] = result
            delta = {"image_index": row_index, **row}
            for key in METRICS:
                before, after = (pair[v][key] for v in VARIANTS)
                delta[key + "_before"] = before
                delta[key + "_after"] = after
                delta["delta_" + key] = after - before if before is not None and after is not None else None
            delta["same_point"] = int(all(pair[VARIANTS[0]][k] == pair[VARIANTS[1]][k]
                                          for k in ("point_x", "point_y")))
            paired.append(delta)
            if (row_index + 1) % 25 == 0 or row_index + 1 == len(rows):
                print(f"[eval] {dataset} {row_index + 1}/{len(rows)}", flush=True)
    write_csv(outdir / "per_image.csv", image_results)
    write_csv(outdir / "paired_differences.csv", paired)
    results = {}
    for variant in VARIANTS:
        values = [row for row in image_results if row["variant"] == variant]
        result = {"images": len(values), "checkpoint": str(checkpoint)}
        for key in METRICS:
            numbers = [row[key] for row in values if row[key] is not None]
            result["mean_" + key] = sum(numbers) / len(numbers) if numbers else None
        results[variant] = result
    differences = {"images": len(paired), "direction": "mean_then_project minus project_then_mean"}
    for key in METRICS:
        numbers = [row["delta_" + key] for row in paired if row["delta_" + key] is not None]
        differences["mean_delta_" + key] = sum(numbers) / len(numbers) if numbers else None
    differences["same_point_fraction"] = sum(row["same_point"] for row in paired) / len(paired)
    save_json(outdir / "metrics.json", {"protocol": identity, "results": results, "paired": differences})
    print(f"[results] {json.dumps(results)} paired={json.dumps(differences)}", flush=True)


def prepare_fixed(dataset, ratio, budget, spec, limit):
    source = SOURCE / dataset / f"{round(ratio * 100)}pct" / "seed1337"
    protocol = json.loads((source / "protocol.json").read_text())
    if (protocol["protocol_revision"] != 3 or protocol["seed"] != 1337
            or protocol["dataset"] != dataset or protocol["ratio"] != ratio
            or protocol["checkpoint_selection"] != "validation-point-hit"):
        raise ValueError(f"Unexpected source protocol: {source}")
    for split, expected in protocol["manifest_sha256"].items():
        if sha256(spec["root"] / spec[split]) != expected:
            raise ValueError(f"Source manifest changed: {dataset}/{split}")
    if spec["prompts"] != protocol["prompts"]:
        raise ValueError(f"Source prompts changed: {dataset}")
    indices = json.loads((source / "support_indices.json").read_text())
    support = json.loads((source / "support_images.json").read_text())
    if indices != protocol["support_indices"] or [row["train_index"] for row in support] != indices:
        raise ValueError(f"Source support mismatch: {source}")
    registry = source / "training_1_100/checkpoints.json"
    checkpoint = Path(json.loads(registry.read_text())["current"][str(budget)]).resolve()
    if not checkpoint.is_file() or not checkpoint.is_relative_to(source.resolve()):
        raise ValueError(f"Missing or unexpected fixed current checkpoint: {checkpoint}")
    test = read_manifest(spec["root"] / spec["test"])
    if len(test) != protocol["split_counts"]["test"]:
        raise ValueError(f"Test count changed: {dataset}")
    test = test[:limit] if limit is not None else test
    rows = [{key: str((spec["root"] / row[key]).resolve()) for key in ("image", "mask")} for row in test]
    identity = {
        "dataset": dataset, "ratio": ratio, "seed": 1337, "epochs": budget,
        "split": "test", "limit_eval": limit, "images": len(rows),
        "source_group": str(source), "source_protocol_sha256": sha256(source / "protocol.json"),
        "source_checkpoint_registry": str(registry), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint), "support_indices": indices,
        "support_images_sha256": sha256(source / "support_images.json"),
        "manifest_sha256": protocol["manifest_sha256"], "prompts": protocol["prompts"],
        "checkpoint_policy": "fixed v3 selected current checkpoint; no training or reselection",
        "variants": list(VARIANTS), "text_before": "normalize(mean(head(normalized CLIP prompts)))",
        "text_after": "normalize(head(mean(normalized CLIP prompts)))",
        "image_input": "raw DINO tokens float32; one identical current image head projection shared by both",
        "shared_encodes": "one DINO extraction and one SAM encode per image for both variants",
        "mask_padding": protocol["mask_padding"], "sam": protocol["sam"],
        "metrics_space": protocol["metrics_space"], "eval_preprocessing": protocol["eval_preprocessing"],
        "mask_threshold": protocol["mask_threshold"], "point_count": 1, "point_label": 1,
    }
    return checkpoint, rows, identity, support


def rebuild_summary(output):
    summary, differences = [], []
    for path in sorted(output.glob("*/*/seed1337/eval_test_*/epochs_*/metrics.json")):
        data = json.loads(path.read_text())
        identity = data["protocol"]
        base = {key: identity[key] for key in ("dataset", "ratio", "seed", "epochs", "split", "limit_eval")}
        for variant, metrics in data["results"].items():
            summary.append({**base, "variant": variant, **metrics})
        differences.append({**base, **data["paired"]})
    if summary:
        write_csv(output / "summary.csv", summary)
        write_csv(output / "paired_summary.csv", differences)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", nargs="+", choices=DATASETS)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--ratio", nargs="+", type=float, choices=(0.01, 0.1), default=[0.01, 0.1])
    parser.add_argument("--epochs", nargs="+", type=int, choices=(1, 100), default=[1, 100],
                        help="Original v3 budget labels, not a new training request")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--limit-eval", type=int)
    args = parser.parse_args(argv)
    if args.limit_eval is not None and args.limit_eval < 1:
        parser.error("limit-eval must be positive")
    args.dataset = list(DATASETS) if args.all else list(dict.fromkeys(args.dataset))
    args.ratio = sorted(set(args.ratio))
    args.epochs = sorted(set(args.epochs))
    args.output_dir = OUTPUT if args.limit_eval is None else OUTPUT.with_name(
        OUTPUT.name + f"_smoke_{args.limit_eval}")
    return args


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    specs = load_specs()
    shared = sam = None
    for dataset in args.dataset:
        for ratio in args.ratio:
            for budget in args.epochs:
                group = f"{dataset}/{ratio}/seed1337/test/{args.limit_eval}/{budget}"
                update_state(args, "running", group)
                checkpoint, rows, identity, support = prepare_fixed(dataset, ratio, budget, specs[dataset], args.limit_eval)
                tag = "eval_test_full" if args.limit_eval is None else f"eval_test_smoke_{args.limit_eval}"
                root = args.output_dir / dataset / f"{round(ratio * 100)}pct" / "seed1337"
                destination = root / tag / f"epochs_{budget}"
                root.mkdir(parents=True, exist_ok=True)
                save_json(root / "support_indices.json", identity["support_indices"])
                save_json(root / "support_images.json", support)
                metrics = destination / "metrics.json"
                if metrics.exists():
                    if (json.loads(metrics.read_text())["protocol"] != identity or
                            not all((destination / name).is_file() for name in
                                    ("per_image.csv", "paired_differences.csv"))):
                        raise ValueError(f"Invalid completed group: {destination}")
                    print(f"[skip] {destination}", flush=True)
                else:
                    import torch
                    torch.set_num_threads(2)
                    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                        raise RuntimeError("This protocol requires a BF16-capable CUDA GPU")
                    if shared is None:
                        shared = SharedFeatures({name: specs[name]["prompts"] for name in args.dataset}, "cuda:0")
                        sam = build_frozen_sam(shared.device)
                        if sam.image_size != EVAL_IMAGE_SIZE:
                            raise ValueError(f"Unexpected SAM image size: {sam.image_size}")
                    evaluate_paired(dataset, rows, checkpoint, shared, sam, destination, identity)
                    torch.cuda.empty_cache()
                rebuild_summary(args.output_dir)
                update_state(args, "completed", group)
    update_state(args, "completed")


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        path = args.output_dir / "state.json"
        group = json.loads(path.read_text()).get("active_group") if path.exists() else None
        update_state(args, "error", group, f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
