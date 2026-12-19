"""Matched-support current/DSFA comparison with frozen SAM2.1 and shared DINO.

Training API: duetsam.ifp_alignment.train_dsfa.extract_reference_features and
train_alignment, whose return value is {epoch_budget: checkpoint_path}.
Checkpoints must expose img_head and txt_head ProjectionHead state dictionaries.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ASSETS = PROJECT_ROOT / "assets"
VARIANTS = ("current", "current_struct")
EVAL_IMAGE_SIZE = 1024
CHECKPOINT_SELECTION = "validation-point-hit"
BACKGROUND_PROMPT = "background outside the target region"
DATASETS = ("jsrt", "busi", "kvasir", "acdc-rv", "acdc-myo", "acdc-lv", "isic")


def load_specs():
    specs = {}
    for filename in ("run_semisup_manifest.py", "run_medical_manifest.py"):
        tree = ast.parse((PROJECT_ROOT / "scripts" / "train" / filename).read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SPECS" for target in node.targets
            ):
                # Read only the trusted static assignment, without importing adaptation.
                specs.update(eval(compile(ast.Expression(node.value), filename, "eval"),
                                  {"__builtins__": {}, "PROJECT_ROOT": PROJECT_ROOT}))
    return {name: specs[name] for name in DATASETS}


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"image", "mask"} <= rows[0].keys():
        raise ValueError(f"Invalid or empty manifest: {path}")
    return rows


def save_json(path, data):
    path = Path(path)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise FileExistsError(f"Refusing to overwrite incompatible result: {path}")
        return
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def choose_indices(dataset, ratio, seed, train):
    count = max(1, round(len(train) * ratio))
    tag = f"{round(ratio * 100)}pct"
    base = PROJECT_ROOT / "outputs/legacy"
    candidates = []
    if dataset == "isic":
        candidates.append(base / "nested_budget_control_20260823" /
                          f"isic_seed{seed}_{tag}" / "dataset_summary.json")
    elif dataset != "kvasir":
        for family, group in (("50ep", f"{dataset}_{tag}"),
                              (tag, f"{dataset}_{tag}"),
                              (tag, f"{dataset}_drop01")):
            candidates.append(base / f"medical_acdc_jsrt_busi_{family}_seed{seed}" /
                              group / "dataset_summary.json")
    for path in candidates:
        if not path.is_file():
            continue
        summary = json.loads(path.read_text())
        if summary.get("seed") != seed or summary.get("train_count") != len(train):
            continue
        # Older nested ISIC runs used 10% references at the 1% label budget.
        # The matched-support comparison uses only the budget's labeled rows.
        indices = summary.get("labeled_indices")
        if indices is None:
            indices = summary.get("support_indices")
        if (indices is not None and len(indices) == count and len(set(indices)) == count
                and all(isinstance(i, int) and 0 <= i < len(train) for i in indices)):
            return sorted(indices), str(path)
    # Kvasir is sampled exclusively from its own train list, never mixed Polyp.
    return sorted(random.Random(seed).sample(range(len(train)), count)), f"random.Random({seed}).sample"


def prepare_group(dataset, ratio, seed, outdir, spec, mask_padding=False):
    rows = {split: read_manifest(spec["root"] / spec[split])
            for split in ("train", "validation", "test")}
    for split, split_rows in rows.items():
        seen = set()
        for row in split_rows:
            for key in ("image", "mask"):
                path = (spec["root"] / row[key]).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"{split} {key}: {path}")
            image = str((spec["root"] / row["image"]).resolve())
            if image in seen:
                raise ValueError(f"Duplicate image in {split}: {image}")
            seen.add(image)
    split_sets = {split: {(spec["root"] / row["image"]).resolve() for row in items}
                  for split, items in rows.items()}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_sets[first] & split_sets[second]:
            raise ValueError(f"Manifest overlap: {first}/{second}")
    train = rows["train"]
    indices, source = choose_indices(dataset, ratio, seed, train)
    selected = []
    held_out = {(spec["root"] / row["image"]).resolve()
                for split in ("validation", "test") for row in rows[split]}
    for index in indices:
        row = train[index]
        image, mask = ((spec["root"] / row[key]).resolve() for key in ("image", "mask"))
        if image in held_out:
            raise ValueError(f"Support/test or validation overlap: {image}")
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Missing support pair: {image}, {mask}")
        selected.append({"train_index": index, "image": str(image), "mask": str(mask)})
    outdir.mkdir(parents=True, exist_ok=True)
    support = outdir / "support"
    for subdir in ("reference_images", "reference_masks"):
        (support / subdir).mkdir(parents=True, exist_ok=True)
    for row in selected:
        image, mask = Path(row["image"]), Path(row["mask"])
        # Prefixes prevent equal basenames in nested manifests colliding.
        stem = f"{row['train_index']:06d}_{image.stem}"
        for link, target in ((support / "reference_images" / (stem + image.suffix), image),
                             (support / "reference_masks" / (stem + mask.suffix), mask)):
            if link.is_symlink() and link.resolve() == target:
                continue
            if link.exists() or link.is_symlink():
                raise FileExistsError(link)
            link.symlink_to(target)
    save_json(outdir / "support_indices.json", indices)
    save_json(outdir / "support_images.json", selected)
    fingerprints = {split: hashlib.sha256((spec["root"] / spec[split]).read_bytes()).hexdigest()
                    for split in rows}
    protocol = {"dataset": dataset, "ratio": ratio, "seed": seed,
                "support_indices": indices, "indices_source": source,
                "manifest_sha256": fingerprints, "prompts": spec["prompts"],
                "sam": "frozen sam2.1_hiera_l; single mask; no LoRA optimization",
                "point_count": 1, "point_label": 1, "mask_threshold": 0.0,
                "metrics_space": "original image; remove centered ResizeAndPad padding",
                "eval_preprocessing": "ResizeAndPad(SAM.image_size), then DINO resize 512",
                "reference_precision": "float32", "eval_backbone_precision": "bfloat16",
                "current_text": "normalize(mean(head(normalized per-prompt CLIP)))",
                "visual_input": "raw DINO patch tokens float32 for both variants, identical projection head",
                "training_input": "raw-scale pooled foreground/background and raw-scale structural centers for both variants",
                "padding_selection": ("mask token centers outside original image for all variants" if mask_padding else
                                      "unmasked for all variants, preserving current generator; out-of-image points count as misses"),
                "mask_padding": mask_padding,
                "protocol_revision": 4,
                "checkpoint_selection": CHECKPOINT_SELECTION,
                "validation_schedule": "epoch 1, every 5 epochs, and each budget; full validation; no SAM",
                "validation_selection_score": "mean point hit + min(1e-4, 0.125/N) * mean(foreground score - background score); secondary range < one hit",
                "validation_cache": "CPU float32 DINO tokens; BF16 frozen backbone; original-GT token-center hits",
                "comparison_scope": "single-factor structural ablation: identical current objective, text aggregation, background term, preprocessing and point rule; only the 0.5 * structural-consistency term is added",
                "support_count": len(indices),
                "split_counts": {split: len(items) for split, items in rows.items()},
                "variants": list(VARIANTS),
                "structural_term": "0.5 * mean_k[1 - cos(head(center_k), head(fg_mean))]; silhouette K in 2..min(5, n-1) on L2 foreground patches; centers are raw-scale member means so the head sees the same input scale as fg_mean",
                "structural_degeneracy": "K=1 fallback when fewer than 4 foreground patches or no valid multi-cluster partition"}
    save_json(outdir / "protocol.json", protocol)
    return support, rows, protocol


class SharedFeatures:
    def __init__(self, prompts_by_dataset, device):
        print("[models] loading frozen CLIP text features on CPU", flush=True)
        import torch
        from duetsam.ifp_alignment.common import load_clip_model, text_features, load_dino_model
        self.device = device
        # Cache only text tensors on CPU and destroy the full CLIP visual tower
        # before allocating DINO or SAM on the GPU.
        clip, processor = load_clip_model("clipl", "cpu", str(ASSETS))
        self.prompt_text = {name: text_features(clip, processor, prompts, "cpu").float()
                            for name, prompts in prompts_by_dataset.items()}
        self.raw_text = {name: text.mean(dim=0, keepdim=True)
                         for name, text in self.prompt_text.items()}
        self.background_raw_text = text_features(clip, processor, [BACKGROUND_PROMPT], "cpu").float()
        del clip, processor
        gc.collect()
        torch.cuda.empty_cache()
        print("[models] loading frozen DINOv3 on GPU", flush=True)
        self.dino = load_dino_model("dino3h", device, str(ASSETS)).eval()


def build_frozen_sam(device):
    from duetsam.configs.config import cfg
    from duetsam.model import Model
    if os.environ.get("WESAM_SAM_BACKBONE", "sam2").lower() == "sam1":
        raise ValueError("Remove WESAM_SAM_BACKBONE=sam1 for this SAM2.1 protocol")
    cfg.model.type = "sam2.1_hiera_l"
    cfg.model.sam2_config = "third_party/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
    cfg.model.ckpt = str((PROJECT_ROOT / "checkpoints/sam2.1_hiera_large.pt").resolve())
    cfg.prompt = "point"
    for key in ("image_encoder", "prompt_encoder", "mask_decoder"):
        cfg.model.freeze[key] = True
    model = Model(cfg)
    model.setup()
    model.requires_grad_(False)
    return model.to(device).eval()


def load_heads(checkpoints, shared, dataset):
    import torch
    import torch.nn.functional as F
    from duetsam.ifp_alignment.common import projection_head_from_state_dict
    heads = {}
    for variant, checkpoint_path in checkpoints.items():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        image_head = projection_head_from_state_dict(checkpoint["img_head"]).to(shared.device).eval()
        text_head = projection_head_from_state_dict(checkpoint["txt_head"]).to(shared.device).eval()
        image_head.requires_grad_(False)
        text_head.requires_grad_(False)
        with torch.no_grad():
            raw = (shared.prompt_text if variant.startswith("current") else shared.raw_text)[dataset]
            text = F.normalize(text_head(raw.to(shared.device)).mean(dim=0), dim=0)
        heads[variant] = (image_head, text)
    return heads


def evaluate_group(dataset, rows, checkpoints, shared, sam, outdir, identity, limit=None):
    import cv2
    import torch
    import torch.nn.functional as F
    from duetsam.datasets.tools import ResizeAndPad
    from duetsam.ifp_alignment.common import extract_patch_tokens
    outdir.mkdir(parents=True, exist_ok=True)
    save_json(outdir / "protocol.json", identity)
    heads = load_heads(checkpoints, shared, dataset)
    transform = ResizeAndPad(sam.image_size)
    image_results = []
    eval_rows = rows[:limit] if limit is not None else rows
    if not eval_rows:
        raise ValueError("No evaluation images")
    with torch.no_grad():
        for row_index, row in enumerate(eval_rows):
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
            # Both small heads consume the exact same tokens, in float32.
            for variant, (head, text) in heads.items():
                head_input = tokens.float() if variant.startswith("current") else F.normalize(tokens.float(), dim=-1)
                scores = F.cosine_similarity(head(head_input), text.view(1, 1, -1), dim=-1)
                selection_scores = scores
                if identity["mask_padding"]:
                    valid, _ = token_targets(target, padding, (gh, gw), sam.image_size)
                    selection_scores = scores.masked_fill(~valid.to(shared.device)[None], -torch.inf)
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
                fg = float(score_map[gt].mean()) if gt_area else None
                bg = float(score_map[~gt].mean()) if gt_area < height * width else None
                image_results.append({"variant": variant, "image_index": row_index,
                                      "image": row["image"], "mask": row["mask"],
                                      "width": width, "height": height, "point_x": x, "point_y": y,
                                      "point_in_image": int(inside), "point_hit": hit,
                                      "foreground_score": fg, "background_score": bg,
                                      "dice": dice, "iou": iou})
            if (row_index + 1) % 25 == 0:
                print(f"[eval] {dataset} {row_index + 1}/{len(eval_rows)}", flush=True)
    csv_path = outdir / "per_image.csv"
    # Metrics is the completion marker; a killed partial CSV is never accepted.
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_results[0]))
        writer.writeheader()
        writer.writerows(image_results)
    os.replace(temporary, csv_path)
    results = {}
    for variant in checkpoints:
        values = [row for row in image_results if row["variant"] == variant]
        result = {"images": len(values), "checkpoint": str(checkpoints[variant])}
        for key in ("dice", "iou", "point_hit", "foreground_score", "background_score"):
            numbers = [row[key] for row in values if row[key] is not None]
            result["mean_" + key] = sum(numbers) / len(numbers) if numbers else None
        results[variant] = result
    save_json(outdir / "metrics.json", {"protocol": identity, "results": results})
    return results


def token_targets(target, padding, grid, image_size):
    import torch
    height, width = target.shape
    left, top, right, bottom = padding
    gh, gw = grid
    x = ((torch.arange(gw, dtype=torch.float64) + 0.5) * image_size / gw - left) * width / (image_size - left - right)
    y = ((torch.arange(gh, dtype=torch.float64) + 0.5) * image_size / gh - top) * height / (image_size - top - bottom)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    gt = torch.from_numpy(target > 0)
    hits = valid & gt[yy.long().clamp(0, height - 1), xx.long().clamp(0, width - 1)]
    return valid.flatten(), hits.flatten()


def cache_validation(rows, shared):
    import cv2
    import torch
    from duetsam.datasets.tools import ResizeAndPad
    from duetsam.ifp_alignment.common import extract_patch_tokens
    transform = ResizeAndPad(EVAL_IMAGE_SIZE)
    cache = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
            target = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)
            if image is None or target is None:
                raise FileNotFoundError(f"Cannot read validation pair: {row}")
            if target.shape != image.shape[:2]:
                raise ValueError(f"Image/mask size mismatch: {row}")
            padding, tensor, _ = transform(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), [], visual=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens, grid = extract_patch_tokens(shared.dino, tensor[None].to(shared.device), 512, 16)
            valid, hits = token_targets(target, padding, grid, EVAL_IMAGE_SIZE)
            cache.append({"tokens": tokens.detach().to(device="cpu", dtype=torch.float32),
                          "grid": grid, "padding": padding, "valid": valid, "hits": hits,
                          "gt": torch.from_numpy(target > 0)})
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(rows):
                size = sum(item["tokens"].numel() * 4 for item in cache)
                print(f"[validation-cache] {index + 1}/{len(rows)} CPU float32 tokens={size / 2**20:.1f} MiB", flush=True)
    if not cache:
        raise ValueError("No validation images")
    return cache


def validation_callback(cache, shared, dataset, args, outdir):
    import torch
    import torch.nn.functional as F
    log_path = outdir / "validation.csv"
    fields = ("variant", "epoch", "images", "mean_point_hit", "mean_foreground_score",
              "mean_background_score", "mean_score_margin", "secondary_weight", "selection_score",
              "point_hit", "margin", "input_mode", "selection")
    secondary_weight = min(1e-4, 0.125 / len(cache))

    def live_validation(variant, epoch, image_head, text_head):
        if epoch != 1 and epoch % 5 != 0 and epoch not in args.epochs:
            print(f"[validation] {variant} epoch={epoch} skipped (shared validation schedule)", flush=True)
            return None
        modes = image_head.training, text_head.training
        image_head.eval()
        text_head.eval()
        hits, foreground, background, margins = [], [], [], []
        try:
            with torch.no_grad():
                raw = (shared.prompt_text if variant.startswith("current") else shared.raw_text)[dataset]
                text = F.normalize(text_head(raw.to(shared.device)).mean(dim=0), dim=0)
                for item in cache:
                    head_input = item["tokens"].to(shared.device)
                    if not variant.startswith("current"):
                        head_input = F.normalize(head_input, dim=-1)
                    scores = F.cosine_similarity(image_head(head_input),
                                                 text.view(1, 1, -1), dim=-1)
                    selection_scores = scores
                    if args.mask_padding:
                        selection_scores = scores.masked_fill(~item["valid"].to(shared.device)[None], -torch.inf)
                    hits.append(int(item["hits"][int(selection_scores[0].argmax())]))
                    gh, gw = item["grid"]
                    left, top, right, bottom = item["padding"]
                    valid_h, valid_w = EVAL_IMAGE_SIZE - top - bottom, EVAL_IMAGE_SIZE - left - right
                    score_map = F.interpolate(scores.reshape(1, 1, gh, gw), (EVAL_IMAGE_SIZE, EVAL_IMAGE_SIZE),
                                              mode="bilinear", align_corners=False)
                    score_map = score_map[..., top:top + valid_h, left:left + valid_w]
                    gt = item["gt"].to(shared.device)
                    score_map = F.interpolate(score_map, gt.shape, mode="bilinear", align_corners=False)[0, 0]
                    fg = float(score_map[gt].mean()) if bool(gt.any()) else None
                    bg = float(score_map[~gt].mean()) if bool((~gt).any()) else None
                    if fg is not None:
                        foreground.append(fg)
                    if bg is not None:
                        background.append(bg)
                    margins.append(fg - bg if fg is not None and bg is not None else 0.0)
        finally:
            image_head.train(modes[0])
            text_head.train(modes[1])
        primary = sum(hits) / len(hits)
        margin = max(-2.0, min(2.0, sum(margins) / len(margins)))
        result = {"variant": variant, "epoch": epoch, "images": len(hits), "mean_point_hit": primary,
                  "mean_foreground_score": sum(foreground) / len(foreground) if foreground else None,
                  "mean_background_score": sum(background) / len(background) if background else None,
                  "mean_score_margin": margin, "secondary_weight": secondary_weight,
                  "selection_score": primary + secondary_weight * margin,
                  "point_hit": primary, "margin": margin,
                  "input_mode": ("raw_dino_tokens; " if variant.startswith("current") else "l2_dino_tokens; ") + ("head_then_mean_normalized_clip_prompts" if variant.startswith("current") else
                                                        "head_of_mean_normalized_clip_prompts"),
                  "selection": CHECKPOINT_SELECTION}
        exists = log_path.exists()
        with log_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(result)
        print(f"[validation] {dataset} {json.dumps(result)}", flush=True)
        return result["selection_score"]

    return live_validation


def train_heads(support, shared, dataset, args, outdir, protocol, validation_rows):
    import torch
    from duetsam.ifp_alignment.train_dsfa import extract_reference_features, train_alignment
    outdir = outdir / ("training_" + "_".join(map(str, args.epochs)))
    outdir.mkdir(parents=True, exist_ok=True)
    registry = outdir / "checkpoints.json"
    if registry.exists():
        paths = {v: {int(k): Path(p) for k, p in budgets.items()}
                 for v, budgets in json.loads(registry.read_text()).items()}
        if all(v in paths and all(b in paths[v] and paths[v][b].is_file() for b in args.epochs)
               for v in VARIANTS):
            return paths
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        records = extract_reference_features(support, dino_variant="dino3h", device=shared.device,
                                            ifp_root=str(ASSETS), seed=args.seed,
                                            reference_seed=args.seed, dino=shared.dino,
                                            cache_path=None)
    cache = cache_validation(validation_rows, shared)
    epoch_callback = validation_callback(cache, shared, dataset, args, outdir)
    paths = {}
    save_json(outdir / "protocol.json", protocol)
    for variant in VARIANTS:
        kwargs = dict(records=records, raw_text=shared.raw_text[dataset], variant=variant,
                      epochs=max(args.epochs), seed=args.seed, device=shared.device,
                      outdir=outdir / "alignment" / variant,
                      lr=args.lr,
                      epoch_callback=epoch_callback)
        if "budgets" in inspect.signature(train_alignment).parameters:
            paths[variant] = train_alignment(**kwargs, budgets=args.epochs, metadata=protocol)
        else:
            paths[variant] = {}
            for budget in args.epochs:
                kwargs.update(epochs=budget, outdir=outdir / "alignment" / variant / f"epochs_{budget}")
                result = train_alignment(**kwargs)
                paths[variant][budget] = result[budget]
    save_json(registry, {v: {str(k): str(Path(p).resolve()) for k, p in budgets.items()}
                         for v, budgets in paths.items()})
    del records, cache, epoch_callback
    gc.collect()
    torch.cuda.empty_cache()
    return paths


def rebuild_summary(output_dir):
    rows = []
    for path in sorted(output_dir.glob("*/*/seed*/eval_*/epochs_*/metrics.json")):
        data = json.loads(path.read_text())
        for variant, metrics in data["results"].items():
            protocol = data["protocol"]
            rows.append({"dataset": protocol["dataset"], "ratio": protocol["ratio"],
                         "seed": protocol["seed"], "epochs": protocol["epochs"],
                         "split": protocol["split"],
                         "limit_eval": protocol["limit_eval"], "variant": variant, **metrics})
    if rows:
        target = output_dir / "summary.csv"
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, target)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", nargs="+", choices=DATASETS)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--ratio", nargs="+", type=float, choices=(0.01, 0.1), default=[0.01, 0.1])
    parser.add_argument("--epochs", nargs="+", type=int, default=[1, 100])
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--repo-learning-rate", type=float, default=None,
                        help="DSFA repository LR; defaults to --lr for matched rates; original repository uses 1e-3")
    parser.add_argument("--mask-padding", action="store_true",
                        help="Exclude padding token centers consistently in validation and evaluation")
    args = parser.parse_args(argv)
    if args.repo_learning_rate is None:
        args.repo_learning_rate = args.lr
    if args.lr <= 0 or args.repo_learning_rate <= 0:
        parser.error("learning rates must be positive")
    if min(args.epochs) < 1 or (args.limit_eval is not None and args.limit_eval < 1):
        parser.error("epochs and limit-eval must be positive")
    args.epochs = sorted(set(args.epochs))
    args.ratio = sorted(set(args.ratio))
    args.dataset = list(DATASETS) if args.all else list(dict.fromkeys(args.dataset))
    args.output_dir = args.output_dir.resolve()
    for path in args.output_dir.glob("*/*/seed*/protocol.json"):
        if json.loads(path.read_text()).get("protocol_revision", 0) < 3:
            parser.error(f"Refusing to reuse pre-v3 output {args.output_dir}; choose a new v3 output directory")
    return args


def update_state(args, status, group=None, error=None):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "state.json"
    state = json.loads(path.read_text()) if path.exists() else {"groups": {}}
    state["status"] = status
    if group is not None:
        state["active_group"] = group
        state["groups"][group] = {"status": status, "error": error}
    state["error"] = error
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temporary, path)


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    specs = load_specs()
    shared = sam = None
    for dataset in args.dataset:
        for ratio in args.ratio:
            group = f"{dataset}/{ratio}/seed{args.seed}/{args.split}/{args.limit_eval}/{args.epochs}"
            update_state(args, "running", group)
            outdir = args.output_dir / dataset / f"{round(ratio * 100)}pct" / f"seed{args.seed}"
            support, rows, protocol = prepare_group(dataset, ratio, args.seed, outdir, specs[dataset], args.mask_padding)
            learning_rates = {"current": args.lr, "current_struct": args.lr}
            protocol = {**protocol, "learning_rate": args.lr, "learning_rates": learning_rates,
                        "matched_learning_rates": True}
            run_protocol = {**protocol, "epochs": args.epochs}
            save_json(outdir / ("training_" + "_".join(map(str, args.epochs)) + ".json"), run_protocol)
            if args.prepare_only:
                print(f"[prepared] {dataset} {ratio}: {protocol['split_counts']}; support={protocol['support_count']}", flush=True)
                update_state(args, "prepared", group)
                continue
            eval_tag = f"eval_{args.split}_full" if args.limit_eval is None else f"eval_{args.split}_smoke_{args.limit_eval}"
            pending = []
            for budget in args.epochs:
                destination = outdir / eval_tag / f"epochs_{budget}"
                identity = {**protocol, "epochs": budget, "limit_eval": args.limit_eval,
                            "split": args.split, "learning_rate": args.lr}
                metrics = destination / "metrics.json"
                if metrics.exists():
                    data = json.loads(metrics.read_text())
                    if data["protocol"] != identity or not (destination / "per_image.csv").is_file():
                        raise ValueError(f"Invalid completed group: {destination}")
                    print(f"[skip] {destination}", flush=True)
                else:
                    pending.append((budget, destination, identity))
            if not pending:
                rebuild_summary(args.output_dir)
                update_state(args, "completed", group)
                continue
            from duetsam.ifp_alignment.train_dsfa import extract_reference_features, train_alignment
            import torch
            torch.set_num_threads(2)
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("This protocol requires a BF16-capable CUDA GPU")
            if shared is None:
                shared = SharedFeatures({name: specs[name]["prompts"] for name in args.dataset}, "cuda:0")
            validation_rows = [{key: str((specs[dataset]["root"] / row[key]).resolve())
                                for key in ("image", "mask")} for row in rows["validation"]]
            paths = train_heads(support, shared, dataset, args, outdir, run_protocol, validation_rows)
            if sam is None:
                sam = build_frozen_sam(shared.device)
                if sam.image_size != EVAL_IMAGE_SIZE:
                    raise ValueError(f"Validation/evaluation geometry mismatch: {sam.image_size}")
            test = [{key: str((specs[dataset]["root"] / row[key]).resolve())
                     for key in ("image", "mask")} for row in rows[args.split]]
            for budget, destination, identity in pending:
                evaluate_group(dataset, test, {v: paths[v][budget] for v in VARIANTS}, shared,
                               sam, destination, identity, args.limit_eval)
                rebuild_summary(args.output_dir)
                torch.cuda.empty_cache()
            update_state(args, "completed", group)
    update_state(args, "prepared" if args.prepare_only else "completed")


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
