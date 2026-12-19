"""Paired medical alignment and DSFA training on frozen reference features.

DSFA literal keeps the paper's single-class/B=1 degeneracies explicit.
DSFA repo is a medical adaptation using real foreground/background contrastive
pairs, following the repository's foreground/background object organization.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from .common import (ProjectionHead, extract_patch_tokens, load_dino_model,
                     pixel_mask_to_patch_mask)
from .train_medical import alignment_loss


def cluster_features(features, seed):
    values = F.normalize(features.float(), dim=-1).cpu().numpy()
    best, best_score = None, -float("inf")
    if len(values) >= 4:
        with threadpool_limits(limits=2):
            for k in range(2, min(5, len(values) - 1) + 1):
                labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(values)
                counts = np.bincount(labels, minlength=k)
                if len(np.unique(labels)) != k or counts.min() < 2:
                    continue
                score = silhouette_score(values, labels)
                if score > best_score:
                    best_score = score
                    best = np.stack([values[labels == j].mean(0) for j in range(k)])
    if best is None:
        best = values.mean(0, keepdims=True)
    return F.normalize(torch.from_numpy(best).float(), dim=-1)


def cluster_centers_raw(features, seed):
    """Cluster on unit-sphere features, but return centers in the raw scale.

    The assignment criterion matches the reference structural clustering while
    the returned centers stay in the same input scale as ``fg_mean``. The
    single-factor structural ablation therefore adds only the prototype term.
    """
    values = F.normalize(features.float(), dim=-1).cpu().numpy()
    labels, best_score = None, -float("inf")
    if len(values) >= 4:
        with threadpool_limits(limits=2):
            for k in range(2, min(5, len(values) - 1) + 1):
                candidate = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(values)
                counts = np.bincount(candidate, minlength=k)
                if len(np.unique(candidate)) != k or counts.min() < 2:
                    continue
                score = silhouette_score(values, candidate)
                if score > best_score:
                    best_score = score
                    labels = candidate
    raw = features.float().cpu().numpy()
    if labels is None:
        return torch.from_numpy(raw.mean(0, keepdims=True)).float()
    return torch.from_numpy(np.stack([raw[labels == j].mean(0) for j in range(labels.max() + 1)])).float()


@torch.no_grad()
def extract_reference_features(root, *, dino_variant="dino3h", device="cuda",
                               ifp_root=None, seed=1337, reference_seed=1337,
                               dino=None, cache_path=None):
    root = Path(root)
    if dino is None:
        kwargs = {} if ifp_root is None else {"ifp_root": ifp_root}
        dino = load_dino_model(dino_variant, device, **kwargs)
    records, skipped = [], []
    images = sorted(p for p in (root / "reference_images").iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for path in images:
        mask_path = next((root / "reference_masks" / (path.stem + ext)
                          for ext in (".png", ".jpg", ".jpeg")
                          if (root / "reference_masks" / (path.stem + ext)).is_file()), None)
        if mask_path is None:
            raise FileNotFoundError(f"No reference mask for {path}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        patch_mask = pixel_mask_to_patch_mask(mask, 512, 16).flatten()
        if not patch_mask.any() or not (~patch_mask).any():
            skipped.append(path.name)
            continue
        image = np.asarray(Image.open(path).convert("RGB")).copy()
        tensor = torch.from_numpy(image).permute(2, 0, 1).float()[None].div(255).to(device)
        tokens, _ = extract_patch_tokens(dino, tensor, 512, 16)
        tokens = tokens[0].float().cpu()
        foreground, background = tokens[patch_mask], tokens[~patch_mask]
        records.append({"name": path.name, "foreground": foreground,
                        "fg_mean": foreground.mean(0), "bg_mean": background.mean(0),
                        "centers": cluster_features(foreground, seed),
                        "centers_raw": cluster_centers_raw(foreground, seed),
                        "fg_focus": F.normalize(F.normalize(foreground, dim=-1).mean(0), dim=0),
                        "bg_focus": F.normalize(F.normalize(background, dim=-1).mean(0), dim=0)})
        print(f"[reference] {len(records)}/{len(images)} {path.name} fg={len(foreground)} K={len(records[-1]['centers'])}", flush=True)
    if not records:
        raise ValueError("No usable reference foreground/background pairs")
    if skipped:
        print(f"[reference] skipped={skipped}", flush=True)
    return records


def dsfa_terms(img_head, txt_head, record, raw_text, *, variant, background_raw_text=None):
    device = next(img_head.parameters()).device
    focus = img_head(record["fg_focus"].to(device)[None])
    background = img_head(record["bg_focus"].to(device)[None])
    centers = img_head(record["centers"].to(device))
    text = txt_head(raw_text.to(device))
    intra = (1 - F.cosine_similarity(centers, focus, dim=-1)).mean()
    # A single foreground semantic category: no distinct class pair exists.
    inter = focus.sum() * 0
    if variant == "dsfa_repo":
        if background_raw_text is None:
            raise ValueError("dsfa_repo requires an explicitly recorded background text")
        bg_text = txt_head(background_raw_text.to(device))
        image_pairs = torch.cat((focus, background))
        text_pairs = torch.cat((text, bg_text))
        logits = image_pairs @ text_pairs.T / 0.07
        labels = torch.arange(2, device=device)
        align = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        bg = F.cosine_similarity(focus, background).mean()
    elif variant == "dsfa":
        # Literal paper image-to-text batch contrast with B=1, exactly zero.
        logits = focus @ text.T / 0.07
        align = F.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device=device))
        foreground = img_head(F.normalize(record["foreground"].to(device), dim=-1))
        bg = F.cosine_similarity(foreground, background).mean()
    else:
        raise ValueError(variant)
    return {"align": align, "intra": intra, "inter": inter, "bg": bg}


def train_alignment(records, raw_text, *, variant, epochs, seed, device, outdir,
                    lr=1e-4, budgets=None, metadata=None, background_raw_text=None,
                    epoch_callback=None):
    if variant not in {"current", "current_struct", "dsfa_repo", "dsfa"}:
        raise ValueError(variant)
    budgets = sorted(set(budgets or [epochs]))
    if min(budgets) < 1 or max(budgets) > epochs:
        raise ValueError("Budget must be between 1 and epochs")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    image_head = ProjectionHead(records[0]["fg_mean"].numel()).to(device)
    text_head = ProjectionHead(raw_text.shape[-1]).to(device)
    optimizer = torch.optim.AdamW([*image_head.parameters(), *text_head.parameters()], lr=lr)
    generator = torch.Generator().manual_seed(seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    best, best_state, paths = float("inf"), None, {}
    best_validation = -float("inf")
    with (outdir / "losses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "loss", "align", "intra", "inter", "bg", "validation_score"))
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            total = {k: 0.0 for k in ("loss", "align", "intra", "inter", "bg")}
            for index in torch.randperm(len(records), generator=generator).tolist():
                record = records[index]
                if variant in {"current", "current_struct"}:
                    foreground = image_head(record["fg_mean"].to(device)[None])
                    background = image_head(record["bg_mean"].to(device)[None])
                    text = text_head(raw_text.to(device))
                    base_loss = alignment_loss(foreground, background, text, 0.3)
                    intra = base_loss * 0
                    if variant == "current_struct":
                        centers = image_head(record["centers_raw"].to(device))
                        intra = (1 - F.cosine_similarity(centers, foreground, dim=-1)).mean()
                    loss = base_loss + 0.5 * intra
                    terms = {"align": 1 - F.cosine_similarity(foreground, text).mean(),
                             "intra": intra,
                             "inter": F.relu(F.cosine_similarity(foreground, background).mean() + 0.3),
                             "bg": F.relu(F.cosine_similarity(background, text).mean() + 0.3)}
                else:
                    terms = dsfa_terms(image_head, text_head, record, raw_text, variant=variant,
                                       background_raw_text=background_raw_text)
                    loss = terms["align"] + 0.5 * (terms["intra"] + terms["inter"] + terms["bg"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {variant} loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total["loss"] += float(loss.detach())
                for key, value in terms.items():
                    total[key] += float(value.detach())
            average = {k: v / len(records) for k, v in total.items()}
            validation_score = None
            if epoch_callback is not None:
                image_head.eval()
                text_head.eval()
                with torch.no_grad():
                    validation_score = epoch_callback(variant, epoch, image_head, text_head)
                image_head.train()
                text_head.train()
                if validation_score is not None and not np.isfinite(validation_score):
                    raise FloatingPointError("Nonfinite validation selection score")
            writer.writerow({"epoch": epoch, **average, "validation_score": validation_score})
            handle.flush()
            improved = (validation_score is not None and validation_score > best_validation
                        if epoch_callback is not None else average["loss"] < best)
            if improved:
                best = average["loss"]
                if validation_score is not None:
                    best_validation = float(validation_score)
                best_state = {"img_head": {k: v.detach().cpu().clone() for k, v in image_head.state_dict().items()},
                              "txt_head": {k: v.detach().cpu().clone() for k, v in text_head.state_dict().items()},
                              "epoch": epoch, "loss": best, "loss_terms": average,
                              "validation_score": validation_score}
            if best_state is None and epoch in budgets:
                raise ValueError("Validation callback must evaluate epoch 1 before a budget checkpoint")
            if epoch in budgets:
                checkpoint = {**best_state, "format": "ifp_alignment_v1", "kind": variant,
                              "budget_epochs": epoch, "seed": seed, "lr": lr,
                              "reference_images": [r["name"] for r in records],
                              "reference_count": len(records), "updates_budget": epoch * len(records),
                              "resize": 512, "dino_variant": "dino3h", "clip_variant": "clipl",
                              "metadata": metadata or {}, "temperature": 0.07,
                              "weights": ({"positive": 1., "negative": 1., "separation": .5, "structure": .5}
                                          if variant == "current_struct" else
                                          {"positive": 1., "negative": 1., "separation": .5}
                                          if variant == "current" else
                                          {"align": 1., "intra": .5, "inter": .5, "bg": .5}),
                              "single_foreground_category": True,
                              "literal_align_degenerate": variant == "dsfa",
                              "inter_degenerate": variant != "current",
                              "dsfa_preprocessing": ("current raw-scale pooled/centers; clustering assignment on L2 features"
                                                     if variant == "current_struct" else
                                                     "COCO plus: L2 each patch, mean, L2 pooled; silhouette K2..5"),
                              "current_loss_columns": "align=positive, inter=unweighted separation, bg=negative; intra=0",
                              "structure_term": ("0.5 * mean_k[1 - cos(head(center_k), head(fg_mean))]; "
                                                 "K from silhouette on L2 foreground patches, centers as raw-scale "
                                                 "member means; no change to text, background or preprocessing"
                                                 if variant == "current_struct" else None),
                              "background_prompt": "background outside the target region" if variant == "dsfa_repo" else None,
                              "reproduction_scope": ("single-factor structural ablation on the current objective"
                                                     if variant == "current_struct" else
                                                     "medical adaptation of repository" if variant == "dsfa_repo" else
                                                     ("literal single-class diagnostic, COCO-plus preprocessing" if variant == "dsfa" else "paired current medical objective")),
                              "sampling": "seeded per-epoch randperm, paired identical order across variants",
                              "selection": ("best held-out validation point localization within budget"
                                            if epoch_callback is not None else
                                            "best online average training loss within budget; not validation selected")}
                path = outdir / f"budget_{epoch}.pt"
                torch.save(checkpoint, path)
                paths[epoch] = path
            if epoch == 1 or epoch % 10 == 0 or epoch in budgets:
                print(f"[train] {variant} epoch={epoch}/{epochs} {json.dumps(average)}", flush=True)
    return paths
