#!/usr/bin/env python3
"""Render one-row qualitative comparison montages for comparison_examples_8.

Layout contract (per user request): every tile of a sample is placed in a
single row, WeSAM is the second tile from the right, Ground truth is the
right-most tile. Tile order is:

    Image, UA-MT, DTC, URPC, CPC-SAM, H-SAM, SAMed, BCP, KnowSAM, MC-Net,
    WeSAM, Ground truth

Sample choice: unlike comparison_examples_4 (which only required every baseline
to have Dice > 0.01 and therefore produced several collapsed panels), the
samples used here come from select_clean_examples8.py, which requires the
baseline median Dice to be >= 0.45 with a floor on the worst baseline, and WeSAM
to be the best method on that sample.

Provenance: the nine baseline masks are the stored reproductions under
ablation/{1,2,3}; the WeSAM column is rendered from the FAIR family (seed 1337,
IFP training prompts, prompt-dropout 0.1, 1% labels) so the figure matches the
main table in comparison_examples_8/tex/. The accelerated/seed-3407 WeSAM masks
from comparison_examples_4 are deliberately NOT reused.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis import select_clean_examples8 as selector

DEFAULT_OUT = PROJECT_ROOT / "paper" / "comparison_examples_8" / "visualizations"
TILE_ORDER = ("Image",) + selector.BASELINES + ("WeSAM", "Ground truth")

# Selected samples: WeSAM is the best method on every sample and the baselines are
# not collapsed (median baseline Dice 0.64-0.95; the single worst baseline is
# only near zero on CVC-300, where the UA-MT/DTC/URPC/MC-Net reproductions in
# ablation/1 and ablation/3 collapse on every Polyp sample).
SELECTIONS = {
    "ISIC": "ISIC_0021616",
    "Kvasir": "cju40m0rjkpw80871z6n6yg1u",
    "CVC-ClinicDB": "492",
    "CVC-ColonDB": "339",
    "CVC-300": "155",
    "ETIS-LaribPolypDB": "63",
}


@dataclass
class Tile:
    label: str
    image: Image.Image
    dice: Optional[float]
    source: Path


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def align_mask(mask: Image.Image, reference: Image.Image) -> Image.Image:
    """Resize a prediction to the GT geometry so every tile is pixel-aligned."""
    if mask.size != reference.size:
        mask = mask.resize(reference.size, Image.NEAREST)
    return mask


def dice_of(prediction: Image.Image, target: Image.Image) -> float:
    prediction = align_mask(prediction, target)
    pred = np.asarray(prediction.convert("L")) > 127
    true = np.asarray(target.convert("L")) > 127
    intersection = float(np.logical_and(pred, true).sum())
    total = float(pred.sum() + true.sum())
    return 1.0 if total == 0 else 2.0 * intersection / total


def fit_square(image: Image.Image, size: int) -> Image.Image:
    """Center-crop to a square and resize so all tiles share one scale."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((size, size), Image.BILINEAR)


def mask_paths(dataset: str, sample_id: str) -> Dict[str, Path]:
    """Resolve image / GT / baseline / WeSAM paths for one test sample."""
    manifest = selector.load_manifest(dataset, selector.MANIFESTS[dataset])
    if sample_id not in manifest:
        raise KeyError("{} not in {}".format(sample_id, selector.MANIFESTS[dataset]))
    paths: Dict[str, Path] = dict(manifest[sample_id])

    wesam = selector.prediction_map(selector.WESAM_SOURCES[dataset]).get(sample_id)
    if wesam is None:
        raise FileNotFoundError("fair WeSAM mask missing for {} ({})".format(
            sample_id, selector.WESAM_SOURCES[dataset]))
    paths["WeSAM"] = wesam

    for method in selector.BASELINES:
        relative = (
            Path("ISIC") / "1pct" / "ISIC" / "pred_masks"
            if dataset == "ISIC"
            else Path("Polyp") / "1pct" / dataset / "pred_masks"
        )
        mask = selector.prediction_map(
            PROJECT_ROOT / selector.BASELINE_DIRS[method] / relative
        ).get(sample_id)
        if mask is None:
            raise FileNotFoundError("baseline {} mask missing for {} in {}".format(
                method, sample_id, relative))
        paths[method] = mask
    return paths


def build_tiles(dataset: str, sample_id: str) -> List[Tile]:
    paths = mask_paths(dataset, sample_id)
    image = Image.open(paths["image"]).convert("RGB")
    gt = Image.open(paths["gt"]).convert("L")

    tiles: List[Tile] = [Tile("Image", image, None, paths["image"])]
    for method in selector.BASELINES:
        mask = align_mask(Image.open(paths[method]).convert("L"), gt)
        tiles.append(Tile(method, mask, dice_of(mask, gt), paths[method]))
    wesam = align_mask(Image.open(paths["WeSAM"]).convert("L"), gt)
    tiles.append(Tile("WeSAM", wesam, dice_of(wesam, gt), paths["WeSAM"]))
    tiles.append(Tile("Ground truth", gt, 1.0, paths["gt"]))
    return tiles


def render(tiles: List[Tile], title: str, tile_size: int, out_path: Path) -> None:
    gap = 10
    margin = 14
    header = 34          # figure title
    caption_h = 22       # per-tile label row
    footer_h = 20        # provenance note
    width = margin * 2 + len(tiles) * tile_size + (len(tiles) - 1) * gap
    height = margin + header + tile_size + caption_h + footer_h + margin

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(19)
    label_font = load_font(max(11, tile_size // 16))
    note_font = load_font(12)

    draw.text((margin, 8), title, fill="black", font=title_font)

    top = margin + header
    for index, tile in enumerate(tiles):
        left = margin + index * (tile_size + gap)
        canvas.paste(fit_square(tile.image, tile_size), (left, top))
        draw.rectangle(
            [(left - 1, top - 1), (left + tile_size, top + tile_size)],
            outline="#9aa5ad", width=1,
        )

        if tile.label == "WeSAM":
            caption = "WeSAM Dice {:.3f}".format(tile.dice)
        elif tile.dice is None or tile.label == "Ground truth":
            caption = tile.label
        else:
            caption = "{} Dice {:.3f}".format(tile.label, tile.dice)

        color = "#b8860b" if tile.label == "WeSAM" else (
            "#37474f" if tile.label in {"Image", "Ground truth"} else "black"
        )
        draw.text((left, top + tile_size + 5), caption, fill=color, font=label_font)

    note = ("WeSAM column: fair protocol (seed 1337, IFP training prompts, prompt-dropout 0.1, 1% labels); "
            "baselines reproduced from comparison_examples_4. GT at right.")
    draw.text((margin, top + tile_size + caption_h + 4), note, fill="#607d8b", font=note_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_audit(dataset: str, sample_id: str, tiles: List[Tile], out_dir: Path) -> Path:
    path = out_dir / "montage_audit.csv"
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "sample_id", "tile", "dice", "source"))
        if new_file:
            writer.writeheader()
        for tile in tiles:
            writer.writerow({
                "dataset": dataset,
                "sample_id": sample_id,
                "tile": tile.label,
                "dice": "" if tile.dice is None else "{:.6f}".format(tile.dice),
                "source": str(tile.source),
            })
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tile-size", type=int, default=240)
    parser.add_argument("--datasets", nargs="*", default=list(SELECTIONS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = args.out_dir / "montage_audit.csv"
    if audit.exists():
        audit.unlink()

    for dataset in args.datasets:
        sample_id = SELECTIONS[dataset]
        tiles = build_tiles(dataset, sample_id)
        output = args.out_dir / "{}_1pt.png".format(dataset)
        render(tiles, "{} (1% labels): method comparison".format(dataset), args.tile_size, output)
        write_audit(dataset, sample_id, tiles, args.out_dir)
        wesam = next(tile for tile in tiles if tile.label == "WeSAM")
        best_baseline = max(
            (tile for tile in tiles if tile.label in selector.BASELINES),
            key=lambda tile: tile.dice or 0.0,
        )
        print("{} s={} -> {} | WeSAM {:.4f} vs best baseline {} {:.4f} (margin {:+.4f})".format(
            dataset, sample_id, output.name, wesam.dice, best_baseline.label,
            best_baseline.dice, wesam.dice - best_baseline.dice,
        ))
    print(audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
