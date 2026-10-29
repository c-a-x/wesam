#!/usr/bin/env python3
"""Paper-ready qualitative figure: prediction masks overlaid on the original
images (predictions in cyan-blue, ground truth in green), 1 column x 6 rows.

Differences from the exploratory version (visualizations/overlay_strips.py):
  * No in-figure title / footnote (those belong to the LaTeX caption).
  * Each row carries a compact dataset label instead of a full title.
  * Method renamed WeSAM -> DuetSAM per the paper naming scheme.

Outputs: comparison_examples_8/paper_ready/figures/combined_6datasets_overlay.{png,pdf}
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/comparison_examples_8")
CSV = BASE / "visualizations" / "montage_audit.csv"
OUT_DIR = BASE / "paper_ready" / "figures"

FONT_DIR = Path("/usr/local/anaconda3/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf")
F_CAP = ImageFont.truetype(FONT_DIR / "DejaVuSans.ttf", 15)
F_CAP_BOLD = ImageFont.truetype(FONT_DIR / "DejaVuSans-Bold.ttf", 15)
F_ROW = ImageFont.truetype(FONT_DIR / "DejaVuSans-Bold.ttf", 17)

DATASETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300",
            "ETIS-LaribPolypDB", "ISIC"]
ROW_LABELS = {"Kvasir": "Kvasir", "CVC-ClinicDB": "CVC-ClinicDB",
              "CVC-ColonDB": "CVC-ColonDB", "CVC-300": "CVC-300",
              "ETIS-LaribPolypDB": "ETIS-LaribPolypDB", "ISIC": "ISIC-2018"}

TILE_ORDER = ["Image", "UA-MT", "DTC", "URPC", "CPC-SAM", "H-SAM",
              "SAMed", "BCP", "KnowSAM", "MC-Net", "DuetSAM", "Ground truth"]

PRED_COLOR = np.array([0, 170, 255], dtype=float)   # cyan-blue: predictions
GT_COLOR = np.array([80, 200, 90], dtype=float)     # green: ground truth
ALPHA = 0.5
OURS_CAP = (196, 121, 0)
GT_CAP = (90, 90, 90)
BLACK = (90, 90, 90)

PANEL = 240
GAP_P = 12
MARGIN = 16
ROWLABEL_H = 26
CAP_H = 30

rows = list(csv.DictReader(open(CSV)))


def fit_square(im, size, fill):
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new(im.mode, (size, size), fill)
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def make_panel(img_path, mask_path):
    img = fit_square(Image.open(img_path).convert("RGB"), PANEL, (0, 0, 0))
    if mask_path is None:
        return img
    mask = fit_square(Image.open(mask_path).convert("L"), PANEL, 0)
    a = (np.asarray(mask, dtype=float) > 127) * ALPHA
    color = GT_COLOR if "test/masks" in mask_path else PRED_COLOR
    arr = np.asarray(img, dtype=float)
    out = arr * (1 - a[..., None]) + color[None, None, :] * a[..., None]
    return Image.fromarray(out.astype(np.uint8))


def caption(tile, dice):
    if tile == "Image":
        return "Image", BLACK
    if tile == "Ground truth":
        return "Ground truth", GT_CAP
    txt = f"{tile} Dice {float(dice):.3f}"
    return txt, (OURS_CAP if tile == "DuetSAM" else BLACK)


def build_strip(ds):
    sub = [r for r in rows if r["dataset"] == ds]
    assert len(sub) == 12, f"{ds}: expected 12 rows, got {len(sub)}"
    by_tile = {r["tile"]: r for r in sub}
    img_path = by_tile["Image"]["source"]

    W = 2 * MARGIN + len(TILE_ORDER) * PANEL + (len(TILE_ORDER) - 1) * GAP_P
    H = MARGIN + ROWLABEL_H + PANEL + CAP_H + MARGIN
    strip = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(strip)

    d.text((MARGIN, MARGIN), ROW_LABELS[ds], font=F_ROW, fill=(0, 0, 0))

    y_top = MARGIN + ROWLABEL_H
    for i, tile in enumerate(TILE_ORDER):
        r = by_tile["WeSAM" if tile == "DuetSAM" else tile]
        panel = make_panel(img_path, None if tile == "Image" else r["source"])
        x = MARGIN + i * (PANEL + GAP_P)
        strip.paste(panel, (x, y_top))
        txt, color = caption(tile, r["dice"])
        font = F_CAP_BOLD if tile == "DuetSAM" else F_CAP
        tw = d.textlength(txt, font=font)
        d.text((x + (PANEL - tw) / 2, y_top + PANEL + 4), txt, font=font, fill=color)

    out = OUT_DIR / f"{ds}_1pt_overlay.png"
    strip.save(out, dpi=(150, 150))
    print("saved:", out.name, strip.size)
    return out


def montage(paths, gap=24, bg=(255, 255, 255)):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w = max(im.width for im in imgs)
    h = sum(im.height for im in imgs) + gap * (len(imgs) + 1)
    canvas = Image.new("RGB", (w, h), bg)
    y = gap
    for im in imgs:
        canvas.paste(im, ((w - im.width) // 2, y))
        y += im.height + gap
    for suffix in ("png", "pdf"):
        canvas.save(OUT_DIR / f"combined_6datasets_overlay.{suffix}", dpi=(150, 150))
    print("saved: combined_6datasets_overlay.{png,pdf}", canvas.size)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    montage([build_strip(ds) for ds in DATASETS])
