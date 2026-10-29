#!/usr/bin/env python3
"""Rebuild the six comparison strips with prediction masks overlaid on the
original images (predictions in red, ground truth in green), then montage
them into a 1x6 figure. Source paths come from montage_audit.csv."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIZ_DIR = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/comparison_examples_8/visualizations")
CSV = VIZ_DIR / "montage_audit.csv"
OUT_MONTAGE = VIZ_DIR / "combined_6datasets_overlay.png"

FONT_DIR = Path("/usr/local/anaconda3/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf")
F_TITLE = ImageFont.truetype(FONT_DIR / "DejaVuSans-Bold.ttf", 22)
F_FOOT = ImageFont.truetype(FONT_DIR / "DejaVuSans.ttf", 13)
F_CAP = ImageFont.truetype(FONT_DIR / "DejaVuSans.ttf", 15)
F_CAP_BOLD = ImageFont.truetype(FONT_DIR / "DejaVuSans-Bold.ttf", 15)

DATASETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300",
            "ETIS-LaribPolypDB", "ISIC"]

TILE_ORDER = ["Image", "UA-MT", "DTC", "URPC", "CPC-SAM", "H-SAM",
              "SAMed", "BCP", "KnowSAM", "MC-Net", "WeSAM", "Ground truth"]

PRED_COLOR = np.array([0, 170, 255], dtype=float)      # cyan-blue overlay for predictions
GT_COLOR = np.array([80, 200, 90], dtype=float)      # green overlay for ground truth
ALPHA = 0.5
WESAM_CAP = (196, 121, 0)
GT_CAP = (90, 90, 90)
BLACK = (90, 90, 90)

PANEL = 240          # square panel side (px)
GAP_P = 12           # gap between panels
MARGIN = 12
TITLE_H = 30
FOOT_H = 20
CAP_H = 30

rows = list(csv.DictReader(open(CSV)))


def fit_square(im, size, fill):
    """Resize keeping aspect ratio, center-pad to a size x size canvas."""
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new(im.mode, (size, size), fill)
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def make_panel(img_path, mask_path):
    """Original image, with mask overlaid if mask_path is given."""
    img = Image.open(img_path).convert("RGB")
    img = fit_square(img, PANEL, (0, 0, 0))
    if mask_path is None:
        return img
    mask = Image.open(mask_path).convert("L")
    mask = fit_square(mask, PANEL, 0)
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
    return txt, (WESAM_CAP if tile == "WeSAM" else BLACK)


def build_strip(ds):
    sub = [r for r in rows if r["dataset"] == ds]
    assert len(sub) == 12, f"{ds}: expected 12 rows, got {len(sub)}"
    by_tile = {r["tile"]: r for r in sub}

    W = 2 * MARGIN + len(TILE_ORDER) * PANEL + (len(TILE_ORDER) - 1) * GAP_P
    H = MARGIN + TITLE_H + FOOT_H + PANEL + CAP_H + MARGIN
    strip = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(strip)

    d.text((MARGIN, MARGIN), f"{ds} (1% labels): method comparison",
           font=F_TITLE, fill=(0, 0, 0))
    d.text((MARGIN, MARGIN + TITLE_H),
           "WeSAM column: fair protocol (seed 1337, 1% training prompts, prompt-dropout 0.1, "
           "1% labels); baselines reproduced from comparison_examples_4. GT at right.",
           font=F_FOOT, fill=(90, 90, 90))

    y_top = MARGIN + TITLE_H + FOOT_H
    for i, tile in enumerate(TILE_ORDER):
        r = by_tile[tile]
        img_path = r["source"] if tile == "Image" else None
        mask_path = None if tile == "Image" else r["source"]
        if tile == "Image":
            panel = make_panel(r["source"], None)
        else:
            panel = make_panel(by_tile["Image"]["source"], r["source"])
        x = MARGIN + i * (PANEL + GAP_P)
        strip.paste(panel, (x, y_top))

        txt, color = caption(tile, r["dice"])
        font = F_CAP_BOLD if tile == "WeSAM" else F_CAP
        tw = d.textlength(txt, font=font)
        d.text((x + (PANEL - tw) / 2, y_top + PANEL + 4), txt, font=font, fill=color)

    out = VIZ_DIR / f"{ds}_1pt_overlay.png"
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
    canvas.save(OUT_MONTAGE, dpi=(150, 150))
    print("saved:", OUT_MONTAGE.name, canvas.size)


if __name__ == "__main__":
    strips = [build_strip(ds) for ds in DATASETS]
    montage(strips)
