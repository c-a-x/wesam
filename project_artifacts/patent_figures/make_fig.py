#!/usr/bin/env python3
"""Rebuild the six-dataset qualitative comparison in a clean figure style:
no per-row titles, no per-cell Dice captions; dataset labels rotated on the left,
method names once at the bottom, GT at the right. Panels are cropped from the
already-rendered comparison strips (identical overlay rendering)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIZ = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/comparison_examples_8/visualizations")
ARTIFACTS = Path(__file__).resolve().parents[1]
OUT = ARTIFACTS / "patent_figures" / "fig4_qualitative_6datasets.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

CJK = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
CJK_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
F_ROW = ImageFont.truetype(CJK, 19, index=2)
F_COL = ImageFont.truetype(CJK, 22, index=2)
F_COL_B = ImageFont.truetype(CJK_B, 22, index=2)

DATASETS = [
    ("ISIC", "ISIC-2018"),
    ("Kvasir", "Kvasir"),
    ("CVC-ClinicDB", "CVC-ClinicDB"),
    ("CVC-ColonDB", "CVC-ColonDB"),
    ("CVC-300", "CVC-300"),
    ("ETIS-LaribPolypDB", "ETIS-LaribPolypDB"),
]
TILES = [("Image", "图像"), ("UA-MT", "UA-MT"), ("DTC", "DTC"), ("URPC", "URPC"),
         ("CPC-SAM", "CPC-SAM"), ("H-SAM", "H-SAM"), ("SAMed", "SAMed"),
         ("BCP", "BCP"), ("KnowSAM", "KnowSAM"), ("MC-Net", "MC-Net"),
         ("WeSAM", "本方法"), ("Ground truth", "真值")]

PANEL, GAP, LGAP = 240, 8, 12
PANEL_H = 235          # drop the 3 px caption sliver at the bottom of each panel
LEFT_W, BOT_H, MARG = 42, 44, 6
SRC_MARGIN, SRC_TITLE, SRC_FOOT = 12, 30, 20   # geometry of the original strips


def crop_panels(ds):
    strip = Image.open(VIZ / f"{ds}_1pt_overlay.png").convert("RGB")
    y = SRC_MARGIN + SRC_TITLE + SRC_FOOT
    return [strip.crop((SRC_MARGIN + i * (PANEL + SRC_MARGIN), y,
                        SRC_MARGIN + i * (PANEL + SRC_MARGIN) + PANEL, y + PANEL_H))
            for i in range(len(TILES))]


def rot_label(text, font):
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    tw, th = int(d.textlength(text, font=font)), font.size + 10
    tmp = Image.new("RGB", (tw + 10, th), "white")
    ImageDraw.Draw(tmp).text((5, 3), text, font=font, fill=(0, 0, 0))
    return tmp.rotate(90, expand=True)


W = MARG + LEFT_W + len(TILES) * PANEL + (len(TILES) - 1) * GAP + MARG
H = MARG + len(DATASETS) * PANEL_H + (len(DATASETS) - 1) * LGAP + BOT_H + MARG
canvas = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(canvas)

for r, (ds, label) in enumerate(DATASETS):
    y = MARG + r * (PANEL_H + LGAP)
    lab = rot_label(label, F_ROW)
    canvas.paste(lab, (MARG + (LEFT_W - lab.width) // 2, y + (PANEL_H - lab.height) // 2))
    for c, panel in enumerate(crop_panels(ds)):
        canvas.paste(panel, (MARG + LEFT_W + c * (PANEL + GAP), y))

label_y = MARG + len(DATASETS) * PANEL_H + (len(DATASETS) - 1) * LGAP + 8
for c, (tile, text) in enumerate(TILES):
    font = F_COL_B if tile == "WeSAM" else F_COL
    x = MARG + LEFT_W + c * (PANEL + GAP)
    tw = draw.textlength(text, font=font)
    draw.text((x + (PANEL - tw) / 2, label_y), text, font=font, fill=(0, 0, 0))

canvas.save(OUT, dpi=(300, 300))
print("saved:", OUT, canvas.size)
