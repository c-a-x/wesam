#!/usr/bin/env python3
"""Combine the six dataset comparison strips into a single 3x2 montage."""
from pathlib import Path
from PIL import Image

VIZ_DIR = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/comparison_examples_8/visualizations")
OUT = VIZ_DIR / "combined_6datasets.png"

ORDER = [
    "Kvasir_1pt.png",
    "CVC-ClinicDB_1pt.png",
    "CVC-ColonDB_1pt.png",
    "CVC-300_1pt.png",
    "ETIS-LaribPolypDB_1pt.png",
    "ISIC_1pt.png",
]

COLS, ROWS = 1, 6
GAP = 24
BG = (255, 255, 255)

paths = [VIZ_DIR / n for n in ORDER if (VIZ_DIR / n).exists()]
assert len(paths) == 6, f"expected 6 images, found {len(paths)}"

imgs = [Image.open(p).convert("RGB") for p in paths]
for p, im in zip(paths, imgs):
    print(p.name, im.size)

cell_w = max(im.width for im in imgs)
scaled = [im.resize((cell_w, round(im.height * cell_w / im.width)), Image.LANCZOS)
          for im in imgs]

row_h = [max(im.height for im in scaled[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
W = COLS * cell_w + (COLS + 1) * GAP
H = sum(row_h) + (ROWS + 1) * GAP

canvas = Image.new("RGB", (W, H), BG)
y = GAP
for r in range(ROWS):
    x = GAP
    for im in scaled[r * COLS:(r + 1) * COLS]:
        canvas.paste(im, (x, y + (row_h[r] - im.height) // 2))
        x += cell_w + GAP
    y += row_h[r] + GAP

canvas.save(OUT, dpi=(150, 150))
print("saved:", OUT, canvas.size)
