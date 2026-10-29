"""Generate the two paper figures for the WeSAM comparison study.

Figure 1 (bar chart): nine semi-supervised / SAM-family baselines at 1% and 10%
labeled budgets on ISIC-2018, with WeSAM at 1% as a horizontal reference line.
Baseline numbers come from comparison_examples_4/metrics.csv (the aggregation of
the nine ablation experiments; identical to the values in the main table).
WeSAM 1% line = accelerated protocol, seed 3407 (main table value).

Figure 2 (table): fully-supervised UNet (Pytorch-UNet, modern_100pct run,
evaluated on the same external test sets), nnUNet (internal fold-0 validation),
and WeSAM at 10% and 100% (accelerated protocol, seed 3407).

Outputs: comparison_examples_8/figures/fig1_nine_methods_isic.{png,pdf}
         comparison_examples_8/figures/fig2_supervised_comparison.{png,pdf}
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "comparison_examples_8" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data ----
METHOD_ORDER = ["UA-MT", "DTC", "URPC", "CPC-SAM", "H-SAM", "SAMed", "BCP", "KnowSAM", "MC-Net"]


def load_baselines() -> dict[str, dict[str, float]]:
    rows = list(csv.DictReader(open(ROOT / "comparison_examples_4" / "metrics.csv")))
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["dataset"] != "ISIC":
            continue
        out.setdefault(r["method"], {})[r["ratio"]] = float(r["iou"]) * 100
    return out


WESAM_1PCT_ISIC = 81.61  # fair protocol, seed 1337, main table

# Figure 2 data: (method, dataset) -> (dice, iou); all in percent.
UNET = {  # Pytorch-UNet modern_100pct, seed 3407, external test sets
    "ISIC2018": (84.96, 76.75),
    "Kvasir": (79.06, 70.08),
    "CVC-ClinicDB": (76.53, 69.21),
    "CVC-ColonDB": (54.38, 44.75),
    "CVC-300": (69.50, 60.59),
    "ETIS-LaribPolypDB": (37.74, 30.94),
}
NNUNET = {  # nnUNet fold_0 checkpoint_final, external test sets (same as WeSAM)
    "ISIC2018": (82.09, 74.07),
    "Kvasir": (90.16, 84.48),
    "CVC-ClinicDB": (89.26, 84.90),
    "CVC-ColonDB": (78.66, 70.27),
    "CVC-300": (87.22, 79.31),
    "ETIS-LaribPolypDB": (59.83, 51.73),
}
# WeSAM rows follow the fair family (seed 1337, prompt-dropout 0.1), matching
# the main comparison table.
WESAM_10PCT = {
    "ISIC2018": (89.06, 81.91),
    "Kvasir": (88.10, 82.07),
    "CVC-ClinicDB": (82.94, 77.14),
    "CVC-ColonDB": (78.12, 70.92),
    "CVC-300": (88.38, 81.96),
    "ETIS-LaribPolypDB": (74.98, 68.11),
}
WESAM_FULL = {
    "ISIC2018": (88.74, 81.50),
    "Kvasir": (89.26, 83.35),
    "CVC-ClinicDB": (80.28, 73.70),
    "CVC-ColonDB": (77.16, 70.01),
    "CVC-300": (90.10, 83.92),
    "ETIS-LaribPolypDB": (74.73, 68.55),
}
POLYP_DOMAINS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]

# ------------------------------------------------------------- figure 1 ----
base = load_baselines()
x = np.arange(len(METHOD_ORDER))
w = 0.38
v1 = [base[m]["1pct"] for m in METHOD_ORDER]
v10 = [base[m]["10pct"] for m in METHOD_ORDER]

fig, ax = plt.subplots(figsize=(10, 5.2))
b1 = ax.bar(x - w / 2, v1, w, label="1% labeled", color="#8fb8de", edgecolor="#2c5f8a", linewidth=0.6)
b10 = ax.bar(x + w / 2, v10, w, label="10% labeled", color="#2c5f8a", edgecolor="#1b3a54", linewidth=0.6)
ax.axhline(WESAM_1PCT_ISIC, color="#c0392b", linestyle="--", linewidth=1.6)
ax.text(len(METHOD_ORDER) - 0.45, WESAM_1PCT_ISIC + 1.0, f"WeSAM (1%): {WESAM_1PCT_ISIC:.2f}",
        color="#c0392b", fontsize=10, ha="right", fontweight="bold")

for bars in (b1, b10):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=7.5, color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(METHOD_ORDER, fontsize=10)
ax.set_ylabel("IoU (%)", fontsize=11)
ax.set_ylim(0, 92)
ax.set_title("Comparison with semi-supervised and SAM-based methods on ISIC-2018", fontsize=12)
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25, linewidth=0.5)
fig.tight_layout()
fig.savefig(OUT / "fig1_nine_methods_isic.png", dpi=300)
fig.savefig(OUT / "fig1_nine_methods_isic.pdf")
plt.close(fig)

# ------------------------------------------------------------- figure 2 ----
# Row layout: dataset blocks with (method, dice, iou); dataset shown once per block.
polyp_mean_unet = (np.mean([UNET[d][0] for d in POLYP_DOMAINS]), np.mean([UNET[d][1] for d in POLYP_DOMAINS]))
polyp_mean_nn = (np.mean([NNUNET[d][0] for d in POLYP_DOMAINS]), np.mean([NNUNET[d][1] for d in POLYP_DOMAINS]))
polyp_mean_10 = (np.mean([WESAM_10PCT[d][0] for d in POLYP_DOMAINS]), np.mean([WESAM_10PCT[d][1] for d in POLYP_DOMAINS]))
# Use the raw-source means (82.31/75.90) to match the Full-supervision tex table;
# averaging the rounded per-domain values would give 75.91 (rounding drift).
polyp_mean_full = (82.31, 75.90)
blocks = [
    ("ISIC2018", [
        ("UNet (100% sup.)", *UNET["ISIC2018"]),
        ("nnUNet (100% sup.)", *NNUNET["ISIC2018"]),
        ("WeSAM (10%)", *WESAM_10PCT["ISIC2018"]),
        ("WeSAM (100%)", *WESAM_FULL["ISIC2018"]),
    ]),
]
for d in POLYP_DOMAINS:
    blocks.append((d, [
        ("UNet (100% sup.)", *UNET[d]),
        ("nnUNet (100% sup.)", *NNUNET[d]),
        ("WeSAM (10%)", *WESAM_10PCT[d]),
        ("WeSAM (100%)", *WESAM_FULL[d]),
    ]))
blocks.append(("Polyp (mean of 5)", [
    ("UNet (100% sup.)", *polyp_mean_unet),
    ("nnUNet (100% sup.)", *polyp_mean_nn),
    ("WeSAM (10%)", *polyp_mean_10),
    ("WeSAM (100%)", *polyp_mean_full),
]))

n_rows = sum(len(b[1]) for b in blocks)
fig, ax = plt.subplots(figsize=(8.6, 0.40 * n_rows + 2.4))
ax.axis("off")

cell_text, cell_colors = [], []
for ds, entries in blocks:
    for i, (method, dice, iou) in enumerate(entries):
        cell_text.append([ds if i == 0 else "", method, f"{dice:.2f}", f"{iou:.2f}"])
        shade = "#fdecea" if method.startswith("WeSAM") else "#ffffff"
        cell_colors.append([shade, shade, shade, shade])

table = ax.table(
    cellText=cell_text,
    colLabels=["Dataset", "Method", "Dice (%)", "IoU (%)"],
    cellColours=cell_colors,
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.32)

for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#bbbbbb")
    if r == 0:
        cell.set_facecolor("#1b3a54")
        cell.set_text_props(color="white", fontweight="bold")
    elif c == 0:
        cell.set_text_props(fontweight="bold", color="#1b3a54")
    elif c == 3:
        cell.set_text_props(fontweight="bold")

# Separator lines between dataset blocks.
row_idx = 1
for ds, entries in blocks[:-1]:
    row_idx += len(entries)
    for c in range(4):
        table[(row_idx, c)].visible_edges = "T"
        table[(row_idx, c)].set_edgecolor("#1b3a54")
        table[(row_idx, c)].set_linewidth(1.2)

ax.set_title("Fully-supervised baselines vs. WeSAM (10% and 100% labeled; fair protocol, seed 1337)",
             fontsize=12, pad=14)
fig.text(0.5, 0.012,
         "All rows are evaluated on the same external test sets (ISIC test / five polyp domains) with per-image mean Dice/IoU. "
         "nnUNet: fold_0, 100% training data; UNet: modern medical config, 100% training data, seed 3407.",
         ha="center", fontsize=7.5, color="#555555")
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(OUT / "fig2_supervised_comparison.png", dpi=300)
fig.savefig(OUT / "fig2_supervised_comparison.pdf")
plt.close(fig)

print("written:")
for p in sorted(OUT.glob("fig[12]*")):
    print(" ", p)
