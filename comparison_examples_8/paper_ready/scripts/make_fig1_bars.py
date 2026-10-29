#!/usr/bin/env python3
"""Paper-ready Figure 1: nine semi-supervised / SAM-family baselines at 1% and
10% labeled budgets on ISIC-2018, with DuetSAM at 1% as a horizontal reference.

Differences from the exploratory version (make_comparison_figures.py):
  * No in-figure title (belongs to the LaTeX caption).
  * Method renamed WeSAM -> DuetSAM per the paper naming scheme.

Outputs: comparison_examples_8/paper_ready/figures/fig1_nine_methods_isic.{png,pdf}
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/datanas01/nas01/Student-home/2024U/YBC/DuetSAM")
OUT = ROOT / "comparison_examples_8" / "paper_ready" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = ["UA-MT", "DTC", "URPC", "CPC-SAM", "H-SAM", "SAMed", "BCP", "KnowSAM", "MC-Net"]


def load_baselines() -> dict[str, dict[str, float]]:
    rows = list(csv.DictReader(open(ROOT / "comparison_examples_4" / "metrics.csv")))
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["dataset"] != "ISIC":
            continue
        out.setdefault(r["method"], {})[r["ratio"]] = float(r["iou"]) * 100
    return out


DUETSAM_1PCT_ISIC = 81.61  # fair protocol, seed 1337, main table

base = load_baselines()
x = np.arange(len(METHOD_ORDER))
w = 0.38
v1 = [base[m]["1pct"] for m in METHOD_ORDER]
v10 = [base[m]["10pct"] for m in METHOD_ORDER]

fig, ax = plt.subplots(figsize=(10, 5.2))
b1 = ax.bar(x - w / 2, v1, w, label="1% labeled", color="#8fb8de", edgecolor="#2c5f8a", linewidth=0.6)
b10 = ax.bar(x + w / 2, v10, w, label="10% labeled", color="#2c5f8a", edgecolor="#1b3a54", linewidth=0.6)
ax.axhline(DUETSAM_1PCT_ISIC, color="#c0392b", linestyle="--", linewidth=1.6)
ax.text(len(METHOD_ORDER) - 0.45, DUETSAM_1PCT_ISIC + 1.0, f"DuetSAM (1%): {DUETSAM_1PCT_ISIC:.2f}",
        color="#c0392b", fontsize=10, ha="right", fontweight="bold")

for bars in (b1, b10):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=7.5, color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(METHOD_ORDER, fontsize=10)
ax.set_ylabel("IoU (%)", fontsize=11)
ax.set_ylim(0, 92)
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25, linewidth=0.5)
fig.tight_layout()
fig.savefig(OUT / "fig1_nine_methods_isic.png", dpi=300)
fig.savefig(OUT / "fig1_nine_methods_isic.pdf")
plt.close(fig)
print("saved:", OUT / "fig1_nine_methods_isic.png")
