#!/usr/bin/env python3
"""Plot the fair-protocol label-budget progression (IFP-only -> Full labels + IFP).

This is the examples_8 counterpart of scripts/plot_prompt_budget_curves.py
(which lives in comparison_examples_4/line_charts and mixed accelerated and
accelerated-oracle numbers). Differences of this version, all deliberate:

  * Every point comes from the FAIR family: seed 1337, labeled-prompt-mode=ifp,
    train-prompt-dropout 0.1, lr 2e-4, 10 epochs, batch 4, warmup 100,
    alignment 1 epoch (seed 1337), teacher weight 0.1. The only variable along
    the x-axis is how many labeled images are used.
  * The first point is no longer called "No semi-supervision"; it is the
    IFP-only prompt backend evaluated with a frozen SAM2 (no training at all),
    using the budget-matched 1% reference set (26 ISIC / 13 Polyp images).
  * The last point is NOT a GT-point oracle: it is the full-supervision run of
    the same fair protocol (fair_full_drop01_s1337), i.e. "Full labels + IFP".
  * Terminology uses "labels" everywhere; no point is annotated with GT.

Outputs (default comparison_examples_8/line_charts):
  curve_metrics.csv                       audited numbers with source paths
  <Dataset>_prompt_progression.png/.pdf   one panel per dataset + Mean panel
  all_datasets_prompt_progression.png/.pdf  7-panel overview figure
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "legacy"
DEFAULT_OUT = PROJECT_ROOT / "paper" / "comparison_examples_8" / "line_charts"

POLYP_DATASETS = ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB")

IFP_ONLY_ROOT = OUTPUT_ROOT / "fair_budget_matched_20260919" / "group1" / "ifp_only"
FIVESHOT_ROOT = OUTPUT_ROOT / "fair_5shot_drop01_s1337"
ONEPCT_ISIC = OUTPUT_ROOT / "isic_dropout_sweep" / "full_01"
ONEPCT_POLYP = OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337" / "group2" / "1pct_polyp_wesam_dropout01"
TENPCT_ROOT = OUTPUT_ROOT / "fair_ablation_10pct_seed1337_rerun"
FULL_ROOT = OUTPUT_ROOT / "fair_full_drop01_s1337"

CONDITIONS = (
    "IFP-only",
    "5 labels + IFP",
    "1% labels + IFP",
    "10% labels + IFP",
    "Full labels + IFP",
)
DISPLAY_LABELS = (
    "IFP-only\n(frozen SAM2)",
    "5 labels + IFP",
    "1% labels + IFP",
    "10% labels + IFP",
    "Full labels + IFP",
)
# Short ticks for the multi-panel overview, where the two-line labels would rotate.
OVERVIEW_LABELS = ("IFP-only", "5 labels", "1%", "10%", "Full")
SUBTITLE = (
    "One protocol throughout (seed 1337, prompt-dropout 0.1): frozen SAM2 + IFP points, "
    "then 5 / 1% / 10% / 100% labeled images."
)


@dataclass(frozen=True)
class Point:
    condition: str
    source: Path
    dice: float
    iou: float


# --------------------------------------------------------------------------- #
# loaders: every number is read from an experiment artifact, never hard-coded
# --------------------------------------------------------------------------- #
def load_ifp_only(dataset: str) -> Point:
    """IFP prompt backend with a frozen SAM2 (no training, no pseudo-labels).

    Uses the budget-matched 1% reference set (26 ISIC / 13 Polyp images), which is
    the best IFP-only configuration of the group-1 prompt-backend ablation.
    """
    source = IFP_ONLY_ROOT / ("ISIC/1pct" if dataset == "ISIC" else "Polyp/1pct") / "summary.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    row = payload["results"]["test" if dataset == "ISIC" else dataset]
    return Point(CONDITIONS[0], source, float(row["mean_f1"]), float(row["mean_iou"]))


def load_isic_final(dataset: str, source: Path) -> Point:
    """final_test_best_student row of an ISIC metrics.csv."""
    with source.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if "final_test" in row["Name"]]
    if not rows:
        raise RuntimeError("No final_test row in {}".format(source))
    row = rows[-1]
    return Point(CONDITIONS[1], source, float(row["Mean F1"]), float(row["Mean IoU"]))


def load_polyp_final(dataset: str, source: Path) -> Point:
    """Per-domain row of a Polyp test_metrics.csv (best-student checkpoint)."""
    with source.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["Dataset"] == dataset]
    if not rows:
        raise RuntimeError("No {} row in {}".format(dataset, source))
    row = rows[-1]
    return Point(CONDITIONS[1], source, float(row["Mean F1"]), float(row["Mean IoU"]))


def source_for(dataset: str, condition: str) -> Path:
    if dataset == "ISIC":
        table = {
            CONDITIONS[1]: FIVESHOT_ROOT / "isic_5shot_drop01_s1337" / "ISIC" / "metrics.csv",
            CONDITIONS[2]: ONEPCT_ISIC / "ISIC" / "metrics.csv",
            CONDITIONS[3]: TENPCT_ROOT / "isic_dropout_01" / "ISIC" / "metrics.csv",
            CONDITIONS[4]: FULL_ROOT / "isic_full_drop01_s1337" / "ISIC" / "metrics.csv",
        }
    else:
        table = {
            CONDITIONS[1]: FIVESHOT_ROOT / "polyp_5shot_drop01_s1337" / "test_metrics.csv",
            CONDITIONS[2]: ONEPCT_POLYP / "test_metrics.csv",
            CONDITIONS[3]: TENPCT_ROOT / "polyp_dropout_01" / "test_metrics.csv",
            CONDITIONS[4]: FULL_ROOT / "polyp_full_drop01_s1337" / "test_metrics.csv",
        }
    return table[condition]


def dataset_points(dataset: str) -> List[Point]:
    points = [load_ifp_only(dataset)]
    for condition in CONDITIONS[1:]:
        points.append(
            load_isic_final(dataset, source_for(dataset, condition))
            if dataset == "ISIC"
            else load_polyp_final(dataset, source_for(dataset, condition))
        )
    return points


def update_condition(points: Sequence[Point]) -> None:
    """Rewrite the condition field of each point with its canonical name."""
    for point, condition in zip(points, CONDITIONS):
        object.__setattr__(point, "condition", condition)


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
DICE_COLOR, IOU_COLOR = "#007f7b", "#c4512d"


def render_panel(axis, dataset: str, points: Sequence[Point], short_ticks: bool = False) -> None:
    x = np.arange(len(points))
    dice = np.asarray([point.dice * 100.0 for point in points])
    iou = np.asarray([point.iou * 100.0 for point in points])

    axis.set_facecolor("#fbfcfd")
    axis.axvspan(-0.35, 0.35, color="#e9ecef", alpha=0.8, zorder=0)
    axis.axvspan(len(points) - 1.35, len(points) - 0.65, color="#fff3cd", alpha=0.85, zorder=0)
    axis.plot(x, dice, color=DICE_COLOR, marker="o", markersize=8, linewidth=2.6, label="Dice")
    axis.plot(x, iou, color=IOU_COLOR, marker="s", markersize=7, linewidth=2.6, label="IoU")

    for index, value in enumerate(dice):
        axis.annotate(
            "{:.2f}".format(value), (index, value), xytext=(0, 10), textcoords="offset points",
            ha="center", color="#006965", fontsize=9, fontweight="bold",
        )
    for index, value in enumerate(iou):
        axis.annotate(
            "{:.2f}".format(value), (index, value), xytext=(0, -16), textcoords="offset points",
            ha="center", color="#9e3d21", fontsize=9, fontweight="bold",
        )

    axis.set_xlim(-0.45, len(points) - 0.55)
    axis.set_ylim(0, 100)
    axis.set_xticks(x, OVERVIEW_LABELS if short_ticks else DISPLAY_LABELS, fontsize=11 if short_ticks else 9)
    if short_ticks:
        axis.set_xlabel("Label budget + IFP points", fontsize=10)
    axis.set_ylabel("Final test score (%)", fontsize=11)
    axis.grid(axis="y", color="#d6dde2", linewidth=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="lower right", frameon=True, edgecolor="#cfd8dc", fontsize=9)
    axis.set_title(dataset, fontsize=14, pad=10, fontweight="bold")


def plot_dataset(dataset: str, points: Sequence[Point], out_dir: Path) -> List[Path]:
    fig, axis = plt.subplots(figsize=(13.5, 7.2), dpi=180)
    fig.patch.set_facecolor("white")
    render_panel(axis, dataset, points)
    axis.set_xlabel("Label budget (all with IFP points)", fontsize=11)
    axis.set_title("{}: label and prompt progression".format(dataset), fontsize=15, pad=26, fontweight="bold")
    axis.text(0.5, 1.015, SUBTITLE, transform=axis.transAxes, ha="center", va="bottom",
              fontsize=9, color="#455a64")
    fig.tight_layout()

    outputs = []
    for suffix in ("png", "pdf"):
        output = out_dir / "{}_prompt_progression.{}".format(dataset, suffix)
        fig.savefig(output, bbox_inches="tight")
        outputs.append(output)
    plt.close(fig)
    return outputs


def plot_overview(datasets: Sequence[str], all_points: Dict[str, List[Point]], out_dir: Path) -> List[Path]:
    rows, cols = 2, 4
    fig, axes = plt.subplots(rows, cols, figsize=(26, 13), dpi=150)
    fig.patch.set_facecolor("white")
    for index, dataset in enumerate(datasets):
        render_panel(axes.flat[index], dataset, all_points[dataset], short_ticks=True)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.0, 0.98,
        "Label-efficiency progression\n"
        "(fair protocol: seed 1337, prompt-dropout 0.1)\n\n"
        "IFP-only      frozen SAM2 + IFP points\n"
        "5 labels + IFP  5-shot setting\n"
        "1% labels + IFP  26 / 13 labeled images\n"
        "10% labels + IFP 259 / 130 labeled images\n"
        "Full labels + IFP 2594 / 1305 labeled images\n\n"
        "Dice is mean F1; IoU is the mean over per-image masks.\n"
        "Image counts are ISIC / Polyp.\n\n"
        "Mean panel averages the 6 test datasets (same\n"
        "definition as the group-1 ablation table).",
        transform=axes.flat[-1].transAxes, ha="left", va="top", fontsize=12, color="#37474f",
        linespacing=1.7,
    )
    fig.suptitle("WeSAM label and prompt progression (fair protocol, seed 1337)", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    outputs = []
    for suffix in ("png", "pdf"):
        output = out_dir / "all_datasets_prompt_progression.{}".format(suffix)
        fig.savefig(output, bbox_inches="tight")
        outputs.append(output)
    plt.close(fig)
    return outputs


def write_audit(all_points: Dict[str, List[Point]], out_dir: Path) -> Path:
    output = out_dir / "curve_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "order", "condition", "dice", "iou", "source"))
        writer.writeheader()
        for dataset, points in all_points.items():
            for order, point in enumerate(points):
                writer.writerow({
                    "dataset": dataset,
                    "order": order,
                    "condition": point.condition,
                    "dice": "{:.6f}".format(point.dice),
                    "iou": "{:.6f}".format(point.iou),
                    "source": str(point.source),
                })
    return output


def mean_points(all_points: Dict[str, List[Point]]) -> List[Point]:
    """Unweighted mean over the six test datasets (same protocol as Table 'Mean')."""
    means = []
    for order, condition in enumerate(CONDITIONS):
        dice = float(np.mean([points[order].dice for points in all_points.values()]))
        iou = float(np.mean([points[order].iou for points in all_points.values()]))
        source = all_points["ISIC"][order].source
        means.append(Point(condition, source, dice, iou))
    return means


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_points: Dict[str, List[Point]] = {}
    for dataset in ("ISIC",) + POLYP_DATASETS:
        points = dataset_points(dataset)
        update_condition(points)
        all_points[dataset] = points
    all_points["Mean (6 datasets)"] = mean_points(
        {key: value for key, value in all_points.items()}
    )

    for dataset, points in all_points.items():
        for output in plot_dataset(dataset, points, args.out_dir):
            print(output)
    for output in plot_overview(list(all_points), all_points, args.out_dir):
        print(output)
    print(write_audit(all_points, args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
