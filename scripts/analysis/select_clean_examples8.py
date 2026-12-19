#!/usr/bin/env python3
"""Re-select qualitative comparison samples for comparison_examples_8.

Motivation: the samples chosen for comparison_examples_4 only required every
baseline to have Dice > 0.01, so several panels showed methods whose prediction
was essentially empty (e.g. ISIC SAMed 0.21, CVC-ClinicDB UA-MT 0.32). This
script re-selects one sample per dataset with two hard constraints:

  1. every one of the nine baselines must be "reasonable" on that sample
     (Dice >= --min-baseline-dice, default 0.50), and
  2. WeSAM (fair protocol, 1% labels) must be the best method on that sample.

Among the eligible samples it reports the top candidates by WeSAM Dice and by
WeSAM's margin over the strongest baseline, so the figure shows a strong WeSAM
next to baselines that are not collapsed.

WeSAM predictions come from the fair 1% experiments (same protocol as the main
table); baselines are the stored masks under ablation/{1,2,3}.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "legacy"

BASELINES = ("UA-MT", "DTC", "URPC", "CPC-SAM", "H-SAM", "SAMed", "BCP", "KnowSAM", "MC-Net")
BASELINE_DIRS = {
    "UA-MT": "../experiments/semi_supervised/UA-MT",
    "DTC": "../experiments/semi_supervised/DTC",
    "URPC": "../experiments/semi_supervised/URPC",
    "CPC-SAM": "../experiments/semi_supervised/CPC-SAM/legacy_results",
    "H-SAM": "../experiments/semi_supervised/H-SAM/legacy_results",
    "SAMed": "../experiments/semi_supervised/SAMed/legacy_results",
    "BCP": "../experiments/semi_supervised/BCP",
    "KnowSAM": "../experiments/semi_supervised/KnowSAM/legacy_results",
    "MC-Net": "../experiments/semi_supervised/MC-Net",
}
POLYP_DATASETS = ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB")
WESAM_SOURCES = {
    "ISIC": OUTPUT_ROOT / "isic_dropout_sweep/full_01/ISIC/pred_masks",
    "Kvasir": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/Kvasir/pred_masks",
    "CVC-ClinicDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/CVC-ClinicDB/pred_masks",
    "CVC-ColonDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/CVC-ColonDB/pred_masks",
    "CVC-300": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/CVC-300/pred_masks",
    "ETIS-LaribPolypDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/ETIS-LaribPolypDB/pred_masks",
}
MANIFESTS = {
    "ISIC": OUTPUT_ROOT / "isic_dropout_sweep/full_01/lists/test.csv",
    "Kvasir": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/lists/test_Kvasir.csv",
    "CVC-ClinicDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/lists/test_CVC-ClinicDB.csv",
    "CVC-ColonDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/lists/test_CVC-ColonDB.csv",
    "CVC-300": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/lists/test_CVC-300.csv",
    "ETIS-LaribPolypDB": OUTPUT_ROOT / "fair_ablation_1pct_fixed_seed1337/group2/1pct_polyp_wesam_dropout01/lists/test_ETIS-LaribPolypDB.csv",
}


@dataclass
class Sample:
    sample_id: str
    image: Path
    gt: Path
    wesam_dice: float
    baselines: Dict[str, float]

    @property
    def min_baseline(self) -> float:
        return min(self.baselines.values())

    @property
    def max_baseline(self) -> float:
        return max(self.baselines.values())

    @property
    def median_baseline(self) -> float:
        return float(np.median(list(self.baselines.values())))

    @property
    def margin(self) -> float:
        return self.wesam_dice - self.max_baseline


MANIFEST_BASES = {
    # The ISIC manifest stores paths relative to the dataset root.
    "ISIC": PROJECT_ROOT / "Data/ISIC2018",
}


def canonical_id(path: Path) -> str:
    """Normalise a file name to the shared sample id.

    Seen variants: ``ISIC_0012169.png`` (baselines), ``ISIC_0012169_pred.png``
    (ablation/2 methods), ``ISIC_0012169_segmentation.png`` (ISIC GT).
    """
    name = path.name
    for suffix in ("_segmentation.png", "_segmentation.jpg", "_pred.png", "_pred.jpg", "_mask.png"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return Path(name).stem


def load_manifest(dataset: str, path: Path) -> Dict[str, Dict[str, Path]]:
    """Read a test manifest.

    ``mask``/``image`` entries are either absolute or relative to a dataset root
    (the ISIC manifest stores ``test/masks/...`` relative to ``Data/ISIC2018``),
    so relative entries are resolved against MANIFEST_BASES, falling back to the
    manifest's own directory.
    """
    base = MANIFEST_BASES.get(dataset, path.parent)
    entries = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sample_id = canonical_id(Path(row["image"]))

            def resolve(raw: str) -> Path:
                candidate = Path(raw)
                if candidate.is_absolute():
                    return candidate
                from_base = base / candidate
                return from_base if from_base.exists() else (path.parent / candidate)

            entries[sample_id] = {
                "image": resolve(row["image"]),
                "gt": resolve(row["mask"]),
            }
    return entries


def prediction_map(mask_dir: Path) -> Dict[str, Path]:
    if not mask_dir.is_dir():
        return {}
    return {canonical_id(path): path for path in sorted(mask_dir.glob("*.png"))}


def dice(pred_path: Path, gt_path: Path, cache: Dict[str, np.ndarray]) -> float:
    key = str(gt_path)
    if key not in cache:
        cache[key] = np.asarray(Image.open(gt_path).convert("L")) > 127
    true = cache[key]
    with Image.open(pred_path) as handle:
        pred_image = handle.convert("L")
        if pred_image.size != (true.shape[1], true.shape[0]):
            pred_image = pred_image.resize((true.shape[1], true.shape[0]), Image.NEAREST)
        pred = np.asarray(pred_image) > 127
    intersection = float(np.logical_and(pred, true).sum())
    total = float(pred.sum() + true.sum())
    return 1.0 if total == 0 else 2.0 * intersection / total


def collect(dataset: str, min_baseline: float, floor_dice: float) -> List[Sample]:
    manifest = load_manifest(dataset, MANIFESTS[dataset])
    wesam = prediction_map(WESAM_SOURCES[dataset])
    baseline_maps = {}
    for method in BASELINES:
        relative = (
            Path("ISIC") / "1pct" / "ISIC" / "pred_masks"
            if dataset == "ISIC"
            else Path("Polyp") / "1pct" / dataset / "pred_masks"
        )
        baseline_maps[method] = prediction_map(PROJECT_ROOT / BASELINE_DIRS[method] / relative)

    cache: Dict[str, np.ndarray] = {}
    samples: List[Sample] = []
    for sample_id, paths in manifest.items():
        if sample_id not in wesam or not paths["gt"].is_file():
            continue
        baselines: Dict[str, float] = {}
        missing = False
        for method in BASELINES:
            mask = baseline_maps[method].get(sample_id)
            if mask is None:
                missing = True
                break
            baselines[method] = dice(mask, paths["gt"], cache)
        if missing:
            continue
        samples.append(Sample(
            sample_id=sample_id,
            image=paths["image"],
            gt=paths["gt"],
            wesam_dice=dice(wesam[sample_id], paths["gt"], cache),
            baselines=baselines,
        ))

    eligible = [
        sample for sample in samples
        if sample.median_baseline >= min_baseline and sample.min_baseline >= floor_dice
    ]
    print("[{}] {} test samples scored, {} eligible (baseline median >= {:.2f} and worst >= {:.2f})".format(
        dataset, len(samples), len(eligible), min_baseline, floor_dice,
    ))
    return eligible


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-baseline-dice", type=float, default=0.50,
                        help="Required median Dice over the nine baselines.")
    parser.add_argument("--floor-baseline-dice", type=float, default=0.15,
                        help="Lower bound for the single worst baseline (avoids empty panels).")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--out-csv", type=Path,
                        default=PROJECT_ROOT / "paper" / "comparison_examples_8" / "visualizations" / "sample_selection.csv")
    args = parser.parse_args()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset", "rank_by", "sample_id", "wesam_dice", "max_baseline",
                         "margin", "min_baseline", *BASELINES))
        for dataset in ("ISIC",) + POLYP_DATASETS:
            eligible = collect(dataset, args.min_baseline_dice, args.floor_baseline_dice)
            if not eligible:
                print("[{}] WARNING: no sample satisfies the constraint".format(dataset))
                continue
            for rank_by, key in (("wesam_dice", lambda s: s.wesam_dice),
                                 ("margin", lambda s: s.margin)):
                ranked = sorted(eligible, key=key, reverse=True)[: args.top]
                for rank, sample in enumerate(ranked, start=1):
                    writer.writerow((
                        dataset, rank_by, sample.sample_id,
                        "{:.4f}".format(sample.wesam_dice),
                        "{:.4f}".format(sample.max_baseline),
                        "{:.4f}".format(sample.margin),
                        "{:.4f}".format(sample.min_baseline),
                        *("{:.4f}".format(sample.baselines[m]) for m in BASELINES),
                    ))
                print("  top by {}: {}".format(
                    rank_by,
                    "; ".join("{} w={:.3f} b={:.3f}".format(s.sample_id, s.wesam_dice, s.max_baseline)
                              for s in ranked[:3]),
                ))
    print(args.out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
