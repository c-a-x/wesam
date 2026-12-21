#!/usr/bin/env python3
"""Export a compact 10% multi-seed analysis bundle for paper reports.

The bundle includes per-seed/per-set evaluation metrics, per-epoch training
curves, effective configurations, queue history, and compressed raw logs.
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import tarfile
from pathlib import Path

ROOT = Path("/datanas01/nas01/Student-home/2024U/YBC")
BENCH = ROOT / "experiments/semi_supervised/benchmark"
P1 = BENCH / "duetsam_v2_frozen_1pct_20261214"
P10 = BENCH / "duetsam_v2_frozen_10pct_20261215"
OUT = ROOT / "DuetSAM/paper/reports/10pct_multiseed_20261221"
SEEDS = (42, 2024, 2025, 2026)
GROUPS = ("Polyp", "ISIC", "BUSI", "ACDC-RV", "ACDC-MYO", "ACDC-LV")
BUDGETS = (("1pct", 1, P1), ("10pct", 10, P10))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect_eval(rows: list[dict], per_set_rows: list[dict]) -> None:
    for budget_name, budget, prod in BUDGETS:
        for group in GROUPS:
            for seed in SEEDS:
                for split in ("val", "test"):
                    path = prod / "evals" / f"{group}_seed{seed}_{split}" / "summary_w5f.json"
                    if not path.is_file():
                        continue
                    data = json.loads(path.read_text(encoding="utf-8"))
                    for variant, values in data.get("variants", {}).items():
                        rows.append({
                            "budget": budget_name,
                            "split": split,
                            "group": group,
                            "seed": seed,
                            "variant": variant,
                            "n_sets": len(values.get("per_set", {})),
                            "macro_dice": values.get("macro_dice"),
                            "macro_iou": values.get("macro_iou"),
                            "macro_hd95": values.get("macro_hd95"),
                        })
                        if split == "test":
                            for set_name, set_values in values.get("per_set", {}).items():
                                per_set_rows.append({
                                    "budget": budget_name,
                                    "group": group,
                                    "seed": seed,
                                    "set": set_name,
                                    "variant": variant,
                                    "n": set_values.get("n"),
                                    "dice": set_values.get("dice"),
                                    "iou": set_values.get("iou"),
                                    "hd95_224": set_values.get("hd95_224"),
                                    "asd_224": set_values.get("asd_224"),
                                })


def collect_epochs(rows: list[dict]) -> None:
    for budget_name, budget, prod in BUDGETS:
        for group in GROUPS:
            for seed in SEEDS:
                path = prod / "runs" / f"{group}_seed{seed}" / group / "metrics.csv"
                if not path.is_file():
                    continue
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        rows.append({
                            "budget": budget_name,
                            "group": group,
                            "seed": seed,
                            "epoch": row.get("epoch"),
                            "name": row.get("Name"),
                            "prompt": row.get("Prompt"),
                            "mean_iou": row.get("Mean IoU"),
                            "mean_f1": row.get("Mean F1"),
                        })


def collect_configs(rows: list[dict]) -> None:
    for budget_name, budget, prod in BUDGETS:
        for group in GROUPS:
            for seed in SEEDS:
                path = prod / "runs" / f"{group}_seed{seed}" / "effective_config.json"
                if not path.is_file():
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                rows.append({"budget": budget_name, "group": group, "seed": seed, **data})


def summarize(eval_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in eval_rows:
        if row["split"] != "test":
            continue
        key = (row["budget"], row["group"], row["variant"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (budget, group, variant), rows in sorted(grouped.items()):
        def stat(field: str) -> tuple[float, float]:
            values = [float(r[field]) for r in rows if r[field] is not None]
            if not values:
                return float("nan"), float("nan")
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            return mean, std
        dice_mean, dice_std = stat("macro_dice")
        iou_mean, iou_std = stat("macro_iou")
        hd95_mean, hd95_std = stat("macro_hd95")
        summary.append({
            "budget": budget,
            "group": group,
            "variant": variant,
            "n_seeds": len(rows),
            "dice_mean": round(dice_mean, 4),
            "dice_std": round(dice_std, 4),
            "iou_mean": round(iou_mean, 4),
            "iou_std": round(iou_std, 4),
            "hd95_mean": round(hd95_mean, 4),
            "hd95_std": round(hd95_std, 4),
        })
    return summary


def make_log_archive(prod: Path, budget_name: str) -> Path:
    target = OUT / f"training_logs_{budget_name}.tar.gz"
    with tarfile.open(target, "w:gz", compresslevel=6) as archive:
        log_dir = prod / "logs"
        if log_dir.is_dir():
            archive.add(log_dir, arcname="logs")
        if (prod / "queue/worker.log").is_file():
            archive.add(prod / "queue/worker.log", arcname="queue/worker.log")
        for jobs_file in sorted((prod / "queue").glob("jobs*.txt")):
            archive.add(jobs_file, arcname=f"queue/{jobs_file.name}")
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eval_rows: list[dict] = []
    per_set_rows: list[dict] = []
    epoch_rows: list[dict] = []
    config_rows: list[dict] = []
    collect_eval(eval_rows, per_set_rows)
    collect_epochs(epoch_rows)
    collect_configs(config_rows)
    write_csv(OUT / "metrics_by_seed.csv", eval_rows)
    write_csv(OUT / "per_set_test.csv", per_set_rows)
    write_csv(OUT / "per_epoch_train.csv", epoch_rows)
    with (OUT / "effective_configs.jsonl").open("w", encoding="utf-8") as handle:
        for row in config_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = summarize(eval_rows)
    write_csv(OUT / "summary_mean_std.csv", summary)
    archive10 = make_log_archive(P10, "10pct")
    archive1 = make_log_archive(P1, "1pct")
    completed = sum(1 for p in P10.glob("done_*") if not p.name.endswith("_42"))
    readme = f"""# 10% vs 1% Multi-Seed Analysis Bundle (2026-12-21)

This directory contains the compact experiment records used to analyze why
10% labeled data improves some datasets and slightly degrades others.

## Protocol

- Training budgets: 1% and 10% labeled.
- Seeds: `42, 2024, 2025, 2026`.
- Evaluation: test split, five standard variants; primary deployment variant is
  `dense_only`.
- Metrics: Dice/IoU at original resolution; HD95/ASD at 224x224.
- Completed 10% multi-seed jobs: {completed}/18.

## Files

- `metrics_by_seed.csv`: all available val/test metrics for every group, seed,
  budget, and evaluation variant.
- `per_set_test.csv`: per-dataset test metrics, including the five Polyp domains.
- `per_epoch_train.csv`: per-epoch validation curves (IoU/F1 stored as fractions).
- `effective_configs.jsonl`: effective training configuration for every run.
- `summary_mean_std.csv`: Mean±Std across available seeds on test.
- `training_logs_1pct.tar.gz` and `training_logs_10pct.tar.gz`: compressed raw
  training/eval logs, queue logs, and job lists. Raw logs remain at
  `{P1}/logs/` and `{P10}/logs/`.

## Reproduction paths

- 10% outputs: `{P10}`
- 1% reference: `{P1}`
- Evaluation summaries: `evals/<GROUP>_seed<SEED>_<split>/summary_w5f.json`
- Per-epoch metrics: `runs/<GROUP>_seed<SEED>/<GROUP>/metrics.csv`
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print("wrote", OUT)
    print("archive_10pct_bytes", archive10.stat().st_size)
    print("archive_1pct_bytes", archive1.stat().st_size)


if __name__ == "__main__":
    main()
