# 10% vs 1% Multi-Seed Analysis Bundle (2026-12-21)

This directory contains the compact experiment records used to analyze why
10% labeled data improves some datasets and slightly degrades others.

## Protocol

- Training budgets: 1% and 10% labeled.
- Seeds: `42, 2024, 2025, 2026`.
- Evaluation: test split, five standard variants; primary deployment variant is
  `dense_only`.
- Metrics: Dice/IoU at original resolution; HD95/ASD at 224x224.
- Completed 10% multi-seed jobs: 18/18.

## Files

- `metrics_by_seed.csv`: all available val/test metrics for every group, seed,
  budget, and evaluation variant.
- `per_set_test.csv`: per-dataset test metrics, including the five Polyp domains.
- `per_epoch_train.csv`: per-epoch validation curves (IoU/F1 stored as fractions).
- `effective_configs.jsonl`: effective training configuration for every run.
- `summary_mean_std.csv`: Mean±Std across available seeds on test.
- `training_logs_1pct.tar.gz` and `training_logs_10pct.tar.gz`: compressed raw
  training/eval logs, queue logs, and job lists. Raw logs remain at
  `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/duetsam_v2_frozen_1pct_20261214/logs/` and `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/logs/`.

## Reproduction paths

- 10% outputs: `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215`
- 1% reference: `/datanas01/nas01/Student-home/2024U/YBC/experiments/semi_supervised/benchmark/duetsam_v2_frozen_1pct_20261214`
- Evaluation summaries: `evals/<GROUP>_seed<SEED>_<split>/summary_w5f.json`
- Per-epoch metrics: `runs/<GROUP>_seed<SEED>/<GROUP>/metrics.csv`
