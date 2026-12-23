# Paper Tables

This directory contains paper-ready tables, CSV source data, and 1% multi-seed
boxplots for DuetSAM.

## Protocol

- 1% comparison and 1% ablations use the 1% labeled setting.
- Seeds: `42, 2024, 2025, 2026` (the extra ACDC seed `1337` is excluded from the
  aligned four-seed tables).
- DuetSAM uses the frozen evaluation variant `dense_only`.
- Values in comparison tables are `mean ± std` (sample std, n=4) in percent.
- Best mean per column is bold in the LaTeX tables.

## Files

- `table1_indomain_1pct.tex/.csv`: in-domain 1% comparison on ISIC, Kvasir,
  ClinicDB, and BUSI.
- `table2_ood_1pct.tex/.csv`: out-of-domain Polyp 1% comparison on ColonDB,
  CVC-300, and ETIS.
- `table3_acdc_1pct_10pct.tex/.csv`: ACDC RV/MYO/LV comparison at 1% and 10%.
  All 1% rows are four-seed mean ± std. DuetSAM 10% is four-seed mean ± std.
  Per-modality 10% baselines are unavailable because the existing baseline
  10% ACDC runs use merged ACDC labels; those cells are marked `--`.
- `table4_ablation_group1_1pct.tex/.csv`: prompt-backend ablation at 1%
  (CLIP-only, DINO-only, AlignCue-only).
- `table5_ablation_group2_1pct.tex/.csv`: component ablation at 1%
  (AlignCue-only, EchoTrain-only, DuetSAM).
- `all_tables.tex`: convenience `\input` wrapper for the five LaTeX tables.
- `all_tables_preview.pdf`: five-page landscape preview of all five tables.
- `boxplot_per_seed_1pct.csv`: per-dataset, per-method, per-seed test Dice/IoU
  on all 10 datasets for all 12 methods.
- `boxplot_mean_std_1pct.csv`: mean/std summary corresponding to the boxplots.
- `boxplots/boxplots_1pct_dice.{png,pdf}`: combined Dice boxplots for all
  datasets and methods.
- `boxplots/boxplots_1pct_iou.{png,pdf}`: combined IoU boxplots for all
  datasets and methods.

## Boxplot legend

- Box: interquartile range across four seeds; horizontal line: median.
- Black diamond: mean across four seeds.
- Black error bar: ±1 standard deviation.

## Method naming

- Main comparison tables use `DuetSAM (ours)` for the proposed method.
- Ablation table 1 new name: `AlignCue-only` replaces the old
  `No semi-supervised` wording.
- Ablation table 2 new names: `EchoTrain-only` = old `No prompt`,
  `AlignCue-only` = old `No semi-supervised`, `DuetSAM (ours)` = old `WeSAM`.

## Sources

- 1% baselines: `experiments/semi_supervised/benchmark/results_v3_1pct_20261109/runs/`
- DuetSAM 1%: `experiments/semi_supervised/benchmark/duetsam_v2_frozen_1pct_20261214/evals/`
- DuetSAM 10%: `experiments/semi_supervised/benchmark/duetsam_v2_frozen_10pct_20261215/evals/`
- 1% ablation values: `paper/comparison_examples_8/paper_ready/tables/ablation_group{1,2}_1pct.tex`

## Regenerate

```bash
cd /datanas01/nas01/Student-home/2024U/YBC/DuetSAM
python paper/scripts/build_paper_tables.py
```

The tables require LaTeX packages `booktabs`, `multirow`, and `graphicx`.
