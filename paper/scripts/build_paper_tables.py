#!/usr/bin/env python3
"""Build paper-ready comparison/ablation tables and 1% multi-seed boxplots.

Sources
  - 1% baselines: results_v3_1pct_20261109/runs/<method>/<group>_1pct/seed*/eval_attempt_1/summary.json
  - DuetSAM 1% / 10%: duetsam_v2_frozen_{1,10}pct_*/evals/<group>_seed*_test/summary_w5f.json
  - 1% ablations: existing paper_ready ablation_group{1,2}_1pct.tex provenance tables

Outputs go to DuetSAM/paper/tables/.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DUE = ROOT / "DuetSAM"
BENCH = ROOT / "experiments/semi_supervised/benchmark"
BASE1 = BENCH / "results_v3_1pct_20261109/runs"
P1 = BENCH / "duetsam_v2_frozen_1pct_20261214"
P10 = BENCH / "duetsam_v2_frozen_10pct_20261215"
OLD_TEX = DUE / "paper/comparison_examples_8/paper_ready/tables"
OUT = DUE / "paper/tables"
FIG = OUT / "boxplots"

SEEDS = (42, 2024, 2025, 2026)
OURS = "DuetSAM (ours)"
BASELINES = [
    ("CPC-SAM", "cpc"),
    ("CPAC-SAM", "cpac"),
    ("H-SAM", "hsam"),
    ("SAMed", "samed"),
    ("KnowSAM", "knowsam"),
    ("SynFoC", "synfoc"),
    ("BCP", "bcp"),
    ("MC-Net", "mcnet"),
    ("UA-MT", "ua_mt"),
    ("URPC", "urpc"),
    ("DTC", "dtc"),
]
METHOD_ORDER = [OURS] + [m for m, _ in BASELINES]
POLYP_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]
DISPLAY = {
    "ISIC": "ISIC",
    "Kvasir": "Kvasir",
    "CVC-ClinicDB": "ClinicDB",
    "CVC-ColonDB": "ColonDB",
    "CVC-300": "CVC-300",
    "ETIS-LaribPolypDB": "ETIS",
    "BUSI": "BUSI",
    "ACDC-RV": "RV",
    "ACDC-MYO": "MYO",
    "ACDC-LV": "LV",
}
ALL_DATASETS = [
    "ISIC", "Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300",
    "ETIS-LaribPolypDB", "BUSI", "ACDC-RV", "ACDC-MYO", "ACDC-LV",
]
IN_DOMAIN = ["ISIC", "Kvasir", "CVC-ClinicDB", "BUSI"]
OUT_DOMAIN = ["CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]
ACDC = ["ACDC-RV", "ACDC-MYO", "ACDC-LV"]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def stats(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def collect_baseline_1pct() -> dict[tuple[str, str, int], tuple[float, float]]:
    data: dict[tuple[str, str, int], tuple[float, float]] = {}
    for display, dirname in BASELINES:
        for group in ["ISIC", "Polyp", "BUSI"] + ACDC:
            for seed in SEEDS:
                path = BASE1 / dirname / f"{group}_1pct" / f"seed{seed}" / "eval_attempt_1" / "summary.json"
                payload = load_json(path)
                if not payload:
                    raise FileNotFoundError(path)
                for row in payload["summary"]:
                    dataset = row["dataset"]
                    if group == "ISIC" and dataset == "ISIC2018":
                        dataset = "ISIC"
                    data[(display, dataset, seed)] = (row["dice"] * 100.0, row["iou"] * 100.0)
    return data


def collect_duetsam(prod: Path) -> dict[tuple[str, int], tuple[float, float]]:
    data: dict[tuple[str, int], tuple[float, float]] = {}
    for group in ["ISIC", "Polyp", "BUSI"] + ACDC:
        for seed in SEEDS:
            path = prod / "evals" / f"{group}_seed{seed}_test" / "summary_w5f.json"
            payload = load_json(path)
            if not payload:
                raise FileNotFoundError(path)
            variant = payload["variants"]["dense_only"]
            if group == "Polyp":
                for dataset in POLYP_SETS:
                    row = variant["per_set"][dataset]
                    data[(dataset, seed)] = (row["dice"], row["iou"])
            else:
                dataset = "ISIC" if group == "ISIC" else group
                data[(dataset, seed)] = (variant["macro_dice"], variant["macro_iou"])
    return data


def build_stats(
    baseline: dict[tuple[str, str, int], tuple[float, float]],
    ours: dict[tuple[str, int], tuple[float, float]],
) -> dict[tuple[str, str], tuple[float, float, float, float, int]]:
    result = {}
    for dataset in ALL_DATASETS:
        for method in METHOD_ORDER:
            vals = []
            for seed in SEEDS:
                pair = ours.get((dataset, seed)) if method == OURS else baseline.get((method, dataset, seed))
                if pair is not None:
                    vals.append(pair)
            if len(vals) != len(SEEDS):
                raise ValueError(f"incomplete 1% data: {dataset} {method}: {len(vals)} seeds")
            dice_mean, dice_std = stats([v[0] for v in vals])
            iou_mean, iou_std = stats([v[1] for v in vals])
            result[(dataset, method)] = (dice_mean, dice_std, iou_mean, iou_std, len(vals))
    return result


def fmt_num(value: float) -> str:
    return f"{value:.2f}"


def latex_cell(mean: float, std: float, best: bool) -> str:
    text = f"{mean:.2f} $\\pm$ {std:.2f}"
    return f"\\textbf{{{text}}}" if best else text


def table_tex(
    datasets: list[str],
    stats: dict[tuple[str, str], tuple[float, float, float, float, int]],
    caption: str,
    label: str,
) -> str:
    best = {}
    for dataset in datasets:
        for metric_index, metric in ((0, "dice"), (2, "iou")):
            values = [stats[(dataset, method)][metric_index] for method in METHOD_ORDER]
            best[(dataset, metric)] = max(values)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + " cc" * len(datasets) + "}",
        r"\toprule",
        r"\multirow{2}{*}{Method} & " + " & ".join(
            r"\multicolumn{2}{c}{" + DISPLAY[d] + "}" for d in datasets
        ) + r" \\",
        r"\cmidrule(lr){2-3}" if len(datasets) >= 1 else "",
    ]
    if len(datasets) > 1:
        for idx in range(1, len(datasets)):
            start = 2 + 2 * idx
            lines.append(f"\\cmidrule(lr){{{start}-{start + 1}}}")
    lines.append(" & " + " & ".join("Dice & IoU" for _ in datasets) + r" \\")
    lines.append(r"\midrule")
    for method in METHOD_ORDER:
        cells = []
        for dataset in datasets:
            d_mean, d_std, i_mean, i_std, _ = stats[(dataset, method)]
            cells.append(latex_cell(d_mean, d_std, abs(d_mean - best[(dataset, "dice")]) < 1e-9))
            cells.append(latex_cell(i_mean, i_std, abs(i_mean - best[(dataset, "iou")]) < 1e-9))
        lines.append(method + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    return "\n".join(line for line in lines if line != "") + "\n"


def stats_rows(
    datasets: list[str],
    stats: dict[tuple[str, str], tuple[float, float, float, float, int]],
) -> list[dict]:
    rows = []
    for method in METHOD_ORDER:
        for dataset in datasets:
            d_mean, d_std, i_mean, i_std, n = stats[(dataset, method)]
            rows.append({
                "dataset": dataset,
                "method": method,
                "n_seeds": n,
                "dice_mean": round(d_mean, 4),
                "dice_std": round(d_std, 4),
                "iou_mean": round(i_mean, 4),
                "iou_std": round(i_std, 4),
            })
    return rows


def collect_duetsam_10pct() -> dict[tuple[str, int], tuple[float, float]]:
    data = {}
    for group in ACDC:
        for seed in SEEDS:
            path = P10 / "evals" / f"{group}_seed{seed}_test" / "summary_w5f.json"
            payload = load_json(path)
            if not payload:
                raise FileNotFoundError(path)
            variant = payload["variants"]["dense_only"]
            data[(group, seed)] = (variant["macro_dice"], variant["macro_iou"])
    return data


def build_acdc_table(
    stats1: dict[tuple[str, str], tuple[float, float, float, float, int]],
    ours10: dict[tuple[str, int], tuple[float, float]],
) -> tuple[str, list[dict]]:
    stats10 = {}
    for dataset in ACDC:
        vals = [ours10[(dataset, seed)] for seed in SEEDS]
        dm, ds = stats([v[0] for v in vals])
        im, is_ = stats([v[1] for v in vals])
        stats10[(dataset, OURS)] = (dm, ds, im, is_, len(vals))
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{ACDC per-modality comparison under 1\% and 10\% labeled settings. 1\% results are mean $\pm$ std over four seeds for all methods. 10\% results are four-seed mean $\pm$ std for DuetSAM; per-modality 10\% baselines are unavailable because existing baseline 10\% runs used merged ACDC labels (marked --). Dice/IoU are in \%. Best available values are in bold.}",
        r"\label{tab:comparison-acdc-1pct-10pct}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + " cc" * 6 + "}",
        r"\toprule",
        r"\multirow{3}{*}{Method} & \multicolumn{6}{c}{1\% labeled} & \multicolumn{6}{c}{10\% labeled} \\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
        r" & " + " & ".join(r"\multicolumn{2}{c}{" + DISPLAY[d] + "}" for d in ACDC)
        + " & " + " & ".join(r"\multicolumn{2}{c}{" + DISPLAY[d] + "}" for d in ACDC) + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
        r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
        " & " + " & ".join("Dice & IoU" for _ in range(6)) + r" \\",
        r"\midrule",
    ]
    best1_d = {d: max(stats1[(d, m)][0] for m in METHOD_ORDER) for d in ACDC}
    best1_i = {d: max(stats1[(d, m)][2] for m in METHOD_ORDER) for d in ACDC}
    for method in METHOD_ORDER:
        cells = []
        for dataset in ACDC:
            dm, ds, im, is_, _ = stats1[(dataset, method)]
            cells.append(latex_cell(dm, ds, abs(dm - best1_d[dataset]) < 1e-9))
            cells.append(latex_cell(im, is_, abs(im - best1_i[dataset]) < 1e-9))
        if method == OURS:
            for dataset in ACDC:
                dm, ds, im, is_, _ = stats10[(dataset, method)]
                cells.append(latex_cell(dm, ds, True))
                cells.append(latex_cell(im, is_, True))
        else:
            cells.extend(["--"] * 6)
        lines.append(method + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    rows = []
    for method in METHOD_ORDER:
        for dataset in ACDC:
            row = {"budget": "1pct", "dataset": dataset, "method": method}
            dm, ds, im, is_, n = stats1[(dataset, method)]
            row.update({"n_seeds": n, "dice_mean": round(dm, 4), "dice_std": round(ds, 4),
                        "iou_mean": round(im, 4), "iou_std": round(is_, 4)})
            rows.append(row)
            if method == OURS:
                dm, ds, im, is_, n = stats10[(dataset, method)]
                rows.append({"budget": "10pct", "dataset": dataset, "method": method,
                             "n_seeds": n, "dice_mean": round(dm, 4), "dice_std": round(ds, 4),
                             "iou_mean": round(im, 4), "iou_std": round(is_, 4)})
            else:
                rows.append({"budget": "10pct", "dataset": dataset, "method": method,
                             "n_seeds": 0, "dice_mean": "", "dice_std": "",
                             "iou_mean": "", "iou_std": ""})
    return "\n".join(lines) + "\n", rows


def clean_tex_cell(text: str) -> str:
    text = text.replace(r"\textbf{", "").replace("}", "")
    return text.strip()


def parse_ablation_tex(path: Path) -> list[dict]:
    rows = []
    current_dataset = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or r"\\" not in line:
            continue
        line = line.split(r"\\")[0].strip()
        parts = [p.strip() for p in line.split("&")]
        if len(parts) != 4:
            continue
        method = clean_tex_cell(parts[0])
        if method in {"Methods"} or not method:
            continue
        raw_dataset = parts[1]
        if "rotatebox" in raw_dataset:
            match = re.search(r"\\rotatebox\{90\}\{([^}]+)\}", raw_dataset)
            current_dataset = match.group(1) if match else current_dataset
        elif raw_dataset and "Dataset" not in raw_dataset and "labeled" not in raw_dataset:
            current_dataset = clean_tex_cell(raw_dataset)
        if current_dataset is None:
            continue
        dice = float(clean_tex_cell(parts[2]))
        iou = float(clean_tex_cell(parts[3]))
        rows.append({"dataset": current_dataset, "method": method, "dice": dice, "iou": iou})
    return rows


def ablation_table(
    rows: list[dict],
    title: str,
    caption: str,
    label: str,
) -> str:
    datasets = []
    for row in rows:
        if row["dataset"] not in datasets:
            datasets.append(row["dataset"])
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    values = {(r["dataset"], r["method"]): (r["dice"], r["iou"]) for r in rows}
    best_d = {d: max(values[(d, m)][0] for m in methods) for d in datasets}
    best_i = {d: max(values[(d, m)][1] for m in methods) for d in datasets}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"\multirow{2}{*}{Methods} & \multirow{2}{*}{Dataset} & \multicolumn{2}{c}{1\% labeled} \\",
        r" &  & Dice(\%) & IoU(\%) \\",
        r"\midrule",
    ]
    data_datasets = [d for d in datasets if not d.startswith("Mean")]
    mean_datasets = [d for d in datasets if d.startswith("Mean")]
    for d_idx, dataset in enumerate(data_datasets):
        for m_idx, method in enumerate(methods):
            dice, iou = values[(dataset, method)]
            if m_idx == 0:
                ds_cell = r"\multirow{" + str(len(methods)) + r"}{*}{\rotatebox{90}{" + dataset + "}}"
            else:
                ds_cell = ""
            d_cell = f"{dice:.2f}"
            i_cell = f"{iou:.2f}"
            if abs(dice - best_d[dataset]) < 1e-9:
                d_cell = r"\textbf{" + d_cell + "}"
            if abs(iou - best_i[dataset]) < 1e-9:
                i_cell = r"\textbf{" + i_cell + "}"
            lines.append(f"{method} & {ds_cell} & {d_cell} & {i_cell} \\\\")
        lines.append(r"\midrule")
    for dataset in mean_datasets:
        for method in methods:
            dice, iou = values[(dataset, method)]
            d_cell = f"{dice:.2f}"
            i_cell = f"{iou:.2f}"
            if abs(dice - best_d[dataset]) < 1e-9:
                d_cell = r"\textbf{" + d_cell + "}"
            if abs(iou - best_i[dataset]) < 1e-9:
                i_cell = r"\textbf{" + i_cell + "}"
            lines.append(f"{method} & {dataset} & {d_cell} & {i_cell} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def write_boxplots(
    all_rows: list[dict],
) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.tab20(np.linspace(0, 1, len(METHOD_ORDER)))
    method_color = {m: colors[i] for i, m in enumerate(METHOD_ORDER)}
    method_color[OURS] = "#d62728"

    def make_figure(metric: str, out_png: Path, out_pdf: Path) -> None:
        fig, axes = plt.subplots(5, 2, figsize=(20, 26), constrained_layout=True)
        axes = axes.ravel()
        for ax, dataset in zip(axes, ALL_DATASETS):
            series = []
            for method in METHOD_ORDER:
                vals = [r[metric] for r in all_rows if r["dataset"] == dataset and r["method"] == method]
                if len(vals) != len(SEEDS):
                    raise ValueError(f"boxplot incomplete: {dataset} {method}")
                series.append(vals)
            bp = ax.boxplot(
                series,
                patch_artist=True,
                widths=0.65,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.2},
                whiskerprops={"color": "#555555"},
                capprops={"color": "#555555"},
            )
            for patch, method in zip(bp["boxes"], METHOD_ORDER):
                patch.set_facecolor(method_color[method])
                patch.set_alpha(0.65)
                patch.set_edgecolor("#333333")
            means = [statistics.mean(v) for v in series]
            stds = [statistics.stdev(v) for v in series]
            x = np.arange(1, len(METHOD_ORDER) + 1)
            ax.errorbar(
                x, means, yerr=stds, fmt="D", color="#111111", markersize=4,
                ecolor="#111111", elinewidth=1.0, capsize=2.5, zorder=5,
            )
            ax.set_title(DISPLAY.get(dataset, dataset), fontsize=13, fontweight="bold")
            ax.set_ylabel(f"{metric.capitalize()} (%)", fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels(METHOD_ORDER, rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", linestyle=":", alpha=0.45)
        fig.suptitle(
            f"1% labeled setting: per-seed test {metric.capitalize()} across all methods "
            "(box=IQR, black diamond/error bar=mean±std)",
            fontsize=16,
        )
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)

    make_figure("dice", FIG / "boxplots_1pct_dice.png", FIG / "boxplots_1pct_dice.pdf")
    make_figure("iou", FIG / "boxplots_1pct_iou.png", FIG / "boxplots_1pct_iou.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = collect_baseline_1pct()
    ours1 = collect_duetsam(P1)
    stats1 = build_stats(baseline, ours1)

    t1 = table_tex(
        IN_DOMAIN,
        stats1,
        "In-domain comparison under the 1\\% labeled setting. Results are mean $\\pm$ std over four seeds. Dice and IoU are reported in \\%; the best mean per column is in bold.",
        "tab:comparison-indomain-1pct",
    )
    (OUT / "table1_indomain_1pct.tex").write_text(t1, encoding="utf-8")
    write_csv(OUT / "table1_indomain_1pct.csv", stats_rows(IN_DOMAIN, stats1))

    t2 = table_tex(
        OUT_DOMAIN,
        stats1,
        "Out-of-domain Polyp comparison under the 1\\% labeled setting. Results are mean $\\pm$ std over four seeds. Dice and IoU are reported in \\%; the best mean per column is in bold.",
        "tab:comparison-ood-1pct",
    )
    (OUT / "table2_ood_1pct.tex").write_text(t2, encoding="utf-8")
    write_csv(OUT / "table2_ood_1pct.csv", stats_rows(OUT_DOMAIN, stats1))

    ours10 = collect_duetsam_10pct()
    t3, rows3 = build_acdc_table(stats1, ours10)
    (OUT / "table3_acdc_1pct_10pct.tex").write_text(t3, encoding="utf-8")
    write_csv(OUT / "table3_acdc_1pct_10pct.csv", rows3)

    rows4 = parse_ablation_tex(OLD_TEX / "ablation_group1_1pct.tex")
    t4 = ablation_table(
        rows4,
        "group1",
        "Ablation results for group 1 under the 1\\% labeled setting. All prompt backends are evaluated with a frozen SAM2 without semi-supervised training; AlignCue-only is the new name of the previous No-semi-supervised row.",
        "tab:ablation-group1-1pct",
    )
    (OUT / "table4_ablation_group1_1pct.tex").write_text(t4, encoding="utf-8")
    write_csv(OUT / "table4_ablation_group1_1pct.csv", rows4)

    rows5 = parse_ablation_tex(OLD_TEX / "ablation_group2_1pct.tex")
    t5 = ablation_table(
        rows5,
        "group2",
        "Ablation results for group 2 under the 1\\% labeled setting. AlignCue-only and EchoTrain-only isolate the two components; DuetSAM (ours) combines them. New-name mapping: No prompt -> EchoTrain-only, No semi-supervised -> AlignCue-only, WeSAM -> DuetSAM (ours).",
        "tab:ablation-group2-1pct",
    )
    (OUT / "table5_ablation_group2_1pct.tex").write_text(t5, encoding="utf-8")
    write_csv(OUT / "table5_ablation_group2_1pct.csv", rows5)

    per_seed = []
    for dataset in ALL_DATASETS:
        for method in METHOD_ORDER:
            for seed in SEEDS:
                if method == OURS:
                    d, i = ours1[(dataset, seed)]
                else:
                    d, i = baseline[(method, dataset, seed)]
                per_seed.append({"dataset": dataset, "method": method, "seed": seed,
                                 "dice": round(d, 4), "iou": round(i, 4)})
    write_csv(OUT / "boxplot_per_seed_1pct.csv", per_seed)
    write_boxplots(per_seed)

    mean_std_rows = []
    for dataset in ALL_DATASETS:
        for method in METHOD_ORDER:
            dm, ds, im, is_, n = stats1[(dataset, method)]
            mean_std_rows.append({"dataset": dataset, "method": method, "n_seeds": n,
                                  "dice_mean": round(dm, 4), "dice_std": round(ds, 4),
                                  "iou_mean": round(im, 4), "iou_std": round(is_, 4)})
    write_csv(OUT / "boxplot_mean_std_1pct.csv", mean_std_rows)

    (OUT / "all_tables.tex").write_text(
        "% Paper-ready tables. Requires booktabs, multirow, graphicx.\n"
        "\\input{table1_indomain_1pct}\n"
        "\\input{table2_ood_1pct}\n"
        "\\input{table3_acdc_1pct_10pct}\n"
        "\\input{table4_ablation_group1_1pct}\n"
        "\\input{table5_ablation_group2_1pct}\n",
        encoding="utf-8",
    )
    print("wrote", OUT)
    print("boxplots", FIG)


if __name__ == "__main__":
    main()
