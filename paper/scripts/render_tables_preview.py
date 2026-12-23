#!/usr/bin/env python3
"""Render the five paper tables into a landscape preview PDF."""
from __future__ import annotations

import csv
import statistics
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
OUT = TABLES / "all_tables_preview.pdf"

PAGE = (16, 10)
X0, X1 = 0.025, 0.975
DISPLAY_LABELS = {
    "ISIC": "ISIC",
    "Kvasir": "Kvasir",
    "CVC-ClinicDB": "ClinicDB",
    "CVC-ColonDB": "ColonDB",
    "CVC-300": "CVC-300",
    "ETIS-LaribPolypDB": "ETIS",
    "BUSI": "BUSI",
}


def load_csv(name: str) -> list[dict]:
    with (TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt_cell(mean, std) -> str:
    return f"{float(mean):.2f} ± {float(std):.2f}"


def draw_text(ax, x, y, text, size=8, weight="normal", rotation=0, color="black"):
    ax.text(x, y, text, ha="center", va="center", fontsize=size,
            fontweight=weight, rotation=rotation, color=color,
            family="DejaVu Sans")


def draw_line(ax, xa, xb, y, lw=0.8):
    ax.plot([xa, xb], [y, y], color="black", linewidth=lw, solid_capstyle="butt")


def col_edges(rel_widths):
    total = sum(rel_widths)
    edges = [X0]
    for w in rel_widths:
        edges.append(edges[-1] + (X1 - X0) * w / total)
    return edges


def page_frame():
    fig = plt.figure(figsize=PAGE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def caption(ax, title: str, text: str):
    draw_text(ax, 0.5, 0.965, title, size=12, weight="bold")
    wrapped = textwrap.fill(text, width=185)
    draw_text(ax, 0.5, 0.935 if "\n" not in wrapped else 0.925, wrapped, size=9)
    if "\n" in wrapped:
        # matplotlib handles newlines; keep slightly smaller multi-line caption
        pass


def render_grid_table(
    pdf,
    title: str,
    caption_text: str,
    datasets: list[str],
    methods: list[str],
    values: dict[tuple[str, str], str],
    best: set[tuple[str, str]],
    method_size=8.0,
):
    fig, ax = page_frame()
    caption(ax, title, caption_text)
    n_cols = 1 + 2 * len(datasets)
    widths = [0.16] + [0.84 / (2 * len(datasets))] * (2 * len(datasets))
    edges = col_edges(widths)
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(n_cols)]
    y_top = 0.89
    hh = 0.043
    header_bottom = y_top - 2 * hh
    n_rows = len(methods)
    row_h = min(0.056, (header_bottom - 0.06) / n_rows)
    table_bottom = header_bottom - n_rows * row_h
    # top and header rules
    draw_line(ax, X0, X1, y_top, 1.0)
    y_h0 = y_top - hh / 2
    y_h1 = y_top - 1.5 * hh
    draw_text(ax, centers[0], (y_top + header_bottom) / 2, "Method", size=method_size + 0.5, weight="bold")
    for j, ds in enumerate(datasets):
        c0 = centers[1 + 2 * j]
        c1 = centers[2 + 2 * j]
        draw_text(ax, (c0 + c1) / 2, y_h0, DISPLAY_LABELS.get(ds, ds), size=method_size + 0.5, weight="bold")
        # partial rule under dataset name
        draw_line(ax, edges[1 + 2 * j] + 0.004, edges[3 + 2 * j] - 0.004, y_top - hh, 0.6)
        draw_text(ax, c0, y_h1, "Dice", size=method_size)
        draw_text(ax, c1, y_h1, "IoU", size=method_size)
    draw_line(ax, X0, X1, header_bottom, 0.8)
    for i, method in enumerate(methods):
        y = header_bottom - (i + 0.5) * row_h
        draw_text(ax, centers[0], y, method, size=method_size, weight="bold" if method.startswith("DuetSAM") else "normal")
        for j, ds in enumerate(datasets):
            for k, metric in enumerate(("dice", "iou")):
                key = (method, f"{ds}:{metric}")
                text = values.get(key, "--")
                weight = "bold" if key in best else "normal"
                draw_text(ax, centers[1 + 2 * j + k], y, text, size=method_size, weight=weight)
    draw_line(ax, X0, X1, table_bottom, 1.0)
    draw_text(ax, 0.5, 0.025, f"{pdf.get_pagecount() + 1}", size=8, color="#555555")
    pdf.savefig(fig)
    plt.close(fig)


def render_acdc_table(pdf, rows: list[dict]):
    caption_text = (
        "ACDC per-modality comparison under 1% and 10% labeled settings. 1% results are mean ± std over four seeds "
        "for all methods. 10% results are four-seed mean ± std for DuetSAM; per-modality 10% baselines are unavailable "
        "because existing baseline 10% ACDC runs used merged ACDC labels (marked --). Dice/IoU are in %."
    )
    fig, ax = page_frame()
    caption(ax, "Table 3. ACDC RV/MYO/LV comparison at 1% and 10%", caption_text)
    datasets = ["ACDC-RV", "ACDC-MYO", "ACDC-LV"]
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    data = {}
    best = set()
    for r in rows:
        budget = r["budget"]
        m = r["method"]
        ds = r["dataset"]
        if r["dice_mean"] == "":
            continue
        data[(budget, m, ds, "dice")] = fmt_cell(r["dice_mean"], r["dice_std"])
        data[(budget, m, ds, "iou")] = fmt_cell(r["iou_mean"], r["iou_std"])
    # bold best 1% means and DuetSAM 10%
    for ds in datasets:
        for metric in ("dice", "iou"):
            vals = [(m, float(float(next(r[f"{metric}_mean"] for r in rows
                                         if r["budget"] == "1pct" and r["method"] == m and r["dataset"] == ds)))) for m in methods]
            mx = max(v for _, v in vals)
            for m, v in vals:
                if abs(v - mx) < 1e-12:
                    best.add(("1pct", m, ds, metric))
            for m in methods:
                if data.get(("10pct", m, ds, metric)) is not None:
                    best.add(("10pct", m, ds, metric))
    widths = [0.145] + [0.855 / 12] * 12
    edges = col_edges(widths)
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(13)]
    y_top = 0.885
    row_hh = 0.038
    header_bottom = y_top - 3 * row_hh
    n_rows = len(methods)
    row_h = min(0.050, (header_bottom - 0.06) / n_rows)
    bottom = header_bottom - n_rows * row_h
    draw_line(ax, X0, X1, y_top, 1.0)
    # method spans 3 header rows
    draw_text(ax, centers[0], (y_top + header_bottom) / 2, "Method", size=8, weight="bold")
    # 1% and 10% group headers
    draw_text(ax, (edges[1] + edges[7]) / 2, y_top - 0.5 * row_hh, "1% labeled", size=8, weight="bold")
    draw_text(ax, (edges[7] + edges[13]) / 2, y_top - 0.5 * row_hh, "10% labeled", size=8, weight="bold")
    draw_line(ax, edges[1] + 0.003, edges[7] - 0.003, y_top - row_hh, 0.6)
    draw_line(ax, edges[7] + 0.003, edges[13] - 0.003, y_top - row_hh, 0.6)
    # modality headers
    for idx, ds in enumerate(datasets):
        for offset, label in ((0, "1%"), (6, "10%")):
            c0 = centers[1 + offset + 2 * idx]
            c1 = centers[2 + offset + 2 * idx]
            draw_text(ax, (c0 + c1) / 2, y_top - 1.5 * row_hh, ds.replace("ACDC-", ""), size=7.5, weight="bold")
            draw_line(ax, edges[1 + offset + 2 * idx] + 0.003, edges[3 + offset + 2 * idx] - 0.003,
                      y_top - 2 * row_hh, 0.6)
            draw_text(ax, c0, y_top - 2.5 * row_hh, "Dice", size=7)
            draw_text(ax, c1, y_top - 2.5 * row_hh, "IoU", size=7)
    draw_line(ax, X0, X1, header_bottom, 0.8)
    for i, m in enumerate(methods):
        y = header_bottom - (i + 0.5) * row_h
        draw_text(ax, centers[0], y, m, size=7.2, weight="bold" if m.startswith("DuetSAM") else "normal")
        for bidx, (budget, offset) in enumerate((("1pct", 0), ("10pct", 6))):
            for d_idx, ds in enumerate(datasets):
                for k, metric in enumerate(("dice", "iou")):
                    text = data.get((budget, m, ds, metric), "--")
                    weight = "bold" if (budget, m, ds, metric) in best else "normal"
                    draw_text(ax, centers[1 + offset + 2 * d_idx + k], y, text, size=6.7, weight=weight)
    draw_line(ax, X0, X1, bottom, 1.0)
    draw_text(ax, 0.5, 0.025, "3", size=8, color="#555555")
    pdf.savefig(fig)
    plt.close(fig)


def render_ablation_table(pdf, rows: list[dict], page_no: int, title: str, caption_text: str):
    fig, ax = page_frame()
    caption(ax, title, caption_text)
    datasets = []
    methods = []
    for r in rows:
        if r["dataset"] not in datasets:
            datasets.append(r["dataset"])
        if r["method"] not in methods:
            methods.append(r["method"])
    values = {(r["dataset"], r["method"]): (float(r["dice"]), float(r["iou"])) for r in rows}
    best = set()
    for ds in datasets:
        for idx, metric in enumerate(("dice", "iou")):
            mx = max(values[(ds, m)][idx] for m in methods)
            for m in methods:
                if abs(values[(ds, m)][idx] - mx) < 1e-12:
                    best.add((ds, m, metric))
    widths = [0.33, 0.19, 0.24, 0.24]
    edges = col_edges(widths)
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(4)]
    y_top = 0.89
    hh = 0.043
    header_bottom = y_top - 2 * hh
    data_datasets = [d for d in datasets if not d.startswith("Mean")]
    mean_datasets = [d for d in datasets if d.startswith("Mean")]
    n_rows = len(data_datasets) * len(methods) + len(mean_datasets) * len(methods)
    row_h = min(0.038, (header_bottom - 0.06) / n_rows)
    bottom = header_bottom - n_rows * row_h
    draw_line(ax, X0, X1, y_top, 1.0)
    draw_text(ax, centers[0], (y_top + header_bottom) / 2, "Methods", size=9, weight="bold")
    draw_text(ax, centers[1], (y_top + header_bottom) / 2, "Dataset", size=9, weight="bold")
    draw_text(ax, (centers[2] + centers[3]) / 2, y_top - 0.5 * hh, "1% labeled", size=9, weight="bold")
    draw_line(ax, edges[2] + 0.004, edges[4] - 0.004, y_top - hh, 0.6)
    draw_text(ax, centers[2], y_top - 1.5 * hh, "Dice(%)", size=8.5)
    draw_text(ax, centers[3], y_top - 1.5 * hh, "IoU(%)", size=8.5)
    draw_line(ax, X0, X1, header_bottom, 0.8)
    row_idx = 0
    for ds in data_datasets:
        group_y_top = header_bottom - row_idx * row_h
        group_y_bottom = group_y_top - len(methods) * row_h
        # rotated dataset label spanning group
        draw_text(ax, centers[1], (group_y_top + group_y_bottom) / 2, ds, size=8.5, rotation=90)
        for m_idx, m in enumerate(methods):
            y = header_bottom - (row_idx + 0.5) * row_h
            draw_text(ax, centers[0], y, m, size=8.8,
                      weight="bold" if m == "DuetSAM (ours)" else "normal")
            for k, metric in enumerate(("dice", "iou")):
                val = values[(ds, m)][k]
                draw_text(ax, centers[2 + k], y, f"{val:.2f}", size=8.8,
                          weight="bold" if (ds, m, metric) in best else "normal")
            row_idx += 1
        if ds != data_datasets[-1]:
            draw_line(ax, X0, X1, header_bottom - row_idx * row_h, 0.5)
    for ds in mean_datasets:
        for m in methods:
            y = header_bottom - (row_idx + 0.5) * row_h
            draw_text(ax, centers[0], y, m, size=8.8,
                      weight="bold" if m == "DuetSAM (ours)" else "normal")
            draw_text(ax, centers[1], y, ds, size=8.8)
            for k, metric in enumerate(("dice", "iou")):
                val = values[(ds, m)][k]
                draw_text(ax, centers[2 + k], y, f"{val:.2f}", size=8.8,
                          weight="bold" if (ds, m, metric) in best else "normal")
            row_idx += 1
    draw_line(ax, X0, X1, bottom, 1.0)
    draw_text(ax, 0.5, 0.025, str(page_no), size=8, color="#555555")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    with PdfPages(OUT) as pdf:
        # Table 1
        rows1 = load_csv("table1_indomain_1pct.csv")
        datasets1 = list(dict.fromkeys(r["dataset"] for r in rows1))
        methods1 = list(dict.fromkeys(r["method"] for r in rows1))
        vals1, best1 = {}, set()
        for ds in datasets1:
            for metric in ("dice", "iou"):
                subset = [(r["method"], float(r[f"{metric}_mean"])) for r in rows1 if r["dataset"] == ds]
                mx = max(v for _, v in subset)
                for m, v in subset:
                    if abs(v - mx) < 1e-12:
                        best1.add((m, f"{ds}:{metric}"))
        for r in rows1:
            m, ds = r["method"], r["dataset"]
            vals1[(m, f"{ds}:dice")] = fmt_cell(r["dice_mean"], r["dice_std"])
            vals1[(m, f"{ds}:iou")] = fmt_cell(r["iou_mean"], r["iou_std"])
        render_grid_table(
            pdf, "Table 1. In-domain comparison at 1% labeled",
            "In-domain comparison under the 1% labeled setting. Results are mean ± std over four seeds. Dice and IoU are reported in %; the best mean per column is in bold.",
            datasets1,
            methods1, vals1, best1,
        )
        # Table 2
        rows2 = load_csv("table2_ood_1pct.csv")
        datasets2 = list(dict.fromkeys(r["dataset"] for r in rows2))
        methods2 = list(dict.fromkeys(r["method"] for r in rows2))
        vals2, best2 = {}, set()
        for ds in datasets2:
            for metric in ("dice", "iou"):
                subset = [(r["method"], float(r[f"{metric}_mean"])) for r in rows2 if r["dataset"] == ds]
                mx = max(v for _, v in subset)
                for m, v in subset:
                    if abs(v - mx) < 1e-12:
                        best2.add((m, f"{ds}:{metric}"))
        for r in rows2:
            m, ds = r["method"], r["dataset"]
            vals2[(m, f"{ds}:dice")] = fmt_cell(r["dice_mean"], r["dice_std"])
            vals2[(m, f"{ds}:iou")] = fmt_cell(r["iou_mean"], r["iou_std"])
        render_grid_table(
            pdf, "Table 2. Out-of-domain Polyp comparison at 1% labeled",
            "Out-of-domain Polyp comparison under the 1% labeled setting. Results are mean ± std over four seeds. Dice and IoU are reported in %; the best mean per column is in bold.",
            datasets2,
            methods2, vals2, best2,
        )
        # Table 3
        rows3 = load_csv("table3_acdc_1pct_10pct.csv")
        render_acdc_table(pdf, rows3)
        # Table 4
        rows4 = load_csv("table4_ablation_group1_1pct.csv")
        render_ablation_table(
            pdf, rows4, 4,
            "Table 4. Ablation group 1 at 1% labeled",
            "Ablation results for group 1 under the 1% labeled setting. All prompt backends are evaluated with a frozen SAM2 without semi-supervised training; AlignCue-only is the new name of the previous No-semi-supervised row.",
        )
        # Table 5
        rows5 = load_csv("table5_ablation_group2_1pct.csv")
        render_ablation_table(
            pdf, rows5, 5,
            "Table 5. Ablation group 2 at 1% labeled",
            "Ablation results for group 2 under the 1% labeled setting. AlignCue-only and EchoTrain-only isolate the two components; DuetSAM (ours) combines them. New-name mapping: No prompt -> EchoTrain-only, No semi-supervised -> AlignCue-only, WeSAM -> DuetSAM (ours).",
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
