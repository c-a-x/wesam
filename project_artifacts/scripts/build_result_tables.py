"""Generate LaTeX + HTML result tables.

Layout: one wide table per labeling budget (1% / 10%), rows = 12 methods,
columns = Dice/IoU on 9 test sets (ISIC + the five polyp sets + BUSI/ACDC/JSRT).
A separate small table reports the ACDC per-class (LV/MYO/RV) numbers that
exist for DuetSAM only.
"""
import csv
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1]
RESULTS = ARTIFACTS / "results"
OUT_TEX = RESULTS / "results_tables.tex"
OUT_HTML = RESULTS / "results_tables.html"

rows = list(csv.DictReader(open(RESULTS / "results_all_methods.csv")))

# (group, testset, display, short)
DATASETS = [
    ("ISIC", "ISIC2018", "ISIC-2018", "ISIC"),
    ("Polyp", "Kvasir", "Kvasir", "Kvasir"),
    ("Polyp", "CVC-ClinicDB", "CVC-ClinicDB", "ClinicDB"),
    ("Polyp", "CVC-ColonDB", "CVC-ColonDB", "ColonDB"),
    ("Polyp", "CVC-300", "CVC-300", "CVC-300"),
    ("Polyp", "ETIS-LaribPolypDB", "ETIS-Larib", "ETIS"),
    ("BUSI", "BUSI", "BUSI", "BUSI"),
    ("ACDC", "ACDC", "ACDC", "ACDC"),
    ("JSRT", "JSRT", "JSRT", "JSRT"),
]

METHODS = [
    ("DuetSAM", "DuetSAM (ours)", "ours"),
    ("CPC-SAM", "CPC-SAM", "sam"),
    ("CPAC-SAM", "CPAC-SAM", "sam"),
    ("H-SAM", "H-SAM", "sam"),
    ("SAMed", "SAMed", "sam"),
    ("KnowSAM", "KnowSAM", "sam"),
    ("SynFoC", "SynFoC", "sam"),
    ("BCP", "BCP", "unet"),
    ("MC-Net", "MC-Net", "unet"),
    ("UA-MT", "UA-MT", "unet"),
    ("URPC", "URPC", "unet"),
    ("DTC", "DTC", "unet"),
]

# DuetSAM ACDC per-class (10% labeled, one-vs-rest training)
PERCLASS = {
    "ACDC-LV": (88.01, 82.81),
    "ACDC-MYO": (81.58, 71.42),
    "ACDC-RV": (81.11, 74.10),
}


def cell(method, group, testset, budget, metric):
    for r in rows:
        if (r["method"] == method and r["group"] == group
                and r["testset"] == testset and r["budget_pct"] == str(budget)):
            # prefer the 10-epoch medical series (the only complete one)
            if r["source"] == "ours_fair_run_50ep":
                continue
            v = r[metric]
            return float(v) if v else None
    return None


def collect(budget):
    values, best = {}, {}
    for m, _, _ in METHODS:
        for g, t, _, _ in DATASETS:
            for metric in ("dice", "iou"):
                values[(m, g, t, metric)] = cell(m, g, t, budget, metric)
    for g, t, _, _ in DATASETS:
        for metric in ("dice", "iou"):
            vals = [values[(m, g, t, metric)] for m, _, _ in METHODS
                    if values[(m, g, t, metric)] is not None]
            best[(g, t, metric)] = max(vals) if vals else None
    return values, best


def tex_table(budget, values, best):
    n = len(DATASETS)
    lines = [r"\begin{table*}[t]", r"\centering"]
    pct = "1\\%" if budget == 1 else "10\\%"
    lines.append(
        r"\caption{Quantitative comparison with " + pct + r" of labeled data. "
        r"Dice and IoU (\%) are reported on each test set; best results are in \textbf{bold}. "
        r"Polyp is evaluated on the five public test sets of the training domain "
        r"(Kvasir-SEG is the labeled source, the other four are unseen sets). "
        r"ACDC is the merged whole-heart foreground (LV+MYO+RV); the per-class "
        r"breakdown is in Table~\ref{tab:acdc-perclass}.}")
    lines.append(r"\label{tab:main-%dpct}" % budget)
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l" + " cc" * n + r"}")
    lines.append(r"\toprule")
    head = r"\multirow{2}{*}{Method}"
    for _, _, disp, _ in DATASETS:
        head += r" & \multicolumn{2}{c}{%s}" % disp
    lines.append(head + r" \\")
    lines.append("".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(n)))
    lines.append("".join(r" & Dice & IoU" for _ in DATASETS) + r" \\")
    lines.append(r"\midrule")

    prev = None
    for m, disp, family in METHODS:
        if prev is not None and family != prev:
            lines.append(r"\midrule")
        prev = family
        out = disp
        for g, t, _, _ in DATASETS:
            for metric in ("dice", "iou"):
                v = values[(m, g, t, metric)]
                if v is None:
                    out += r" & --"
                elif best[(g, t, metric)] is not None and abs(v - best[(g, t, metric)]) < 1e-9:
                    out += r" & \textbf{%.2f}" % v
                else:
                    out += r" & %.2f" % v
        lines.append(out + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines)


def tex_perclass():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Supplementary per-class analysis of ACDC with 10\% of labeled "
             r"data. Each class is trained as a one-vs-rest binary problem. This is not a "
             r"like-for-like comparison: the baselines were trained on the merged "
             r"foreground mask (LV$\cup$MYO$\cup$RV), so their predictions cannot be "
             r"decomposed into the three structures.}",
             r"\label{tab:acdc-perclass}", r"\small",
             r"\begin{tabular}{l cc cc cc}", r"\toprule",
             r"\multirow{2}{*}{Method} & \multicolumn{2}{c}{LV} & \multicolumn{2}{c}{MYO} & \multicolumn{2}{c}{RV} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r" & Dice & IoU & Dice & IoU & Dice & IoU \\", r"\midrule"]
    out = "DuetSAM (ours)"
    for key in ("ACDC-LV", "ACDC-MYO", "ACDC-RV"):
        d, i = PERCLASS[key]
        out += r" & \textbf{%.2f} & \textbf{%.2f}" % (d, i)
    lines.append(out + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


header = r"""% ============================================================================
% Result tables generated from results_all_methods.csv
%   Rows: 12 semi-supervised methods.
%   Columns: Dice / IoU on ISIC-2018, the five polyp test sets, BUSI, ACDC, JSRT.
%   DuetSAM medical columns use the 10-epoch runs (the 50-epoch series is
%   still running; BUSI 1% already reaches 69.88 at 50 epochs).
%   SynFoC has no IoU (its official test script logs Dice only) and no medical
%   runs, hence '--'.
%   All numbers come from identical splits, labeled indices and evaluation
%   protocol (original-resolution Dice/IoU).
% ============================================================================
\documentclass{article}
\usepackage{booktabs, multirow, graphicx}
\begin{document}

"""

body = [header]
for budget in (1, 10):
    values, best = collect(budget)
    body += [tex_table(budget, values, best), ""]
body += [tex_perclass(), "", r"\end{document}", ""]
OUT_TEX.write_text("\n".join(body))
print(f"wrote {OUT_TEX}")

# ---------------------------------------------------------------- HTML -------
def num_cell(d, i, best_d, best_i):
    """Stacked cell: Dice on the first line, IoU on the second."""
    if d is None:
        return ("<td class='num'><span class='v na'>--</span>"
                "<span class='s na'>--</span></td>")
    dc = "v best" if best_d is not None and abs(d - best_d) < 1e-9 else "v"
    if i is None:
        ic, itxt = "s na", "--"
    elif best_i is not None and abs(i - best_i) < 1e-9:
        ic, itxt = "s best", f"{i:.2f}"
    else:
        ic, itxt = "s", f"{i:.2f}"
    return f"<td class='num'><span class='{dc}'>{d:.2f}</span><span class='{ic}'>{itxt}</span></td>"


def html_table(budget, values, best):
    cols = "<colgroup><col class='cm'>" + "<col>" * len(DATASETS) + "</colgroup>"
    head = "<tr><th class='m'>Method</th>"
    for k, (_, _, disp, _) in enumerate(DATASETS):
        head += (f"<th class='{'group' if k in (0, 1, 6) else ''}'>{disp}"
                 f"<span class='sub'>Dice / IoU</span></th>")
    head += "</tr>"
    body = ""
    for m, disp, family in METHODS:
        cls = ' class="ours"' if family == "ours" else ""
        body += f"<tr{cls}><td class='m'>{disp}</td>"
        for k, (g, t, _, _) in enumerate(DATASETS):
            grp = " group" if k in (0, 1, 6) else ""
            cell = num_cell(values[(m, g, t, "dice")], values[(m, g, t, "iou")],
                            best[(g, t, "dice")], best[(g, t, "iou")])
            body += cell.replace("<td class='num'", f"<td class='num{grp}'", 1)
        body += "</tr>"
    return (f"<h2>{budget}% labeled</h2><div class='wrap'><table>{cols}"
            f"<thead>{head}</thead><tbody>{body}</tbody></table></div>")


pc_cols = "<colgroup><col class='cm'><col><col><col></colgroup>"
pc_head = ("<tr><th class='m'>Method</th><th>LV<span class='sub'>Dice / IoU</span></th>"
           "<th>MYO<span class='sub'>Dice / IoU</span></th>"
           "<th>RV<span class='sub'>Dice / IoU</span></th></tr>")
pc_body = "<tr class='ours'><td class='m'>DuetSAM (ours)</td>"
for key in ("ACDC-LV", "ACDC-MYO", "ACDC-RV"):
    d, i = PERCLASS[key]
    pc_body += (f"<td class='num'><span class='v best'>{d:.2f}</span>"
                f"<span class='s best'>{i:.2f}</span></td>")
pc_body += "</tr>"

html = ["""<!doctype html><html><head><meta charset="utf-8">
<title>Semi-supervised segmentation results</title>
<style>
:root{--line:#e2e6ee;--head:#f4f6fa;--ink:#161a20;--muted:#6b7280;--ours:#e9efff;--best:#0b3d91}
*{box-sizing:border-box}
body{margin:0;padding:38px 48px 80px;background:#fafbfd;color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",Helvetica,Arial,sans-serif;
  -webkit-font-smoothing:antialiased}
h1{font-size:25px;margin:0 0 10px;letter-spacing:.2px}
h2{font-size:19px;margin:42px 0 12px}
p.lede{font-size:14px;line-height:1.7;color:var(--muted);margin:0 0 10px}
.legend{font-size:13px;color:var(--muted);margin:0 0 8px}
.legend b{color:var(--best)}
.wrap{width:100%;border:1px solid var(--line);border-radius:12px;background:#fff;
  box-shadow:0 1px 3px rgba(16,24,40,.05);overflow:hidden}
table{width:100%;table-layout:fixed;border-collapse:separate;border-spacing:0;font-size:15px}
col.cm{width:200px}
thead th{background:var(--head);font-size:15px;font-weight:600;padding:15px 8px;text-align:center;
  white-space:normal;word-break:break-word;line-height:1.25;border-bottom:1px solid var(--line)}
thead th .sub{display:block;font-size:11.5px;font-weight:400;color:var(--muted);margin-top:4px}
thead th.m{text-align:left;padding-left:22px}
tbody td{padding:13px 8px;text-align:center;border-bottom:1px solid #f1f3f7;
  font-variant-numeric:tabular-nums;font-feature-settings:"tnum"}
td.m{font-size:15.5px;font-weight:600;text-align:left;padding-left:22px}
td.num .v{display:block;font-size:17px;line-height:1.25;color:#1b2028}
td.num .s{display:block;font-size:12.5px;line-height:1.25;color:#98a0ae;margin-top:4px}
td.num .best{color:var(--best);font-weight:700}
.na{color:#b3bac6}
tbody tr.ours td{background:var(--ours)}
tbody tr:last-child td{border-bottom:none}
th.group,td.group{border-left:1px solid #d5dae4}
@media (max-width:1100px){col.cm{width:150px}thead th{font-size:13px;padding:12px 6px}
  td.num .v{font-size:15px}td.num .s{font-size:11.5px}td.m{font-size:13.5px;padding-left:14px}}
@media print{body{padding:0;background:#fff}.wrap{border:none;box-shadow:none}}
</style></head><body>
<h1>Semi-supervised segmentation &mdash; 12 methods, 9 test sets</h1>
<p class="lede">Dice / IoU (%) computed on original-resolution masks. Every method uses the
same splits, labeled indices (seed 1337) and evaluation code. Kvasir-SEG is the labeled
source of the polyp group; the other four polyp sets are unseen test domains. ACDC is the
merged whole-heart foreground (LV&nbsp;&cup;&nbsp;MYO&nbsp;&cup;&nbsp;RV).</p>
<p class="legend">Each cell: <b>Dice</b> on the first line, <b>IoU</b> below &nbsp;&middot;&nbsp;
bold blue = best in column &nbsp;&middot;&nbsp; <span class="na">--</span> = not run (SynFoC has no
IoU: its official test script logs Dice only; it was not run on the medical sets).</p>
"""]
for budget in (1, 10):
    values, best = collect(budget)
    html.append(html_table(budget, values, best))
html.append("<h2>ACDC per-class (10% labeled, supplementary)</h2>"
            f"<div class='wrap'><table>{pc_cols}"
            f"<thead>{pc_head}</thead><tbody>{pc_body}</tbody></table></div>")
html.append("<p class='lede'>Each ACDC class was trained as a one-vs-rest binary problem. "
            "Only DuetSAM has per-class runs; the baselines were trained on the merged "
            "foreground mask, so their predictions cannot be split into LV / MYO / RV.</p>")
html.append("</body></html>")
OUT_HTML.write_text("\n".join(html))
print(f"wrote {OUT_HTML}")

# ---------------------------------------------------------------- preview ----
for budget in (1, 10):
    print(f"\n=== {budget}% ===")
    print(f"{'method':10s}" + "".join(f"{s:>15s}" for _, _, _, s in DATASETS))
    values, _ = collect(budget)
    for m, disp, _ in METHODS:
        line = f"{disp[:10]:10s}"
        for g, t, _, _ in DATASETS:
            d, i = values[(m, g, t, "dice")], values[(m, g, t, "iou")]
            txt = "--" if d is None else (f"{d:.2f}/{i:.2f}" if i is not None else f"{d:.2f}/--")
            line += f"{txt:>15s}"
        print(line)
print("\nACDC per-class (DuetSAM, 10%):", PERCLASS)
