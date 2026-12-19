"""Compare the new fair re-runs (results_all_methods.csv) with the reference
numbers stored in comparison_examples_8/tex/metrics_combined_fair_drop01_seed1337_both_budgets.tex.

The old table mixes two kinds of rows:
  - DuetSAM  : the same canonical fair runs that the CSV also uses -> delta 0
  - others   : literature reference numbers (different training protocol)
The comparison therefore shows protocol differences, not only re-run noise.
"""
import csv
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parents[1] / "results"
TEX = RESULTS.parent / "comparison_examples_8" / "tex" / "metrics_combined_fair_drop01_seed1337_both_budgets.tex"
OUT = RESULTS / "results_vs_old_tex.csv"

# ---- parse the old tex -------------------------------------------------------
old = {}
dataset = None
for line in TEX.read_text().splitlines():
    m = re.search(r"rotatebox\{90\}\{([^}]+)\}", line)
    if m:
        # the dataset label shares its line with the first method row (UA-MT)
        dataset = m.group(1)
        line = line[m.end():].lstrip("}").strip()
    if dataset and "&" in line:
        parts = [p.strip() for p in line.strip().rstrip("\\").split("&") if p.strip()]
        if len(parts) >= 5:
            values = [float(p.replace("\\textbf{", "").replace("}", "")) for p in parts[1:5]]
            old[(parts[0], dataset, 1)] = (values[0], values[1])
            old[(parts[0], dataset, 10)] = (values[2], values[3])

# ---- parse the new csv -------------------------------------------------------
new = {}
for r in csv.DictReader(open(RESULTS / "results_all_methods.csv")):
    if r["group"] not in ("ISIC", "Polyp") or r["testset"] == "Polyp-mean(5)":
        continue
    if not r["dice"] or not r["iou"]:
        continue
    new[(r["method"], r["testset"], int(r["budget_pct"]))] = (float(r["dice"]), float(r["iou"]))

ALIAS = {"WeSAM": "DuetSAM"}
records = []
for (method, dataset, budget), (od, oi) in old.items():
    name = ALIAS.get(method, method)
    key = ("ISIC2018" if dataset == "ISIC" else dataset)
    if (name, key, budget) not in new:
        continue
    nd, ni = new[(name, key, budget)]
    records.append({
        "method": name, "dataset": dataset, "budget_pct": budget,
        "old_dice": f"{od:.2f}", "new_dice": f"{nd:.2f}", "delta_dice": f"{nd - od:+.2f}",
        "old_iou": f"{oi:.2f}", "new_iou": f"{ni:.2f}", "delta_iou": f"{ni - oi:+.2f}",
    })

records.sort(key=lambda r: (r["method"], r["dataset"], r["budget_pct"]))
with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
print(f"wrote {len(records)} rows -> {OUT}")

# ---- per-method summary ------------------------------------------------------
print(f"\n{'method':9s} {'n':>3s} {'mean dD':>8s} {'median':>7s} {'up':>3s} {'down':>4s} {'same':>4s}"
      f"  {'largest gain':>22s}  {'largest drop':>22s}")
for method in ["DuetSAM", "CPC-SAM", "CPAC-SAM", "H-SAM", "SAMed", "KnowSAM",
               "BCP", "MC-Net", "UA-MT", "URPC", "DTC"]:
    subset = [r for r in records if r["method"] == method]
    if not subset:
        continue
    deltas = [float(r["delta_dice"]) for r in subset]
    best = max(subset, key=lambda r: float(r["delta_dice"]))
    worst = min(subset, key=lambda r: float(r["delta_dice"]))
    print(f"{method:9s} {len(subset):3d} {st.mean(deltas):+8.2f} {st.median(deltas):+7.2f} "
          f"{sum(d > 0 for d in deltas):3d} {sum(d < 0 for d in deltas):4d} "
          f"{sum(abs(d) < 1e-9 for d in deltas):4d}  "
          f"{best['dataset'][:12] + ' ' + str(best['budget_pct']) + '% ' + best['delta_dice']:>22s}  "
          f"{worst['dataset'][:12] + ' ' + str(worst['budget_pct']) + '% ' + worst['delta_dice']:>22s}")

deltas = [float(r["delta_dice"]) for r in records]
print(f"\nall: n={len(deltas)} mean={st.mean(deltas):+.2f} median={st.median(deltas):+.2f} "
      f"up={sum(d > 0 for d in deltas)} down={sum(d < 0 for d in deltas)} "
      f"same={sum(abs(d) < 1e-9 for d in deltas)}")
