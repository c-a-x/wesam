"""Assemble a single CSV with all semi-supervised methods on ISIC / polyp / medical.

Sources
  - baselines : benchmark/{sam,ssl}_baselines_results/<M>/<GROUP>_<B>pct/eval/summary.json
  - SynFoC    : SynFoC/results/synfoc_isic_polyp.csv (dice only; official test script logs no IoU)
  - DuetSAM   : canonical fair runs recorded in comparison_examples_8/tex (ISIC/polyp)
                + output_current/medical_*_seed1337 (medical, 10 and 50 epochs)
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = Path(__file__).resolve().parents[1]
SEMI = ROOT / "experiments/semi_supervised"
BENCH = SEMI / "benchmark"
OUT = ARTIFACTS / "results" / "results_all_methods.csv"

SAM = ["SAMed", "H-SAM", "KnowSAM", "CPAC-SAM", "CPC-SAM"]
SSL = ["UA-MT", "URPC", "DTC", "MC-Net", "BCP"]
POLYP_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]

# training budget actually used in our runs
BUDGET = {
    "DuetSAM": "10 epochs (50 epochs for medical re-runs)",
    "UA-MT": "30000 iterations",
    "URPC": "30000 iterations",
    "DTC": "30000 iterations",
    "MC-Net": "30000 iterations",
    "BCP": "10000 pretrain + 30000 self-train",
    "SAMed": "150 epochs",
    "H-SAM": "150 epochs",
    "KnowSAM": "6000 iterations (official 50000)",
    "CPAC-SAM": "750 epochs",
    "CPC-SAM": "30000 iterations (+5000 warmup)",
    "SynFoC": "30000 iterations (60 x 500)",
}
FAMILY = {m: "SAM-based" for m in SAM}
FAMILY.update({m: "U-Net SSL" for m in SSL})
FAMILY["SynFoC"] = "SAM+U-Net"
FAMILY["DuetSAM"] = "SAM-based (ours)"

# DuetSAM canonical fair numbers on ISIC + the five polyp test sets
DUETSAM = {
    ("ISIC", 1): {"ISIC2018": (88.64, 81.61)},
    ("ISIC", 10): {"ISIC2018": (89.06, 81.91)},
    ("Polyp", 1): {"Kvasir": (87.95, 81.52), "CVC-ClinicDB": (79.25, 72.57),
                   "CVC-ColonDB": (78.16, 71.45), "CVC-300": (87.83, 81.42),
                   "ETIS-LaribPolypDB": (73.68, 66.99)},
    ("Polyp", 10): {"Kvasir": (88.10, 82.07), "CVC-ClinicDB": (82.94, 77.14),
                    "CVC-ColonDB": (78.12, 70.92), "CVC-300": (88.38, 81.96),
                    "ETIS-LaribPolypDB": (74.98, 68.11)},
}

rows = []


def fmt(value):
    if value in ("", None):
        return ""
    return f"{float(value):.2f}"


def add(method, budget_pct, group, testset, dice, iou, hd95="", asd="", empty="", source=""):
    rows.append({
        "method": method, "family": FAMILY.get(method, ""), "budget_pct": budget_pct,
        "group": group, "testset": testset,
        "dice": fmt(dice), "iou": fmt(iou),
        "hd95_224": fmt(hd95), "asd_224": fmt(asd),
        "empty_pred": empty,
        "train_budget": BUDGET[method], "source": source,
    })


def read_summary(method, group, budget):
    root = BENCH / ("sam_baselines_results" if method in SAM else "ssl_baselines_results")
    p = root / method / f"{group}_{budget}pct" / "eval" / "summary.json"
    if not p.exists():
        return None
    return json.load(open(p))["summary"]


# ---- ISIC / polyp, baselines ----
for method in SAM + SSL:
    for group in ["ISIC", "Kvasir"]:
        for budget in [1, 10]:
            summary = read_summary(method, group, budget)
            if not summary:
                continue
            gname = "ISIC" if group == "ISIC" else "Polyp"
            for r in summary:
                add(method, budget, gname, r["dataset"], r["dice"] * 100, r["iou"] * 100,
                    r["hd95_224"], r["asd_224"], r.get("empty_pred", ""), "ours_fair_rerun")
            if group == "Kvasir":
                add(method, budget, "Polyp", "Polyp-mean(5)",
                    sum(r["dice"] for r in summary) / len(summary) * 100,
                    sum(r["iou"] for r in summary) / len(summary) * 100,
                    "", "", "", "ours_fair_rerun")

# ---- ISIC / polyp, DuetSAM ----
for (group, budget), per_set in DUETSAM.items():
    for testset, (d, i) in per_set.items():
        add("DuetSAM", budget, group, testset, d, i, "", "", "", "ours_fair_run")
    if group == "Polyp":
        add("DuetSAM", budget, "Polyp", "Polyp-mean(5)",
            sum(v[0] for v in per_set.values()) / len(per_set),
            sum(v[1] for v in per_set.values()) / len(per_set), "", "", "", "ours_fair_run")

# ---- ISIC / polyp, SynFoC ----
syn = SEMI / "SynFoC" / "results" / "synfoc_isic_polyp.csv"
if syn.exists():
    for r in csv.DictReader(open(syn)):
        budget = 1 if r["budget"] == "1pct" else 10
        group = "ISIC" if r["dataset"] == "isic" else "Polyp"
        name = "ETIS-LaribPolypDB" if r["testset"] == "ETIS" else r["testset"]
        add("SynFoC", budget, group, name, float(r["dice"]) * 100, "",
            r["hd95"], r["asd"], "", "ours_fair_run")
    # polyp mean from the five sets
    for budget in [1, 10]:
        vals = [r for r in csv.DictReader(open(syn))
                if r["dataset"] == "polyp" and r["budget"] == f"{budget}pct"]
        if vals:
            add("SynFoC", budget, "Polyp", "Polyp-mean(5)",
                sum(float(v["dice"]) for v in vals) / len(vals) * 100, "",
                sum(float(v["hd95"]) for v in vals) / len(vals),
                sum(float(v["asd"]) for v in vals) / len(vals), "", "ours_fair_run")

# ---- medical: baselines ----
MED = ["BUSI", "ACDC", "JSRT"]
for method in SAM + SSL:
    for group in MED:
        for budget in [1, 10]:
            summary = read_summary(method, group, budget)
            if not summary:
                continue
            r = summary[0]
            add(method, budget, group, r["dataset"], r["dice"] * 100, r["iou"] * 100,
                r["hd95_224"], r["asd_224"], r.get("empty_pred", ""), "ours_fair_rerun")

# ---- medical: DuetSAM 10ep + 50ep ----
def duet_medical(base, tag, epochs_label, source):
    d = ROOT / "DuetSAM" / "outputs" / "legacy" / base / tag
    mc = list(d.glob("*/metrics.csv"))
    if not mc:
        return
    best = [r for r in csv.reader(open(mc[0])) if len(r) >= 6 and "final_test_best_student" in r[1]]
    if not best:
        return
    r = best[-1]
    dataset = r[0]
    add("DuetSAM", 1 if "_1pct" in tag else 10, dataset, dataset,
        float(r[4]) * 100, float(r[3]) * 100, "", "", "", source)


for tag in ["busi_1pct", "acdc_1pct", "jsrt_1pct"]:
    duet_medical("medical_acdc_jsrt_busi_1pct_seed1337", tag, "10ep", "ours_fair_run_10ep")
for tag in ["busi_drop01", "acdc_drop01", "jsrt_drop01"]:
    duet_medical("medical_acdc_jsrt_busi_10pct_seed1337", tag, "10ep", "ours_fair_run_10ep")
for tag in ["busi_1pct", "busi_10pct", "acdc_1pct", "acdc_10pct", "jsrt_1pct", "jsrt_10pct"]:
    duet_medical("medical_acdc_jsrt_busi_50ep_seed1337", tag, "50ep", "ours_fair_run_50ep")

# DuetSAM ACDC per-class (10% only; baselines were trained with binary ACDC labels)
for tag in ["acdc-lv_drop01", "acdc-myo_drop01", "acdc-rv_drop01"]:
    duet_medical("acdc_perclass_10pct_seed1337", tag, "10ep", "ours_fair_run_10ep_perclass")

# de-duplicate (10pct dirs only hold the 10% runs and vice versa)
seen, uniq = set(), []
for r in rows:
    key = (r["method"], r["budget_pct"], r["group"], r["testset"], r["source"])
    if key in seen:
        continue
    seen.add(key)
    uniq.append(r)

# keep only DuetSAM 50ep rows that actually have a number
uniq = [r for r in uniq if not (r["source"] == "ours_fair_run_50ep" and not r["dice"])]

cols = ["method", "family", "budget_pct", "group", "testset", "dice", "iou",
        "hd95_224", "asd_224", "empty_pred", "train_budget", "source"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(uniq)

print(f"wrote {len(uniq)} rows -> {OUT}")
for r in uniq:
    if r["group"] in ("ISIC", "Polyp") and r["testset"].endswith("mean(5)") or r["group"] in MED:
        print(r["method"], r["budget_pct"], r["group"], r["testset"], r["dice"], r["iou"], r["source"])
