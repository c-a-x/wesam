#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices"
SCAN="$ROOT/output_current/alignment_head_scan_20261006"
STATUS="$SCAN/status_bigref_eval.log"
LOG_DIR="$SCAN/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"

# Share GPU0 (~66GB free) with the other job; run immediately.
eval_head() {
  local name="$1" ds="$2" lc="$3" tag="$4" lab="$5" sup="$6" src="$7"
  local out="$SCAN/$name"
  echo "[$(date '+%F %T')] START $name (gpu0, reuse $(basename "$(dirname "$(dirname "$src")")"))" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" eval_ifp_head_only.py \
      --head-path "$src" \
      --dataset "$ds" --gpu 0 --labeled-count "$lc" --budget-tag "$tag" \
      --output-dir "$out" --seed 1337 --batch-size 16 \
      --labeled-indices-file "$lab" --support-indices-file "$sup" >"$LOG_DIR/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu0)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu0)" | tee -a "$STATUS"
  fi
}

FULL_POLYP="$ROOT/output_current/fair_ablation_supplement_20260923/gpu0_polyp_fullsup_gtprompt/ifp_alignment/ifp_medical_foreground_best.pt"
FULL_ISIC="$ROOT/output_current/fair_ablation_supplement_20260923/gpu1_isic_fullsup_gtprompt/ifp_alignment/ifp_medical_foreground_best.pt"

eval_head polyp_scan_1305ref_1ep polyp 1305 scan_1305ref_1ep \
  "$IDX/polyp/seed1337/labeled_10pct.json" "$IDX/polyp/seed1337/support_10pct.json" "$FULL_POLYP"
eval_head isic_scan_2594ref_1ep isic 2594 scan_2594ref_1ep \
  "$IDX/isic/seed1337/labeled_10pct.json" "$IDX/isic/seed1337/support_10pct.json" "$FULL_ISIC"

echo "[$(date '+%F %T')] BIGREF EVAL ALL DONE" | tee -a "$STATUS"
