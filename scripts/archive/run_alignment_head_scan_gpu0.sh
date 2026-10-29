#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices"
SCAN="$ROOT/output_current/alignment_head_scan_20261006"
STATUS="$SCAN/status_gpu0.log"
LOG_DIR="$SCAN/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"

run_scan() {
  local name="$1" ds="$2" lc="$3" tag="$4" lab="$5" sup="$6"
  echo "[$(date '+%F %T')] START $name (gpu0)" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_ifp_direct_sam2_ablation.py \
      --dataset "$ds" --gpu 0 --labeled-count "$lc" --budget-tag "$tag" \
      --output-dir "$SCAN/$name" --seed 1337 --batch-size 16 --alignment-epochs 100 \
      --labeled-indices-file "$lab" --support-indices-file "$sup" >"$LOG_DIR/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu0)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu0)" | tee -a "$STATUS"
  fi
}

# Alignment-head scan: reference-set size x training amount (100 epochs = IFP-standard
# recipe; compare against the existing 1-epoch heads in group1 tables).
run_scan polyp_scan_13ref_ep100  polyp 13  scan_13ref_ep100 \
  "$IDX/polyp/seed1337/labeled_1pct.json" "$IDX/polyp/seed1337/support_1pct.json"
run_scan polyp_scan_130ref_ep100 polyp 130 scan_130ref_ep100 \
  "$IDX/polyp/seed1337/labeled_10pct.json" "$IDX/polyp/seed1337/support_10pct.json"

# Stage 3: Polyp full + dropout 0.1 at seed 3407 (missed earlier; main-table protocol).
OUT="$ROOT/output_current/fair_ablation_supplement_20260923/gpu0_polyp_fullsup_gtprompt_drop01_s3407"
LOG="$ROOT/output_current/fair_ablation_supplement_20260923/logs/polyp_fullsup_gtprompt_ifpeval_drop01_s3407.log"
mkdir -p "$OUT"
echo "[$(date '+%F %T')] START polyp_fullsup_gtprompt_ifpeval_drop01_s3407 (gpu0)" | tee -a "$STATUS"
if PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_polyp_manifest.py \
    --gpu 0 --labeled-ratio 1.0 --seed 3407 \
    --output-dir "$OUT" \
    --epochs 10 --alignment-epochs 1 --batch-size 4 --val-batch-size 16 \
    --prompt-backend ifp --labeled-prompt-mode gt \
    --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
    --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
    --train-prompt-dropout 0.1 >"$LOG" 2>&1; then
  echo "[$(date '+%F %T')] DONE  polyp_fullsup_gtprompt_ifpeval_drop01_s3407 (gpu0)" | tee -a "$STATUS"
else
  echo "[$(date '+%F %T')] FAILED($?) polyp_fullsup_gtprompt_ifpeval_drop01_s3407 (gpu0)" | tee -a "$STATUS"
fi
