#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices/isic/seed1337"
OUT_ROOT="$ROOT/output_current/gt_prompt_ablation_s1337"
STATUS="$OUT_ROOT/status_gpu0.log"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"

# Controlled comparison vs the main table: identical to the fair family (seed
# 1337, dropout 0.1, same nested labeled/support indices) except that labeled
# samples receive GT-derived point prompts instead of IFP points.
run_one() {
  local name="$1" ratio="$2" lab="$3" sup="$4"
  local out="$OUT_ROOT/$name"
  local log="$LOG_DIR/$name.log"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] START $name (gpu0)" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_semisup_manifest.py \
      --dataset isic --gpu 0 --labeled-ratio "$ratio" --seed 1337 \
      --output-dir "$out" --epochs 10 --alignment-epochs 1 \
      --batch-size 4 --val-batch-size 16 \
      --prompt-backend ifp --labeled-prompt-mode gt --labeled-gt-prompt-probability 1.0 \
      --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
      --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
      --train-prompt-dropout 0.1 \
      ${lab:+--labeled-indices-file "$lab"} ${sup:+--support-indices-file "$sup"} >"$log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu0)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu0)" | tee -a "$STATUS"
  fi
}

run_one isic_1pct_gt   0.01  "$IDX/labeled_1pct.json"  "$IDX/support_1pct.json"
run_one isic_10pct_gt  0.10  "$IDX/labeled_10pct.json" "$IDX/support_10pct.json"
run_one isic_full_gt   1.0   "" ""

echo "[$(date '+%F %T')] GPU0 GT-PROMPT CHAIN ALL DONE" | tee -a "$STATUS"
