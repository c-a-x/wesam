#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices/polyp/seed1337"
OUT_ROOT="$ROOT/output_current/gt_prompt_ablation_s1337"
STATUS="$OUT_ROOT/status_gpu1_rerun.log"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"
name=polyp_10pct_gt
echo "[$(date '+%F %T')] START $name RERUN (gpu1, after oomd kill)" | tee -a "$STATUS"
if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_polyp_manifest.py \
    --gpu 1 --labeled-ratio 0.10 --seed 1337 \
    --output-dir "$OUT_ROOT/$name" --epochs 10 --alignment-epochs 1 \
    --batch-size 4 --val-batch-size 16 \
    --prompt-backend ifp --labeled-prompt-mode gt --labeled-gt-prompt-probability 1.0 \
    --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
    --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
    --train-prompt-dropout 0.1 \
    --labeled-indices-file "$IDX/labeled_10pct.json" --support-indices-file "$IDX/support_10pct.json" >"$LOG_DIR/${name}_rerun.log" 2>&1; then
  echo "[$(date '+%F %T')] DONE  $name RERUN (gpu1)" | tee -a "$STATUS"
else
  echo "[$(date '+%F %T')] FAILED($?) $name RERUN (gpu1)" | tee -a "$STATUS"
fi
