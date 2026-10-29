#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
OUT="$ROOT/output_current/fair_ablation_supplement_20260923/gpu0_polyp_fullsup_gtprompt_drop01"
LOG="$ROOT/output_current/fair_ablation_supplement_20260923/logs/polyp_fullsup_gtprompt_ifpeval_drop01.log"
STATUS="$ROOT/output_current/fair_ablation_supplement_20260923/status_gpu0.log"
mkdir -p "$OUT" "$ROOT/output_current/fair_ablation_supplement_20260923/logs"
cd "$ROOT"

echo "[$(date '+%F %T')] START polyp_fullsup_gtprompt_ifpeval_drop01 (gpu0, seed 1337)" | tee -a "$STATUS"

PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_polyp_manifest.py \
  --gpu 0 --labeled-ratio 1.0 --seed 1337 \
  --output-dir "$OUT" \
  --epochs 10 --alignment-epochs 1 --batch-size 4 --val-batch-size 16 \
  --prompt-backend ifp --labeled-prompt-mode gt \
  --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
  --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
  --train-prompt-dropout 0.1 \
  > "$LOG" 2>&1

if [ $? -eq 0 ]; then
  echo "[$(date '+%F %T')] DONE  polyp_fullsup_gtprompt_ifpeval_drop01 (gpu0)" | tee -a "$STATUS"
else
  echo "[$(date '+%F %T')] FAILED polyp_fullsup_gtprompt_ifpeval_drop01 (gpu0)" | tee -a "$STATUS"
fi

# Stage 2: Polyp full + dropout 0.1 at seed 3407 (main-table protocol)
sed 's/--seed 1337/--seed 3407/; s/polyp_fullsup_gtprompt_ifpeval_drop01/polyp_fullsup_gtprompt_ifpeval_drop01_s3407/g; s/logs\/polyp_fullsup_gtprompt_ifpeval_drop01.log/logs\/polyp_fullsup_gtprompt_ifpeval_drop01_s3407.log/' scripts/run_fullsup_gtp_ifpe_polyp_s3407_drop01.sh > scripts/run_fullsup_gtp_ifpe_polyp_s3407_drop01_3407.sh
screen -dmS polyp_full_drop01_3407 bash scripts/run_fullsup_gtp_ifpe_polyp_s3407_drop01_3407.sh
