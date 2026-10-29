#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
OUT_ROOT="$ROOT/output_current/fair_full_drop01_s1337"
STATUS="$OUT_ROOT/status_gpu0_isic.log"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"

# GPU1 is occupied by other users; move to GPU0 after the nnUNet external eval
# (same GPU) finishes.
while screen -ls | grep -q "nnunet_ext_eval"; do
  echo "[$(date '+%F %T')] waiting for nnunet_ext_eval to finish..." | tee -a "$STATUS"
  sleep 120
done
while true; do
  mem=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${mem:-99999}" -lt 40000 ]; then break; fi
  echo "[$(date '+%F %T')] gpu0 busy (${mem} MiB), waiting..." | tee -a "$STATUS"
  sleep 120
done

out="$OUT_ROOT/isic_full_drop01_s1337"
log="$LOG_DIR/isic_full_drop01_s1337.log"
mkdir -p "$out"
echo "[$(date '+%F %T')] START isic_full_drop01_s1337 (gpu0)" | tee -a "$STATUS"
if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_semisup_manifest.py \
    --dataset isic --gpu 0 --labeled-ratio 1.0 --seed 1337 \
    --output-dir "$out" --epochs 10 --alignment-epochs 1 \
    --batch-size 4 --val-batch-size 16 \
    --prompt-backend ifp --labeled-prompt-mode ifp --labeled-gt-prompt-probability 0.0 \
    --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
    --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
    --train-prompt-dropout 0.1 >"$log" 2>&1; then
  echo "[$(date '+%F %T')] DONE  isic_full_drop01_s1337 (gpu0)" | tee -a "$STATUS"
else
  echo "[$(date '+%F %T')] FAILED($?) isic_full_drop01_s1337 (gpu0)" | tee -a "$STATUS"
fi
