#!/usr/bin/env bash
# Re-run ACDC 1% at 50 epochs after the main 50-epoch queue exits (it OOMed on GPU1).
set +e
unset LD_LIBRARY_PATH
ROOT=/datanas01/nas01/Student-home/2024U/YBC
cd "$ROOT/DuetSAM" || exit 1
PY=/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python
OUT=output_current/medical_acdc_jsrt_busi_50ep_seed1337
LOG=$OUT/logs/queue.log

while pgrep -f "run_medical_50ep_after_cpc.sh" >/dev/null 2>&1; do sleep 180; done
echo "[$(date '+%F %T')] main queue done, retry acdc_1pct" >> "$LOG"
echo "START acdc_1pct_retry $(date '+%F %T')" >> "$LOG"
"$PY" -u run_medical_manifest.py \
  --dataset acdc --labeled-ratio 0.01 --gpu 1 \
  --output-dir "$OUT/acdc_1pct" \
  --labeled-prompt-mode ifp --labeled-batch-probability 0.7 \
  --train-prompt-dropout 0.1 --teacher-weight 0.1 \
  --anchor-weight 0 --contrast-weight 0 \
  --batch-size 4 --val-batch-size 16 --epochs 50 --seed 1337 \
  --alignment-epochs 1 --alignment-seed 1337 \
  > "$OUT/logs/acdc_1pct_retry.log" 2>&1
echo "END   acdc_1pct_retry rc=$? $(date '+%F %T')" >> "$LOG"
