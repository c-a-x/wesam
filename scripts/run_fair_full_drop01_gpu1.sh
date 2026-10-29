#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
OUT_ROOT="$ROOT/output_current/fair_full_drop01_s1337"
STATUS="$OUT_ROOT/status_gpu1.log"
mkdir -p "$OUT_ROOT/logs"
cd "$ROOT"

while true; do
  mem=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${mem:-99999}" -lt 15000 ]; then break; fi
  echo "[$(date '+%F %T')] gpu1 busy (${mem} MiB), waiting..." | tee -a "$STATUS"
  sleep 120
done

# Full-supervision runs in the FAIR + prompt-dropout 0.1 family (seed 1337,
# ifp-point training prompts, frozen IFP eval prompts, alignment 1 epoch) —
# the matched Full rows for the swapped main/full tables.
run_one() {
  local name="$1" script="$2"
  local out="$OUT_ROOT/$name"
  local log="$OUT_ROOT/logs/$name.log"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] START $name (gpu1)" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" "$script" \
      --gpu 1 --labeled-ratio 1.0 --seed 1337 \
      --output-dir "$out" --epochs 10 --alignment-epochs 1 \
      --batch-size 4 --val-batch-size 16 \
      --prompt-backend ifp --labeled-prompt-mode ifp --labeled-gt-prompt-probability 0.0 \
      --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
      --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
      --train-prompt-dropout 0.1 >"$log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu1)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu1)" | tee -a "$STATUS"
  fi
}

run_one isic_full_drop01_s1337 run_semisup_manifest.py
run_one polyp_full_drop01_s1337 run_polyp_manifest.py

echo "[$(date '+%F %T')] FAIR FULL DROP01 CHAIN ALL DONE" | tee -a "$STATUS"
