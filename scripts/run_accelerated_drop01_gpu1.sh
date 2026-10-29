#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices/polyp/seed3407"
OUT_ROOT="$ROOT/output_current/accelerated_drop01_20261006"
STATUS="$OUT_ROOT/status_gpu1.log"
mkdir -p "$OUT_ROOT/logs"
cd "$ROOT"

# Wait until the ISIC full-supervision + dropout run releases GPU 1.
while screen -ls | grep -q "isic_full_drop01"; do
  echo "[$(date '+%F %T')] waiting for isic_full_drop01 to finish..." | tee -a "$STATUS"
  sleep 120
done
while true; do
  mem=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${mem:-99999}" -lt 15000 ]; then break; fi
  echo "[$(date '+%F %T')] gpu1 still busy (${mem} MiB), waiting..." | tee -a "$STATUS"
  sleep 120
done

# Recipe-matched accelerated-protocol (seed 3407, GT-point train prompts, IFP
# eval) runs WITH prompt dropout 0.1, to complete the {1pct,10pct,Full} x
# {drop0, drop01} matrix next to the full-supervision variants.
run_one() {
  local name="$1" ratio="$2" lab="$3" sup="$4"
  local out="$OUT_ROOT/$name"
  local log="$OUT_ROOT/logs/$name.log"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] START $name (gpu1)" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_polyp_manifest.py \
      --gpu 1 --labeled-ratio "$ratio" \
      --output-dir "$out" --epochs 10 --alignment-epochs 1 \
      --batch-size 4 --val-batch-size 16 --seed 3407 \
      --prompt-backend ifp --labeled-prompt-mode gt \
      --labeled-batch-probability 0.7 --learning-rate 2e-4 \
      --warmup-steps 100 --unsupervised-rampup-epochs 1 \
      --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
      --train-prompt-dropout 0.1 \
      --labeled-indices-file "$lab" --support-indices-file "$sup" >"$log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu1)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu1)" | tee -a "$STATUS"
  fi
}

# 10pct: labeled 130 + support 130 (same as accelerated_10pct_20260828/polyp_seed3407)
run_one polyp_seed3407_10pct_drop01 0.10 \
  "$IDX/labeled_10pct.json" "$IDX/support_10pct.json"
# 1pct: labeled 13 + support 130 (same nested-from-10pct design as
# accelerated_1pct_from_10pct_20260829/polyp_seed3407)
run_one polyp_seed3407_1pct_drop01 0.01 \
  "$IDX/labeled_1pct.json" "$IDX/support_10pct.json"

echo "[$(date '+%F %T')] GPU1 DROP01 CHAIN ALL DONE" | tee -a "$STATUS"
