#!/usr/bin/env bash
set -uo pipefail
ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
IDX="$ROOT/output_current/nested_budget_control_20260823/indices"
SCAN="$ROOT/output_current/alignment_head_scan_20261006"
STATUS="$SCAN/status_gpu1.log"
LOG_DIR="$SCAN/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"

# Wait until the ISIC full-supervision + dropout job releases GPU 1.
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

run_scan() {
  local name="$1" ds="$2" lc="$3" tag="$4" lab="$5" sup="$6"
  echo "[$(date '+%F %T')] START $name (gpu1)" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_ifp_direct_sam2_ablation.py \
      --dataset "$ds" --gpu 1 --labeled-count "$lc" --budget-tag "$tag" \
      --output-dir "$SCAN/$name" --seed 1337 --batch-size 16 --alignment-epochs 100 \
      --labeled-indices-file "$lab" --support-indices-file "$sup" >"$LOG_DIR/$name.log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name (gpu1)" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) $name (gpu1)" | tee -a "$STATUS"
  fi
}

# Alignment-head scan: reference-set size x training amount (100 epochs = IFP-standard
# recipe; compare against the existing 1-epoch heads in group1 tables).
run_scan isic_scan_26ref_ep100  isic 26  scan_26ref_ep100 \
  "$IDX/isic/seed1337/labeled_1pct.json" "$IDX/isic/seed1337/support_1pct.json"
run_scan isic_scan_259ref_ep100 isic 259 scan_259ref_ep100 \
  "$IDX/isic/seed1337/labeled_10pct.json" "$IDX/isic/seed1337/support_10pct.json"

echo "[$(date '+%F %T')] GPU1 SCAN ALL DONE" | tee -a "$STATUS"
