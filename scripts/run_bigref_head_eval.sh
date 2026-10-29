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

# Wait until the ISIC 259ref x100ep scan releases GPU 0.
while screen -ls | grep -q "align_scan_isic_gpu0"; do
  echo "[$(date '+%F %T')] waiting for align_scan_isic_gpu0 to finish..." | tee -a "$STATUS"
  sleep 120
done
while true; do
  mem=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${mem:-99999}" -lt 15000 ]; then break; fi
  echo "[$(date '+%F %T')] gpu0 still busy (${mem} MiB), waiting..." | tee -a "$STATUS"
  sleep 120
done

# Evaluate the already-trained FULL-budget reference heads (1305 polyp / 2594 ISIC,
# 1 epoch) with the frozen-SAM2 IFP-only protocol, completing the reference-size
# curve: 13/130/1305 (polyp) and 26/259/2594 (ISic). No training: the heads come
# from the full-supervision runs and are swapped in via --reuse-alignment.
eval_head() {
  local name="$1" ds="$2" lc="$3" tag="$4" lab="$5" sup="$6" src="$7"
  local out="$SCAN/$name"
  mkdir -p "$out/ifp_alignment"
  cp "$src" "$out/ifp_alignment/ifp_medical_foreground_best.pt"
  echo "[$(date '+%F %T')] START $name (gpu0, reusing $(basename $(dirname $(dirname $src))))" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 "$PYTHON" "$LAUNCHER" run_ifp_direct_sam2_ablation.py \
      --dataset "$ds" --gpu 0 --labeled-count "$lc" --budget-tag "$tag" \
      --output-dir "$out" --seed 1337 --batch-size 16 --alignment-epochs 1 \
      --reuse-alignment \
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
