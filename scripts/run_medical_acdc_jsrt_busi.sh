#!/usr/bin/env bash
# Run WeSAM (fair protocol, seed 1337, 10% labeled) on ACDC / JSRT / BUSI.
# Same configuration as the ISIC/Kvasir fair runs:
#   seed 1337, IFP point prompts (labeled_prompt_mode=ifp), prompt-dropout 0.1,
#   lr 2e-4, warmup 100, 10 epochs, batch 4, val batch 16, teacher 0.1,
#   anchor/contrast 0, labeled-batch-probability 0.7, rampup 1 epoch,
#   IFP alignment 1 epoch (seed 1337).
set -uo pipefail

ROOT="/datanas01/nas01/Student-home/2024U/YBC/DuetSAM"
PYTHON="/LAI_Data/Anaconda_envs/2024U/UAP-SAM/bin/python"
LAUNCHER="$ROOT/scripts/wesam_hidden_launch.py"
OUT_ROOT="$ROOT/output_current/medical_acdc_jsrt_busi_10pct_seed1337"
STATUS="$OUT_ROOT/status.log"
mkdir -p "$OUT_ROOT/logs"
cd "$ROOT"

run_one() {
  local ds="$1"
  local out="$OUT_ROOT/${ds}_drop01"
  local log="$OUT_ROOT/logs/${ds}.log"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] START ${ds} 10pct seed1337" | tee -a "$STATUS"
  if env PYTHONUNBUFFERED=1 WESAM_NUM_WORKERS=4 "$PYTHON" "$LAUNCHER" run_medical_manifest.py \
      --dataset "$ds" --labeled-ratio 0.10 --gpu "${GPU:-0}" \
      --output-dir "$out" \
      --epochs 10 --alignment-epochs 1 --batch-size 4 --val-batch-size 16 --seed 1337 \
      --prompt-backend ifp --labeled-prompt-mode ifp --labeled-gt-prompt-probability 0.0 \
      --labeled-batch-probability 0.7 --teacher-weight 0.1 --anchor-weight 0 --contrast-weight 0 \
      --learning-rate 2e-4 --warmup-steps 100 --unsupervised-rampup-epochs 1 \
      --train-point-jitter-pixels 0 --train-prompt-dropout 0.1 >"$log" 2>&1; then
    echo "[$(date '+%F %T')] DONE  ${ds} 10pct seed1337" | tee -a "$STATUS"
  else
    echo "[$(date '+%F %T')] FAILED($?) ${ds} 10pct seed1337" | tee -a "$STATUS"
  fi
}

run_one jsrt
run_one busi
run_one acdc

echo "[$(date '+%F %T')] MEDICAL CHAIN ALL DONE" | tee -a "$STATUS"
