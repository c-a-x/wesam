#!/usr/bin/env bash
# DuetSAM ACDC at 1% labeled (GPU1).
set +e
unset LD_LIBRARY_PATH   # avoid the agent's bundled libstdc++ shadowing conda's
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PYTHON:-python}"

if ! pgrep -f "cont_guard.sh" >/dev/null 2>&1; then
  setsid nohup bash scripts/reproduce/cont_guard.sh >/dev/null 2>&1 &
fi

mkdir -p outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/logs
"$PY" -u scripts/train/run_medical_manifest.py \
  --dataset acdc --labeled-ratio 0.01 --gpu 1 \
  --output-dir outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/acdc_1pct \
  --labeled-prompt-mode ifp --labeled-batch-probability 0.7 \
  --train-prompt-dropout 0.1 --teacher-weight 0.1 \
  --anchor-weight 0 --contrast-weight 0 \
  --batch-size 4 --val-batch-size 16 --epochs 10 --seed 1337 \
  --alignment-epochs 1 --alignment-seed 1337 \
  > outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/logs/acdc.log 2>&1
echo "[$(date '+%F %T')] acdc 1pct rc=$?"
