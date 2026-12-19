#!/usr/bin/env bash
# DuetSAM medical re-runs with 50 epochs (was 10) for BUSI/ACDC/JSRT at 1% and 10%.
# Waits until CPC finishing work is completely done, then runs two streams.
set +e
unset LD_LIBRARY_PATH
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PYTHON:-python}"
OUT=outputs/legacy/medical_acdc_jsrt_busi_50ep_seed1337
LOGS=$OUT/logs
mkdir -p "$LOGS"

# wait for the CPC stream AND its post-processing (jsrt_1pct retry + evals)
for i in $(seq 1 720); do
  pgrep -f "run_sam_medical_stream.sh cpac cpc" >/dev/null 2>&1 && { sleep 180; continue; }
  pgrep -f "cpc_finish.sh" >/dev/null 2>&1 && { sleep 180; continue; }
  pgrep -f "train_cpc_2d.py" >/dev/null 2>&1 && { sleep 180; continue; }
  break
done
echo "[$(date '+%F %T')] GPU free, starting DuetSAM 50-epoch medical runs" >> "$LOGS/queue.log"

if ! pgrep -f "cont_guard.sh" >/dev/null 2>&1; then
  setsid nohup bash scripts/reproduce/cont_guard.sh >/dev/null 2>&1 &
fi

run_one() {  # dataset ratio gpu tag
  echo "START $4 $(date '+%F %T')" >> "$LOGS/queue.log"
  "$PY" -u scripts/train/run_medical_manifest.py \
    --dataset "$1" --labeled-ratio "$2" --gpu "$3" \
    --output-dir "$OUT/$4" \
    --labeled-prompt-mode ifp --labeled-batch-probability 0.7 \
    --train-prompt-dropout 0.1 --teacher-weight 0.1 \
    --anchor-weight 0 --contrast-weight 0 \
    --batch-size 4 --val-batch-size 16 --epochs 50 --seed 1337 \
    --alignment-epochs 1 --alignment-seed 1337 \
    > "$LOGS/$4.log" 2>&1
  echo "END   $4 rc=$? $(date '+%F %T')" >> "$LOGS/queue.log"
}

# GPU0: BUSI (1%, 10%) then JSRT (1%, 10%)
(
  run_one busi 0.01 0 busi_1pct
  run_one busi 0.10 0 busi_10pct
  run_one jsrt 0.01 0 jsrt_1pct
  run_one jsrt 0.10 0 jsrt_10pct
  echo "[$(date '+%F %T')] GPU0 QUEUE DONE" >> "$LOGS/queue.log"
) &
echo "gpu0 pid=$!"

# GPU1: ACDC (1%, 10%)
(
  run_one acdc 0.01 1 acdc_1pct
  run_one acdc 0.10 1 acdc_10pct
  echo "[$(date '+%F %T')] GPU1 QUEUE DONE" >> "$LOGS/queue.log"
) &
echo "gpu1 pid=$!"
wait
echo "[$(date '+%F %T')] DUETSAM 50EP ALL DONE" >> "$LOGS/queue.log"
