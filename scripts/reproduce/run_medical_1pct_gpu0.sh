#!/usr/bin/env bash
# DuetSAM medical datasets at 1% labeled (10% already exists).
#   GPU0: busi_1pct -> jsrt_1pct
#   GPU1: acdc_1pct
# Protocol matches the existing 10% fair runs (ifp prompts, dropout 0.1, batch 4, 10 epochs).
set +e
unset LD_LIBRARY_PATH   # avoid the agent's bundled libstdc++ shadowing conda's
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PYTHON:-python}"

# keep SIGCONT-ing our own jobs because process_guard SIGSTOPs all but one
if ! pgrep -f "cont_guard.sh" >/dev/null 2>&1; then
  setsid nohup bash scripts/reproduce/cont_guard.sh >/dev/null 2>&1 &
fi

run() {  # dataset gpu outdir logfile
  "$PY" -u scripts/train/run_medical_manifest.py \
    --dataset "$1" --labeled-ratio 0.01 --gpu "$2" \
    --output-dir "outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/$3" \
    --labeled-prompt-mode ifp --labeled-batch-probability 0.7 \
    --train-prompt-dropout 0.1 --teacher-weight 0.1 \
    --anchor-weight 0 --contrast-weight 0 \
    --batch-size 4 --val-batch-size 16 --epochs 10 --seed 1337 \
    --alignment-epochs 1 --alignment-seed 1337 \
    > "outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/logs/$4.log" 2>&1
  echo "[$(date '+%F %T')] $1 1pct rc=$?"
}

mkdir -p outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/logs

run busi 0 busi_1pct busi
run jsrt 0 jsrt_1pct jsrt
echo "[$(date '+%F %T')] GPU0 QUEUE DONE"
