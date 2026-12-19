#!/usr/bin/env bash
# Start both DuetSAM 1%-medical queues detached.
set +e
unset LD_LIBRARY_PATH
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
L=outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/logs
mkdir -p "$L"

setsid nohup bash scripts/reproduce/run_medical_1pct_gpu0.sh > "$L/queue_gpu0.log" 2>&1 < /dev/null &
echo "gpu0 pid=$!"
setsid nohup bash scripts/reproduce/run_medical_1pct_gpu1.sh > "$L/queue_gpu1.log" 2>&1 < /dev/null &
echo "gpu1 pid=$!"
sleep 1
