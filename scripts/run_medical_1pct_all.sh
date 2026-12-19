#!/usr/bin/env bash
# Start both DuetSAM 1%-medical queues detached.
set +e
unset LD_LIBRARY_PATH
ROOT=/datanas01/nas01/Student-home/2024U/YBC
cd "$ROOT/DuetSAM" || exit 1
L=output_current/medical_acdc_jsrt_busi_1pct_seed1337/logs
mkdir -p "$L"

setsid nohup bash scripts/run_medical_1pct_gpu0.sh > "$L/queue_gpu0.log" 2>&1 < /dev/null &
echo "gpu0 pid=$!"
setsid nohup bash scripts/run_medical_1pct_gpu1.sh > "$L/queue_gpu1.log" 2>&1 < /dev/null &
echo "gpu1 pid=$!"
sleep 1
