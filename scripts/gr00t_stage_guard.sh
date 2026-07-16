#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:?set RUN_STAMP to the marathon run identifier}"
MARATHON_LOG="${MARATHON_LOG:?set MARATHON_LOG to the active marathon log}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
REMOTE="${REMOTE:?set REMOTE to user@policy-server}"
SSH_PORT="${SSH_PORT:-22}"
REMOTE_BASE="${REMOTE_BASE:-/root/remote_robolab}"
REMOTE_HF_HOME="${REMOTE_HF_HOME:-$REMOTE_BASE/hf-cache}"
GR00T_REMOTE_PORT="${GR00T_REMOTE_PORT:-5555}"
DREAMZERO_REMOTE_PORT="${DREAMZERO_REMOTE_PORT:-5000}"

ts() {
    date '+%F %T'
}

dreamzero_finished() {
    grep -q "finished dreamzero batch: alltasks_dreamzero_remote_${RUN_STAMP}" "$MARATHON_LOG" 2>/dev/null && return 0
    find "$LOG_DIR" -maxdepth 1 -type f -name "*${RUN_STAMP}*.log" -print0 2>/dev/null \
        | xargs -0 grep -l "finished dreamzero batch: alltasks_dreamzero_remote_${RUN_STAMP}" >/dev/null 2>&1
}

echo "[$(ts)] guard start; waiting for dreamzero batch in $MARATHON_LOG"
while ! dreamzero_finished; do
    sleep 60
done

echo "[$(ts)] dreamzero finished; waiting for DreamZero server teardown"
for _ in $(seq 1 120); do
    if ! ssh -p "$SSH_PORT" "$REMOTE" "pgrep -f '[s]ocket_test_optimized_AR.py.*--port ${DREAMZERO_REMOTE_PORT}' >/dev/null"; then
        break
    fi
    sleep 2
done

echo "[$(ts)] starting corrected gr00t server"
ssh -p "$SSH_PORT" "$REMOTE" \
    "pkill -f '[r]un_gr00t_server.py.*--port ${GR00T_REMOTE_PORT}' || true; sleep 5; cd '${REMOTE_BASE}/Isaac-GR00T' && setsid -f env HF_HOME='${REMOTE_HF_HOME}' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path '${REMOTE_BASE}/models/GR00T-N1.7-DROID' --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT --use-sim-policy-wrapper --host 127.0.0.1 --port '${GR00T_REMOTE_PORT}' > '${REMOTE_BASE}/logs/gr00t_server_${RUN_STAMP}.log' 2>&1 < /dev/null"
echo "[$(ts)] corrected gr00t launch command sent"
