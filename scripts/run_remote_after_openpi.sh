#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-5400}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
PID_FILE="$LOG_DIR/remote_after_openpi_${RUN_STAMP}.pid"
LOG_FILE="$LOG_DIR/remote_after_openpi_${RUN_STAMP}.log"

mkdir -p "$LOG_DIR"
echo "$$" > "$PID_FILE"
echo "[$(date '+%F %T')] waiting for OpenPI local rollout to finish" >> "$LOG_FILE"

while pgrep -f 'run_openpi_viewport_marathon|run_real_policy_reuse_server_batch.sh|run_real_policy_task.sh|policies/pi0_family/run.py' >/dev/null; do
    sleep 300
done

echo "[$(date '+%F %T')] OpenPI finished; starting remote policy marathon" >> "$LOG_FILE"
exec env \
    RUN_STAMP="$RUN_STAMP" \
    VIDEO_MODE="$VIDEO_MODE" \
    RENDERING_MODE="$RENDERING_MODE" \
    NUM_ENVS="$NUM_ENVS" \
    NUM_RUNS="$NUM_RUNS" \
    TASK_TIMEOUT_SECONDS="$TASK_TIMEOUT_SECONDS" \
    ./scripts/run_remote_policy_marathon.sh >> "$LOG_FILE" 2>&1
