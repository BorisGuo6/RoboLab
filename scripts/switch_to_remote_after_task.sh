#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TASK="${TASK:?set TASK to the current task name to wait for}"
SUMMARY="${SUMMARY:?set SUMMARY to the current policy summary TSV}"
OPENPI_PID_FILE="${OPENPI_PID_FILE:?set OPENPI_PID_FILE to the active OpenPI pid file}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-5400}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
LOG_FILE="$LOG_DIR/switch_to_remote_${RUN_STAMP}.log"
PID_FILE="$LOG_DIR/switch_to_remote_${RUN_STAMP}.pid"

mkdir -p "$LOG_DIR"
echo "$$" > "$PID_FILE"
echo "[$(date '+%F %T')] waiting for $TASK in $SUMMARY" >> "$LOG_FILE"

while true; do
    if [[ -f "$SUMMARY" ]] && awk -F'\t' -v task="$TASK" 'NR > 1 && $1 == task { found=1 } END { exit(found ? 0 : 1) }' "$SUMMARY"; then
        break
    fi
    sleep 30
done

echo "[$(date '+%F %T')] $TASK recorded; stopping OpenPI group" >> "$LOG_FILE"
if [[ -f "$OPENPI_PID_FILE" ]]; then
    openpi_pid="$(cat "$OPENPI_PID_FILE" 2>/dev/null || true)"
    if [[ -n "${openpi_pid:-}" ]] && kill -0 "$openpi_pid" 2>/dev/null; then
        pgid="$(ps -o pgid= -p "$openpi_pid" | tr -d ' ')"
        if [[ -n "$pgid" ]]; then
            kill -TERM -- "-$pgid" 2>/dev/null || true
            sleep 15
            kill -KILL -- "-$pgid" 2>/dev/null || true
        fi
    fi
fi

echo "[$(date '+%F %T')] starting remote policy marathon" >> "$LOG_FILE"
exec env \
    RUN_STAMP="$RUN_STAMP" \
    VIDEO_MODE="$VIDEO_MODE" \
    RENDERING_MODE="$RENDERING_MODE" \
    NUM_ENVS=1 \
    NUM_RUNS=1 \
    TASK_TIMEOUT_SECONDS="$TASK_TIMEOUT_SECONDS" \
    ./scripts/run_remote_policy_marathon.sh >> "$LOG_FILE" 2>&1
