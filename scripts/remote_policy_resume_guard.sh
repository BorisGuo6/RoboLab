#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:?set RUN_STAMP to the marathon run identifier}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-5400}"
COSMOS3_TASK_TIMEOUT_SECONDS="${COSMOS3_TASK_TIMEOUT_SECONDS:-$TASK_TIMEOUT_SECONDS}"
DREAMZERO_TASK_TIMEOUT_SECONDS="${DREAMZERO_TASK_TIMEOUT_SECONDS:-14400}"
GR00T_TASK_TIMEOUT_SECONDS="${GR00T_TASK_TIMEOUT_SECONDS:-$TASK_TIMEOUT_SECONDS}"
POST_REPAIR_ENABLED="${POST_REPAIR_ENABLED:-1}"
REMOTE_REPAIR_POLICY_ORDER="${REMOTE_REPAIR_POLICY_ORDER:-cosmos3 dreamzero gr00t}"
SUCCESS_POLICIES="${SUCCESS_POLICIES:-pi05 pi0 pi0_fast paligemma paligemma_fast cosmos3 dreamzero gr00t}"
MAX_REPAIR_PASSES="${MAX_REPAIR_PASSES:-0}"
MARATHON_LOG="${MARATHON_LOG:?set MARATHON_LOG to the active marathon log}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
MAX_RESTARTS="${MAX_RESTARTS:-3}"

mkdir -p "$LOG_DIR"

ts() {
    date '+%F %T'
}

marathon_running() {
    pgrep -f '^bash ./scripts/run_remote_policy_marathon.sh$' >/dev/null
}

marathon_complete() {
    grep -q 'marathon complete' "$MARATHON_LOG" 2>/dev/null && return 0
    find "$LOG_DIR" -maxdepth 1 -type f -name "*${RUN_STAMP}*.log" -print0 2>/dev/null \
        | xargs -0 grep -l 'marathon complete' >/dev/null 2>&1
}

restart_count=0
echo "[$(ts)] resume guard start; watching $MARATHON_LOG"

while true; do
    if marathon_complete; then
        echo "[$(ts)] marathon already complete; guard exiting"
        exit 0
    fi

    if marathon_running; then
        sleep 60
        continue
    fi

    if (( restart_count >= MAX_RESTARTS )); then
        echo "[$(ts)] restart limit reached ($MAX_RESTARTS); guard exiting"
        exit 1
    fi

    restart_count=$((restart_count + 1))
    restart_log="$LOG_DIR/resume_remote_${RUN_STAMP}_$(date '+%H%M%S')_${restart_count}.log"
    echo "[$(ts)] marathon not running and not complete; restart #$restart_count -> $restart_log"
    setsid -f env \
        RUN_STAMP="$RUN_STAMP" \
        VIDEO_MODE="$VIDEO_MODE" \
        RENDERING_MODE="$RENDERING_MODE" \
        NUM_ENVS="$NUM_ENVS" \
        NUM_RUNS="$NUM_RUNS" \
        TASK_TIMEOUT_SECONDS="$TASK_TIMEOUT_SECONDS" \
        COSMOS3_TASK_TIMEOUT_SECONDS="$COSMOS3_TASK_TIMEOUT_SECONDS" \
        DREAMZERO_TASK_TIMEOUT_SECONDS="$DREAMZERO_TASK_TIMEOUT_SECONDS" \
        GR00T_TASK_TIMEOUT_SECONDS="$GR00T_TASK_TIMEOUT_SECONDS" \
        POST_REPAIR_ENABLED="$POST_REPAIR_ENABLED" \
        REMOTE_REPAIR_POLICY_ORDER="$REMOTE_REPAIR_POLICY_ORDER" \
        SUCCESS_POLICIES="$SUCCESS_POLICIES" \
        MAX_REPAIR_PASSES="$MAX_REPAIR_PASSES" \
        bash ./scripts/run_remote_policy_marathon.sh >> "$restart_log" 2>&1 < /dev/null

    sleep 300
done
