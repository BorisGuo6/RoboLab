#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:?set RUN_STAMP to the marathon run identifier}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
REMOTE="${REMOTE:?set REMOTE to user@policy-server}"
SSH_PORT="${SSH_PORT:-22}"
DREAMZERO_REMOTE_PORT="${DREAMZERO_REMOTE_PORT:-5000}"
GRACE_SECONDS="${GRACE_SECONDS:-1200}"
FORCE_RESUME_AFTER_COSMOS="${FORCE_RESUME_AFTER_COSMOS:-0}"

ts() {
    date '+%F %T'
}

logs_with_stamp() {
    find "$LOG_DIR" -maxdepth 1 -type f -name "*${RUN_STAMP}*.log" -print0 2>/dev/null
}

any_log_has() {
    local pattern="$1"
    logs_with_stamp | xargs -0 grep -q "$pattern" 2>/dev/null
}

remote_port_open() {
    ssh -p "$SSH_PORT" "$REMOTE" "python3 - '$DREAMZERO_REMOTE_PORT' <<'PY'
import sys

port_hex = f'{int(sys.argv[1]):04X}'
for name in ('/proc/net/tcp', '/proc/net/tcp6'):
    try:
        lines = open(name).read().splitlines()[1:]
    except OSError:
        continue
    for line in lines:
        parts = line.split()
        if len(parts) >= 4 and parts[1].rsplit(':', 1)[-1].upper() == port_hex and parts[3] == '0A':
            raise SystemExit(0)
raise SystemExit(1)
PY"
}

remote_dreamzero_process_running() {
    ssh -p "$SSH_PORT" "$REMOTE" "pgrep -f '[s]ocket_test_optimized_AR.py.*--port ${DREAMZERO_REMOTE_PORT}' >/dev/null"
}

marathon_pgid() {
    ps -eo pid,pgid,cmd | awk '$0 ~ /^ *[0-9]+ +[0-9]+ bash \\.\\/scripts\\/run_remote_policy_marathon\\.sh$/ {print $2; exit}'
}

cosmos_done_seen_at=0
echo "[$(ts)] dreamzero transition guard start"

while true; do
    if any_log_has "marathon complete"; then
        echo "[$(ts)] marathon complete; guard exiting"
        exit 0
    fi

    if any_log_has "finished dreamzero batch: alltasks_dreamzero_remote_${RUN_STAMP}"; then
        echo "[$(ts)] dreamzero batch finished; guard exiting"
        exit 0
    fi

    if any_log_has "finished cosmos3 batch: alltasks_cosmos3_remote_${RUN_STAMP}"; then
        if (( cosmos_done_seen_at == 0 )); then
            cosmos_done_seen_at=$(date +%s)
            echo "[$(ts)] cosmos3 batch finished; watching DreamZero startup"
        fi

        if [[ "$FORCE_RESUME_AFTER_COSMOS" == "1" ]]; then
            pgid="$(marathon_pgid || true)"
            if [[ -n "$pgid" ]]; then
                echo "[$(ts)] forcing patched resume after cosmos3 batch; terminating marathon process group $pgid"
                kill -TERM -- "-$pgid" || true
                sleep 20
                kill -KILL -- "-$pgid" 2>/dev/null || true
            else
                echo "[$(ts)] no marathon process group found for forced resume; guard exiting"
            fi
            exit 0
        fi

        if remote_port_open || remote_dreamzero_process_running; then
            echo "[$(ts)] DreamZero startup is active; guard exiting"
            exit 0
        fi

        now=$(date +%s)
        if (( now - cosmos_done_seen_at >= GRACE_SECONDS )); then
            pgid="$(marathon_pgid || true)"
            if [[ -n "$pgid" ]]; then
                echo "[$(ts)] DreamZero did not start within ${GRACE_SECONDS}s; terminating marathon process group $pgid for patched resume"
                kill -TERM -- "-$pgid" || true
                sleep 20
                kill -KILL -- "-$pgid" 2>/dev/null || true
            else
                echo "[$(ts)] no marathon process group found; guard exiting"
            fi
            exit 0
        fi
    fi

    if any_log_has "starting dreamzero batch: alltasks_dreamzero_remote_${RUN_STAMP}"; then
        echo "[$(ts)] dreamzero batch started; guard exiting"
        exit 0
    fi

    sleep 60
done
