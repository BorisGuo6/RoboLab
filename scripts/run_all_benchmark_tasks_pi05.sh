#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${PORT:-8010}"
POLICY="${POLICY:-pi05}"
PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
PYTHON_OPENPI="${PYTHON_OPENPI:-$ROOT/xuningy-openpi/.venv/bin/python}"
OPENPI_DIR="${OPENPI_DIR:-$ROOT/xuningy-openpi}"
CHECKPOINT="${CHECKPOINT:-$HOME/.cache/openpi/openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris}"
CONFIG="${CONFIG:-pi05_droid_jointpos}"
RUN_PREFIX="${RUN_PREFIX:-alltasks_pi05}"
VIDEO_MODE="${VIDEO_MODE:-none}"
TASK_LIMIT="${TASK_LIMIT:-}"

LOG_DIR="$ROOT/run_logs/all_tasks"
TASK_LIST="$LOG_DIR/benchmark_tasks.txt"
SUMMARY="$LOG_DIR/${RUN_PREFIX}_summary.tsv"
SERVER_LOG="$LOG_DIR/${RUN_PREFIX}_server.log"
mkdir -p "$LOG_DIR"

"$PYTHON_ROBOLAB" - <<'PY' > "$TASK_LIST"
import json
from pathlib import Path

metadata = Path("robolab/tasks/_metadata/task_metadata.json")
tasks = json.loads(metadata.read_text())
for row in sorted(tasks, key=lambda x: x["task_name"]):
    print(row["task_name"])
PY

if [[ -n "$TASK_LIMIT" ]]; then
    head -n "$TASK_LIMIT" "$TASK_LIST" > "$TASK_LIST.tmp"
    mv "$TASK_LIST.tmp" "$TASK_LIST"
fi

server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if ! "$PYTHON_ROBOLAB" - <<PY
import socket
s = socket.socket()
s.settimeout(1.0)
raise SystemExit(0 if s.connect_ex(("127.0.0.1", $PORT)) == 0 else 1)
PY
then
    (
        cd "$OPENPI_DIR"
        env PATH="$HOME/.local/bin:$PATH" \
            PYTHONUNBUFFERED=1 \
            JAX_PLATFORM_NAME=cpu \
            JAX_PLATFORMS=cpu \
            "$PYTHON_OPENPI" scripts/serve_policy.py \
                --port "$PORT" policy:checkpoint \
                --policy.config="$CONFIG" \
                --policy.dir="$CHECKPOINT"
    ) > "$SERVER_LOG" 2>&1 &
    server_pid="$!"
fi

for _ in $(seq 1 180); do
    if "$PYTHON_ROBOLAB" - <<PY
import socket
s = socket.socket()
s.settimeout(1.0)
raise SystemExit(0 if s.connect_ex(("127.0.0.1", $PORT)) == 0 else 1)
PY
    then
        break
    fi
    sleep 2
done

if ! "$PYTHON_ROBOLAB" - <<PY
import socket
s = socket.socket()
s.settimeout(1.0)
raise SystemExit(0 if s.connect_ex(("127.0.0.1", $PORT)) == 0 else 1)
PY
then
    echo "policy server did not become ready on port $PORT" >&2
    exit 1
fi

printf "task\tstatus\tsuccess\tepisode_step\trun_dir\tlog\n" > "$SUMMARY"

while IFS= read -r task; do
    [[ -n "$task" ]] || continue
    run_name="${RUN_PREFIX}_${task}"
    log_file="$LOG_DIR/${run_name}.log"

    if "$PYTHON_ROBOLAB" - "$run_name" "$task" <<'PY'
import json
import sys
from pathlib import Path

run_name, task = sys.argv[1:3]
result = Path("output") / run_name / "episode_results.jsonl"
if not result.exists():
    raise SystemExit(1)
for line in result.read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("env_name") == task and row.get("success") is True:
        raise SystemExit(0)
raise SystemExit(1)
PY
    then
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$task" "skipped_existing_success" "true" "" "output/$run_name" "$log_file" >> "$SUMMARY"
        continue
    fi

    set +e
    env PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=Y TERM=xterm \
        "$PYTHON_ROBOLAB" policies/pi0_family/run.py \
            --policy "$POLICY" \
            --task "$task" \
            --num-envs 1 \
            --num-runs 1 \
            --video-mode "$VIDEO_MODE" \
            --enable-subtask \
            --remote-host 127.0.0.1 \
            --remote-port "$PORT" \
            --headless \
            --output-folder-name "$run_name" \
        > "$log_file" 2>&1
    exit_code="$?"
    set -e

    "$PYTHON_ROBOLAB" - "$run_name" "$task" "$exit_code" "$log_file" <<'PY' >> "$SUMMARY"
import json
import sys
from pathlib import Path

run_name, task, exit_code, log_file = sys.argv[1:5]
result = Path("output") / run_name / "episode_results.jsonl"
success = ""
step = ""
status = "process_exit_" + exit_code
if result.exists():
    for line in result.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("env_name") == task:
            success = str(bool(row.get("success"))).lower()
            step = str(row.get("episode_step", ""))
            status = "episode_recorded"
            break
print(f"{task}\t{status}\t{success}\t{step}\toutput/{run_name}\t{log_file}")
PY
done < "$TASK_LIST"
