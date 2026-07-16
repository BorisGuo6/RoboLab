#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

POLICY="${POLICY:-pi05}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
KIT_ARGS="${KIT_ARGS:-}"
DEVICE="${DEVICE:-cpu}"
PORT="${PORT:-8020}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
TASKS="${TASKS:-}"
TASK_LIMIT="${TASK_LIMIT:-}"
SKIP_EXISTING_SUCCESS="${SKIP_EXISTING_SUCCESS:-1}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-0}"
RUN_PREFIX="${RUN_PREFIX:-real_${POLICY}_reuse_$(date +%Y%m%d_%H%M%S)}"
PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
OPENPI_DIR="${OPENPI_DIR:-$ROOT/xuningy-openpi}"
PYTHON_OPENPI="${PYTHON_OPENPI:-$OPENPI_DIR/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/real_policy}"
DASHBOARD_DIR="${DASHBOARD_DIR:-$ROOT/output_dashboard}"
TASK_LIST="$LOG_DIR/${RUN_PREFIX}_tasks.txt"
SUMMARY="$LOG_DIR/${RUN_PREFIX}_summary.tsv"

case "$POLICY" in
    pi05)
        CONFIG="${CONFIG:-pi05_droid_jointpos}"
        CHECKPOINT="${CHECKPOINT:-$HOME/.cache/openpi/openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris}"
        OPEN_LOOP_HORIZON="${OPEN_LOOP_HORIZON:-15}"
        ;;
    pi0)
        CONFIG="${CONFIG:-pi0_droid_jointpos}"
        CHECKPOINT="${CHECKPOINT:-$HOME/.cache/openpi/openpi-assets-simeval/pi0_droid_jointpos}"
        OPEN_LOOP_HORIZON="${OPEN_LOOP_HORIZON:-10}"
        ;;
    pi0_fast)
        CONFIG="${CONFIG:-pi0_fast_droid_jointpos}"
        CHECKPOINT="${CHECKPOINT:-$HOME/.cache/openpi/openpi-assets-simeval/pi0_fast_droid_jointpos}"
        OPEN_LOOP_HORIZON="${OPEN_LOOP_HORIZON:-10}"
        ;;
    paligemma)
        CONFIG="${CONFIG:-paligemma_binning_droid_jointpos}"
        CHECKPOINT="${CHECKPOINT:-$HOME/.cache/openpi/openpi-assets-simeval/paligemma_binning_droid_jointpos}"
        OPEN_LOOP_HORIZON="${OPEN_LOOP_HORIZON:-15}"
        ;;
    *)
        echo "unsupported POLICY=$POLICY" >&2
        exit 2
        ;;
esac

if [[ ! -x "$PYTHON_ROBOLAB" ]]; then
    echo "missing RoboLab python: $PYTHON_ROBOLAB" >&2
    exit 1
fi
if [[ ! -x "$PYTHON_OPENPI" ]]; then
    echo "missing OpenPI python: $PYTHON_OPENPI" >&2
    exit 1
fi
if [[ ! -d "$CHECKPOINT" ]]; then
    echo "missing checkpoint: $CHECKPOINT" >&2
    exit 1
fi

mkdir -p "$LOG_DIR" "$DASHBOARD_DIR"

if [[ -n "$TASKS" ]]; then
    tr ' ' '\n' <<< "$TASKS" | sed '/^$/d' > "$TASK_LIST"
else
    "$PYTHON_ROBOLAB" - <<'PY' > "$TASK_LIST"
import json
from pathlib import Path

for row in sorted(json.loads(Path("robolab/tasks/_metadata/task_metadata.json").read_text()), key=lambda x: x["task_name"]):
    print(row["task_name"])
PY
fi

if [[ -n "$TASK_LIMIT" ]]; then
    head -n "$TASK_LIMIT" "$TASK_LIST" > "$TASK_LIST.tmp"
    mv "$TASK_LIST.tmp" "$TASK_LIST"
fi

port_open() {
    "$PYTHON_ROBOLAB" - "$PORT" <<'PY'
import socket
import sys

s = socket.socket()
s.settimeout(1.0)
raise SystemExit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

has_success() {
    "$PYTHON_ROBOLAB" - "$1" "$2" "$3" <<'PY'
import json
import sys
from pathlib import Path

task, policy, video_mode = sys.argv[1:4]

def media_ok(run_dir: Path) -> bool:
    if video_mode == "none":
        return True
    mp4s = [p for p in run_dir.rglob("*.mp4") if p.is_file() and p.stat().st_size > 100_000]
    has_viewport = any(p.name.endswith("_viewport.mp4") for p in mp4s)
    has_sensor = any(not p.name.endswith("_viewport.mp4") for p in mp4s)
    if video_mode == "viewport":
        return has_viewport
    if video_mode == "all":
        return has_viewport and has_sensor
    if video_mode == "sensor":
        return has_sensor
    return False

for root in [Path("output"), Path("output_failed_archive")]:
    if not root.exists():
        continue
    for result in root.rglob("episode_results.jsonl"):
        for line in result.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                row.get("policy") == policy
                and row.get("success") is True
                and (row.get("env_name") == task or row.get("task_name") == task)
                and media_ok(result.parent)
            ):
                print(result.parent.name)
                raise SystemExit(0)
raise SystemExit(1)
PY
}

write_result_row() {
    "$PYTHON_ROBOLAB" - "$1" "$2" "$3" <<'PY'
import json
import sys
from pathlib import Path

run_name, task, policy = sys.argv[1:4]
result = Path("output") / run_name / "episode_results.jsonl"
status = "missing_result"
success = ""
step = ""
score = ""
reason = ""
if result.exists():
    status = "episode_recorded"
    for line in result.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("env_name") == task or row.get("task_name") == task:
            success = str(row.get("success")).lower()
            step = str(row.get("episode_step", ""))
            score = str(row.get("score", ""))
            reason = str(row.get("reason", "")).replace("\t", " ")
            break
print(f"{task}\t{policy}\t{status}\t{success}\t{step}\t{score}\toutput/{run_name}\t{reason}")
PY
}

SERVER_LOG="$LOG_DIR/${RUN_PREFIX}_server.log"
server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
        pkill -TERM -P "$server_pid" 2>/dev/null || true
        kill -TERM "$server_pid" 2>/dev/null || true
        sleep 2
        pkill -KILL -P "$server_pid" 2>/dev/null || true
        kill -KILL "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if port_open; then
    echo "port $PORT is already open; choose another PORT for this reusable $POLICY server" >&2
    exit 1
fi

(
    cd "$OPENPI_DIR"
    env PATH="$HOME/.local/bin:$PATH" \
        PYTHONUNBUFFERED=1 \
        JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-cpu}" \
        JAX_PLATFORMS="${JAX_PLATFORMS:-${JAX_PLATFORM_NAME:-cpu}}" \
        "$PYTHON_OPENPI" scripts/serve_policy.py \
            --port "$PORT" policy:checkpoint \
            --policy.config="$CONFIG" \
            --policy.dir="$CHECKPOINT"
) > "$SERVER_LOG" 2>&1 &
server_pid="$!"

for _ in $(seq 1 180); do
    if port_open; then
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "policy server exited early; see $SERVER_LOG" >&2
        exit 1
    fi
    sleep 2
done

if ! port_open; then
    echo "policy server did not become ready on port $PORT; see $SERVER_LOG" >&2
    exit 1
fi

printf "task\tpolicy\tstatus\tsuccess\tepisode_step\tscore\trun_dir\treason\n" > "$SUMMARY"
echo "SERVER_PID=$server_pid PORT=$PORT SERVER_LOG=$SERVER_LOG SUMMARY=$SUMMARY"

while IFS= read -r task; do
    [[ -n "$task" ]] || continue
    if [[ "$SKIP_EXISTING_SUCCESS" == "1" ]] && existing="$(has_success "$task" "$POLICY" "$VIDEO_MODE")"; then
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$task" "existing" "skipped_existing_success" "true" "" "" "$existing" "" >> "$SUMMARY"
        echo "SKIP existing success: $task ($existing)"
        continue
    fi

    run_name="${RUN_PREFIX}_${task}"
    echo "TASK=$task RUN_NAME=$run_name"
    cmd=(
        env
        REUSE_SERVER=1
        PORT="$PORT"
        DEVICE="$DEVICE"
        RUN_NAME="$run_name"
        POLICY="$POLICY"
        VIDEO_MODE="$VIDEO_MODE"
        RENDERING_MODE="$RENDERING_MODE"
        KIT_ARGS="$KIT_ARGS"
        OPEN_LOOP_HORIZON="$OPEN_LOOP_HORIZON"
        NUM_ENVS="$NUM_ENVS"
        NUM_RUNS="$NUM_RUNS"
        scripts/run_real_policy_task.sh "$task" "$POLICY"
    )
    set +e
    if [[ "$TASK_TIMEOUT_SECONDS" != "0" ]]; then
        timeout --kill-after=30s "$TASK_TIMEOUT_SECONDS" "${cmd[@]}"
    else
        "${cmd[@]}"
    fi
    code="$?"
    set -e
    write_result_row "$run_name" "$task" "$POLICY" >> "$SUMMARY"
    echo "TASK_DONE=$task exit=$code"
done < "$TASK_LIST"

echo "SUMMARY=$SUMMARY"
