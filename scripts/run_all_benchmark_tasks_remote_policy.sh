#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

POLICY="${POLICY:-gr00t}"
REMOTE_HOST="${REMOTE_HOST:-127.0.0.1}"
REMOTE_PORT="${REMOTE_PORT:-5555}"
PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
RUN_PREFIX="${RUN_PREFIX:-alltasks_${POLICY}}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
KIT_ARGS="${KIT_ARGS:-}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
INSTRUCTION_TYPE="${INSTRUCTION_TYPE:-default}"
TASK_LIMIT="${TASK_LIMIT:-}"
TASKS="${TASKS:-}"
TASK_LIST_FILE="${TASK_LIST_FILE:-}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-0}"
LINK_DASHBOARD="${LINK_DASHBOARD:-1}"
SKIP_EXISTING_RESULTS="${SKIP_EXISTING_RESULTS:-0}"
GPU_CRASH_WATCHDOG="${GPU_CRASH_WATCHDOG:-1}"

case "$POLICY" in
    gr00t)
        RUNNER="policies/gr00t/run.py"
        ;;
    cosmos3)
        RUNNER="policies/cosmos3/run.py"
        ;;
    dreamzero)
        RUNNER="policies/dreamzero/run.py"
        ;;
    *)
        echo "unsupported POLICY=$POLICY; expected gr00t, cosmos3, or dreamzero" >&2
        exit 2
        ;;
esac

LOG_DIR="$ROOT/run_logs/all_tasks_remote"
TASK_LIST="$LOG_DIR/${RUN_PREFIX}_tasks.txt"
SUMMARY="$LOG_DIR/${RUN_PREFIX}_summary.tsv"
mkdir -p "$LOG_DIR"

if [[ -n "$TASK_LIST_FILE" ]]; then
    cp "$TASK_LIST_FILE" "$TASK_LIST"
elif [[ -n "$TASKS" ]]; then
    printf "%s\n" $TASKS > "$TASK_LIST"
else
    "$PYTHON_ROBOLAB" - <<'PY' > "$TASK_LIST"
import json
from pathlib import Path

tasks = json.loads(Path("robolab/tasks/_metadata/task_metadata.json").read_text())
for row in sorted(tasks, key=lambda x: x["task_name"]):
    print(row["task_name"])
PY
fi

if [[ -n "$TASK_LIMIT" ]]; then
    head -n "$TASK_LIMIT" "$TASK_LIST" > "$TASK_LIST.tmp"
    mv "$TASK_LIST.tmp" "$TASK_LIST"
fi

printf "task\tstatus\tsuccess\tepisode_step\trun_dir\tlog\n" > "$SUMMARY"

run_with_watchdog() {
    local log_file="$1"
    local timeout_seconds="$2"
    local run_name="$3"
    shift 3

    "$@" > "$log_file" 2>&1 &
    local child_pid="$!"
    local start_ts
    start_ts="$(date +%s)"
    local gpu_crash=0
    local timed_out=0
    local linked_dashboard=0

    while kill -0 "$child_pid" 2>/dev/null; do
        if [[ "$LINK_DASHBOARD" == "1" && "$linked_dashboard" == "0" && -d "$ROOT/output/$run_name" ]]; then
            ln -sfn "$ROOT/output/$run_name" "$ROOT/output_dashboard/$run_name"
            linked_dashboard=1
        fi

        if [[ "$GPU_CRASH_WATCHDOG" == "1" && -f "$log_file" ]] && \
            grep -Eiq 'GPU crash|ERROR_DEVICE_LOST|device lost|A GPU crash occurred' "$log_file"; then
            gpu_crash=1
            printf "\n[watchdog] GPU crash detected; terminating task process group %s\n" "$child_pid" >> "$log_file"
            break
        fi

        if [[ "$timeout_seconds" != "0" ]]; then
            local now_ts
            now_ts="$(date +%s)"
            if (( now_ts - start_ts >= timeout_seconds )); then
                timed_out=1
                printf "\n[watchdog] task timeout after %ss; terminating task process group %s\n" "$timeout_seconds" "$child_pid" >> "$log_file"
                break
            fi
        fi

        sleep 5
    done

    if kill -0 "$child_pid" 2>/dev/null; then
        pkill -TERM -P "$child_pid" 2>/dev/null || true
        kill -TERM "$child_pid" 2>/dev/null || true
        sleep 10
    fi
    if kill -0 "$child_pid" 2>/dev/null; then
        pkill -KILL -P "$child_pid" 2>/dev/null || true
        kill -KILL "$child_pid" 2>/dev/null || true
    fi

    wait "$child_pid"
    local exit_code="$?"
    if [[ "$gpu_crash" == "1" ]]; then
        return 137
    fi
    if [[ "$timed_out" == "1" ]]; then
        return 124
    fi
    return "$exit_code"
}

while IFS= read -r task; do
    [[ -n "$task" ]] || continue
    run_name="${RUN_PREFIX}_${task}"
    log_file="$LOG_DIR/${run_name}.log"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting $POLICY $task -> $run_name"

    if "$PYTHON_ROBOLAB" - "$run_name" "$task" "$POLICY" "$VIDEO_MODE" <<'PY'
import json
import sys
from pathlib import Path

run_name, task, policy, video_mode = sys.argv[1:5]
run_dir = Path("output") / run_name
result = Path("output") / run_name / "episode_results.jsonl"
if not result.exists():
    raise SystemExit(1)

def media_ok() -> bool:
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

for line in result.read_text(errors="ignore").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    row_task = row.get("env_name") or row.get("task_name")
    if row_task == task and row.get("policy") == policy and media_ok():
        raise SystemExit(0)
raise SystemExit(1)
PY
    then
        if [[ "$LINK_DASHBOARD" == "1" ]]; then
            ln -sfn "$ROOT/output/$run_name" "$ROOT/output_dashboard/$run_name"
        fi
        if [[ "$SKIP_EXISTING_RESULTS" == "1" ]]; then
            "$PYTHON_ROBOLAB" - "$run_name" "$task" "$log_file" <<'PY' >> "$SUMMARY"
import json
import sys
from pathlib import Path

run_name, task, log_file = sys.argv[1:4]
result = Path("output") / run_name / "episode_results.jsonl"
success = ""
step = ""
status = "skipped_existing_result"
if result.exists():
    for line in result.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_task = row.get("env_name") or row.get("task_name")
        if row_task == task:
            success = str(bool(row.get("success"))).lower()
            step = str(row.get("episode_step", ""))
            break
print(f"{task}\t{status}\t{success}\t{step}\toutput/{run_name}\t{log_file}")
PY
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] skipped existing result $task"
        else
            printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$task" "skipped_existing_success" "true" "" "output/$run_name" "$log_file" >> "$SUMMARY"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] skipped existing success $task"
        fi
        continue
    fi

    app_args=(--rendering_mode "$RENDERING_MODE")
    if [[ -n "$KIT_ARGS" ]]; then
        app_args+=(--kit_args "$KIT_ARGS")
    fi

    cmd=(
        env PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=Y TERM="${TERM:-xterm}"
        "$PYTHON_ROBOLAB" "$RUNNER"
        --task "$task"
        --num-envs "$NUM_ENVS"
        --num-runs "$NUM_RUNS"
        --video-mode "$VIDEO_MODE"
        --enable-subtask
        --instruction-type "$INSTRUCTION_TYPE"
        --remote-host "$REMOTE_HOST"
        --remote-port "$REMOTE_PORT"
        --headless
        --output-folder-name "$run_name"
        "${app_args[@]}"
        "$@"
    )

    set +e
    run_with_watchdog "$log_file" "$TASK_TIMEOUT_SECONDS" "$run_name" "${cmd[@]}"
    exit_code="$?"
    set -e

    if [[ "$LINK_DASHBOARD" == "1" && -d "$ROOT/output/$run_name" ]]; then
        ln -sfn "$ROOT/output/$run_name" "$ROOT/output_dashboard/$run_name"
    fi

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
    status = "episode_missing_task"
    for line in result.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_task = row.get("env_name") or row.get("task_name")
        if row_task == task:
            success = str(bool(row.get("success"))).lower()
            step = str(row.get("episode_step", ""))
            status = "episode_recorded"
            break
else:
    status = "no_episode_result_exit_" + exit_code
print(f"{task}\t{status}\t{success}\t{step}\toutput/{run_name}\t{log_file}")
PY
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished $task exit=$exit_code"
done < "$TASK_LIST"
