#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
POLICY_ORDER="${POLICY_ORDER:-pi05 pi0_fast pi0}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
PORT_BASE="${PORT_BASE:-8010}"
TASK_LIMIT="${TASK_LIMIT:-}"
TASKS="${TASKS:-}"
RUN_PREFIX="${RUN_PREFIX:-realbatch_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/real_policy_batch}"
SUMMARY="$LOG_DIR/${RUN_PREFIX}_summary.tsv"
TASK_LIST="$LOG_DIR/${RUN_PREFIX}_tasks.txt"
mkdir -p "$LOG_DIR"

if [[ -n "$TASKS" ]]; then
    tr ' ' '\n' <<< "$TASKS" | sed '/^$/d' > "$TASK_LIST"
else
    "$PYTHON_ROBOLAB" - <<'PY' > "$TASK_LIST"
import json
from pathlib import Path

metadata = Path("robolab/tasks/_metadata/task_metadata.json")
for row in sorted(json.loads(metadata.read_text()), key=lambda x: x["task_name"]):
    print(row["task_name"])
PY
fi

if [[ -n "$TASK_LIMIT" ]]; then
    head -n "$TASK_LIMIT" "$TASK_LIST" > "$TASK_LIST.tmp"
    mv "$TASK_LIST.tmp" "$TASK_LIST"
fi

has_success() {
    "$PYTHON_ROBOLAB" - "$1" "$2" "$3" <<'PY'
import json
import sys
from pathlib import Path

task, policy_order, video_mode = sys.argv[1:4]
target_policies = set(policy_order.split())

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

roots = [Path("output"), Path("output_failed_archive")]
for root in roots:
    if not root.exists():
        continue
    for result in root.rglob("episode_results.jsonl"):
        try:
            lines = result.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                row.get("policy") in target_policies
                and row.get("success") is True
                and (row.get("env_name") == task or row.get("task_name") == task)
                and media_ok(result.parent)
            ):
                print(result.parent.name)
                raise SystemExit(0)
raise SystemExit(1)
PY
}

read_result() {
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

printf "task\tpolicy\tstatus\tsuccess\tepisode_step\tscore\trun_dir\treason\n" > "$SUMMARY"

task_index=0
while IFS= read -r task; do
    [[ -n "$task" ]] || continue
    task_index=$((task_index + 1))

    if existing="$(has_success "$task" "$POLICY_ORDER" "$VIDEO_MODE")"; then
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$task" "existing" "skipped_existing_success" "true" "" "" "$existing" "" >> "$SUMMARY"
        continue
    fi

    policy_index=0
    for policy in $POLICY_ORDER; do
        policy_index=$((policy_index + 1))
        port=$((PORT_BASE + policy_index - 1))
        run_name="${RUN_PREFIX}_${policy}_${task}"
        set +e
        RUN_NAME="$run_name" POLICY="$policy" VIDEO_MODE="$VIDEO_MODE" PORT="$port" \
            scripts/run_real_policy_task.sh "$task" "$policy"
        exit_code="$?"
        set -e

        read_result "$run_name" "$task" "$policy" >> "$SUMMARY"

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
    if (row.get("env_name") == task or row.get("task_name") == task) and row.get("success") is True:
        raise SystemExit(0)
raise SystemExit(1)
PY
        then
            break
        fi

        if [[ "$exit_code" -ne 0 ]]; then
            echo "warning: $policy/$task exited $exit_code; continuing" >&2
        fi
    done
done < "$TASK_LIST"

echo "SUMMARY=$SUMMARY"
