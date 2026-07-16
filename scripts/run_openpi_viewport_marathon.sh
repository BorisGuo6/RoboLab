#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
POLICY_ORDER="${POLICY_ORDER:-pi05 pi0_fast pi0 paligemma}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
KIT_ARGS="${KIT_ARGS:-}"
PORT_BASE="${PORT_BASE:-8020}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_PREFIX="${RUN_PREFIX:-openpi_${VIDEO_MODE}_${RUN_STAMP}}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/openpi_marathon}"
TASKS="${TASKS:-}"
TASK_LIMIT="${TASK_LIMIT:-}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-5400}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"

TASK_LIST="$LOG_DIR/${RUN_PREFIX}_tasks.txt"
COVERAGE="$LOG_DIR/${RUN_PREFIX}_coverage.tsv"
PID_FILE="$LOG_DIR/${RUN_PREFIX}.pid"
mkdir -p "$LOG_DIR" "$ROOT/output_dashboard"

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

write_missing_tasks() {
    local out_file="$1"
    "$PYTHON_ROBOLAB" - "$TASK_LIST" "$POLICY_ORDER" "$VIDEO_MODE" "$COVERAGE" "$out_file" <<'PY'
import json
import sys
from pathlib import Path

task_list, policy_order, video_mode, coverage_path, out_path = sys.argv[1:6]
tasks = [line.strip() for line in Path(task_list).read_text().splitlines() if line.strip()]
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

success = {}
for root in (Path("output"), Path("output_failed_archive")):
    if not root.exists():
        continue
    for result in root.rglob("episode_results.jsonl"):
        run_dir = result.parent
        try:
            lines = result.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task = row.get("env_name") or row.get("task_name")
            policy = row.get("policy")
            if (
                task in tasks
                and policy in target_policies
                and row.get("success") is True
                and media_ok(run_dir)
                and task not in success
            ):
                success[task] = (policy, run_dir.name, str(row.get("episode_step", "")))

missing = [task for task in tasks if task not in success]
Path(out_path).write_text("\n".join(missing) + ("\n" if missing else ""))

rows = ["task\tstatus\tpolicy\tepisode_step\trun_dir"]
for task in tasks:
    if task in success:
        policy, run_name, step = success[task]
        rows.append(f"{task}\tsuccess_with_{video_mode}_media\t{policy}\t{step}\t{run_name}")
    else:
        rows.append(f"{task}\tmissing_success_with_{video_mode}_media\t\t\t")
Path(coverage_path).write_text("\n".join(rows) + "\n")

print(f"covered={len(success)} missing={len(missing)} coverage={coverage_path}")
PY
}

main() {
    echo "$$" > "$PID_FILE"
    echo "[$(date '+%F %T')] openpi marathon start policy_order=[$POLICY_ORDER] video_mode=$VIDEO_MODE run_prefix=$RUN_PREFIX"

    for policy in $POLICY_ORDER; do
        missing_file="$LOG_DIR/${RUN_PREFIX}_${policy}_missing.txt"
        write_missing_tasks "$missing_file"
        if [[ ! -s "$missing_file" ]]; then
            echo "[$(date '+%F %T')] all tasks already covered before $policy"
            break
        fi

        tasks_for_policy="$(tr '\n' ' ' < "$missing_file" | sed 's/[[:space:]]*$//')"
        port_offset=0
        for p in $POLICY_ORDER; do
            [[ "$p" == "$policy" ]] && break
            port_offset=$((port_offset + 1))
        done
        port=$((PORT_BASE + port_offset))
        policy_prefix="${RUN_PREFIX}_${policy}"

        echo "[$(date '+%F %T')] starting $policy for $(wc -l < "$missing_file") missing tasks on port $port"
        env \
            POLICY="$policy" \
            VIDEO_MODE="$VIDEO_MODE" \
            RENDERING_MODE="$RENDERING_MODE" \
            KIT_ARGS="$KIT_ARGS" \
            PORT="$port" \
            TASKS="$tasks_for_policy" \
            SKIP_EXISTING_SUCCESS=1 \
            RUN_PREFIX="$policy_prefix" \
            TASK_TIMEOUT_SECONDS="$TASK_TIMEOUT_SECONDS" \
            NUM_ENVS="$NUM_ENVS" \
            NUM_RUNS="$NUM_RUNS" \
            PYTHON_ROBOLAB="$PYTHON_ROBOLAB" \
            ./scripts/run_real_policy_reuse_server_batch.sh
        echo "[$(date '+%F %T')] finished $policy pass"
    done

    write_missing_tasks "$LOG_DIR/${RUN_PREFIX}_final_missing.txt"
    echo "[$(date '+%F %T')] openpi marathon complete"
    echo "COVERAGE=$COVERAGE"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
