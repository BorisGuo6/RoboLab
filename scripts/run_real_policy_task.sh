#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TASK="${TASK:-${1:-}}"
POLICY="${POLICY:-${2:-pi05}}"
VIDEO_MODE="${VIDEO_MODE:-viewport}"
INSTRUCTION_TYPE="${INSTRUCTION_TYPE:-default}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
KIT_ARGS="${KIT_ARGS:-}"
DEVICE="${DEVICE:-cpu}"
PORT="${PORT:-8010}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"
OPENPI_DIR="${OPENPI_DIR:-$ROOT/xuningy-openpi}"
PYTHON_OPENPI="${PYTHON_OPENPI:-$OPENPI_DIR/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/real_policy}"
DASHBOARD_DIR="${DASHBOARD_DIR:-$ROOT/output_dashboard}"
REUSE_SERVER="${REUSE_SERVER:-0}"
JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-cpu}"
JAX_PLATFORMS="${JAX_PLATFORMS:-$JAX_PLATFORM_NAME}"

if [[ -z "$TASK" ]]; then
    echo "usage: TASK=<TaskName> POLICY=<pi05|pi0|pi0_fast|paligemma> $0" >&2
    echo "   or: $0 <TaskName> [policy]" >&2
    exit 2
fi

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
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-real_${POLICY}_${TASK}_${STAMP}}"
SERVER_LOG="$LOG_DIR/${RUN_NAME}_server.log"
RUN_LOG="$LOG_DIR/${RUN_NAME}.log"

port_open() {
    "$PYTHON_ROBOLAB" - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
s = socket.socket()
s.settimeout(1.0)
raise SystemExit(0 if s.connect_ex(("127.0.0.1", port)) == 0 else 1)
PY
}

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
    if [[ "$REUSE_SERVER" != "1" ]]; then
        echo "port $PORT is already open; set REUSE_SERVER=1 only if it is the matching $POLICY server" >&2
        exit 1
    fi
else
    (
        cd "$OPENPI_DIR"
        env PATH="$HOME/.local/bin:$PATH" \
            PYTHONUNBUFFERED=1 \
            JAX_PLATFORM_NAME="$JAX_PLATFORM_NAME" \
            JAX_PLATFORMS="$JAX_PLATFORMS" \
            "$PYTHON_OPENPI" scripts/serve_policy.py \
                --port "$PORT" policy:checkpoint \
                --policy.config="$CONFIG" \
                --policy.dir="$CHECKPOINT"
    ) > "$SERVER_LOG" 2>&1 &
    server_pid="$!"
fi

for _ in $(seq 1 180); do
    if port_open; then
        break
    fi
    sleep 2
done

if ! port_open; then
    echo "policy server did not become ready on port $PORT; see $SERVER_LOG" >&2
    exit 1
fi

echo "RUN_NAME=$RUN_NAME"
echo "POLICY=$POLICY CONFIG=$CONFIG CHECKPOINT=$CHECKPOINT"
echo "RUN_LOG=$RUN_LOG"
echo "SERVER_LOG=$SERVER_LOG"

app_args=(--rendering_mode "$RENDERING_MODE")
app_args+=(--device "$DEVICE")
if [[ -n "$KIT_ARGS" ]]; then
    app_args+=(--kit_args "$KIT_ARGS")
else
    app_args+=(--kit_args "--/app/window/width=640 --/app/window/height=360 --/app/window/dpiScaleOverride=1.0 --/app/window/scaleToMonitor=false --/app/renderer/resolution/width=640 --/app/renderer/resolution/height=360")
fi

env PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=Y TERM="${TERM:-xterm}" \
    "$PYTHON_ROBOLAB" policies/pi0_family/run.py \
    --policy "$POLICY" \
    --task "$TASK" \
    --num-envs "$NUM_ENVS" \
    --num-runs "$NUM_RUNS" \
    --video-mode "$VIDEO_MODE" \
    --instruction-type "$INSTRUCTION_TYPE" \
    --enable-subtask \
    --open-loop-horizon "$OPEN_LOOP_HORIZON" \
    --remote-host 127.0.0.1 \
    --remote-port "$PORT" \
    --headless \
    --output-folder-name "$RUN_NAME" \
    "${app_args[@]}" \
    > "$RUN_LOG" 2>&1

"$PYTHON_ROBOLAB" - "$RUN_NAME" "$RUN_LOG" <<'PY'
import json
import sys
from pathlib import Path

run_name, run_log = sys.argv[1:3]
result = Path("output") / run_name / "episode_results.jsonl"
print(f"OUTPUT={Path('output') / run_name}")
if not result.exists():
    print(f"RESULT=missing; see {run_log}")
    raise SystemExit(1)
print(f"DASHBOARD_LINK=output_dashboard/{run_name}")
for line in result.read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    print(
        "RESULT "
        f"task={row.get('env_name')} policy={row.get('policy')} "
        f"success={row.get('success')} step={row.get('episode_step')} "
        f"score={row.get('score')} reason={row.get('reason')}"
    )
PY

ln -sfn "$ROOT/output/$RUN_NAME" "$DASHBOARD_DIR/$RUN_NAME"
