#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export TERM="${TERM:-xterm}"
export OMNI_KIT_ACCEPT_EULA=Y

OUTPUT_FOLDER="${OUTPUT_FOLDER:-cosmos3_full_rollout}"
REMOTE_HOST="${REMOTE_HOST:-127.0.0.1}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-3}"
CONDA_ENV="${CONDA_ENV:-agenticsim-unified}"

conda run -n "$CONDA_ENV" env TERM="$TERM" OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" \
  python policies/cosmos3/run.py \
    --headless \
    --remote-host "$REMOTE_HOST" \
    --remote-port "$REMOTE_PORT" \
    --num-envs "$NUM_ENVS" \
    --num-runs "$NUM_RUNS" \
    --video-mode all \
    --enable-subtask \
    --output-folder-name "$OUTPUT_FOLDER" \
    "$@"
