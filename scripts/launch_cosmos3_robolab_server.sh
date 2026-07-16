#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COSMOS_ROOT="${COSMOS_ROOT:-$ROOT/cosmos-framework}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Cosmos3-Nano-Policy-DROID}"
PYTHON_COSMOS="${PYTHON_COSMOS:-$COSMOS_ROOT/.venv/bin/python}"

cd "$COSMOS_ROOT"

export HF_HOME="${HF_HOME:-$ROOT/hf-cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "$PYTHON_COSMOS" \
  -m cosmos_framework.scripts.action_policy_server_robolab \
  --checkpoint-path "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port "${COSMOS3_POLICY_PORT:-8000}"
