#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COSMOS_ROOT="${COSMOS_ROOT:-$ROOT/cosmos-framework}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Cosmos3-Nano-Policy-DROID}"
VAE_PATH="${VAE_PATH:-$COSMOS_ROOT/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth}"
MIN_GPU_MEM_MIB="${MIN_GPU_MEM_MIB:-32768}"
export MODEL_DIR

if [[ ! -x "$COSMOS_ROOT/.venv/bin/python" ]]; then
  echo "missing Cosmos venv python: $COSMOS_ROOT/.venv/bin/python" >&2
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "missing Cosmos3 model directory: $MODEL_DIR" >&2
  exit 1
fi

if [[ ! -f "$VAE_PATH" ]]; then
  echo "missing Wan2.2 VAE file: $VAE_PATH" >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found" >&2
  exit 1
fi

GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
if [[ -z "$GPU_MEM_MIB" ]]; then
  echo "could not read GPU memory from nvidia-smi" >&2
  exit 1
fi

if (( GPU_MEM_MIB < MIN_GPU_MEM_MIB )); then
  echo "GPU memory too small for Cosmos3-Nano: ${GPU_MEM_MIB} MiB < ${MIN_GPU_MEM_MIB} MiB" >&2
  exit 2
fi

"$COSMOS_ROOT/.venv/bin/python" - <<'PY'
import json
import os
from safetensors import safe_open

model_dir = os.environ["MODEL_DIR"]
index_path = os.path.join(model_dir, "model.safetensors.index.json")
with open(index_path) as f:
    index = json.load(f)
files = sorted(set(index["weight_map"].values()))
missing = [rel for rel in files if not os.path.exists(os.path.join(model_dir, rel))]
if missing:
    raise SystemExit(f"missing safetensors files: {missing}")
for rel in files:
    path = os.path.join(model_dir, rel)
    with safe_open(path, framework="pt", device="cpu") as handle:
        _ = len(handle.keys())
print(f"Cosmos3 model ok: {len(files)} safetensors files")
PY

echo "readiness ok: GPU ${GPU_MEM_MIB} MiB, model=$MODEL_DIR, vae=$VAE_PATH"
