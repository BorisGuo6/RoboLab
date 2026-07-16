#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:?set REMOTE to user@policy-server}"
SSH_PORT="${SSH_PORT:-22}"
REMOTE_BASE="${REMOTE_BASE:-/root/remote_robolab}"
REMOTE_HF_HOME="${REMOTE_HF_HOME:-$REMOTE_BASE/hf-cache}"
LOG_DIR="${LOG_DIR:-$ROOT/run_logs/remote_policy_marathon}"
mkdir -p "$LOG_DIR"

VIDEO_MODE="${VIDEO_MODE:-viewport}"
RENDERING_MODE="${RENDERING_MODE:-performance}"
SIM_WIDTH="${SIM_WIDTH:-640}"
SIM_HEIGHT="${SIM_HEIGHT:-360}"
KIT_ARGS="${KIT_ARGS:-}"
if [[ -z "$KIT_ARGS" ]]; then
    KIT_ARGS="--/app/renderer/resolution/width=${SIM_WIDTH} --/app/renderer/resolution/height=${SIM_HEIGHT} --/app/window/width=${SIM_WIDTH} --/app/window/height=${SIM_HEIGHT} --/app/window/dpiScaleOverride=1.0 --/app/window/scaleToMonitor=false"
fi
NUM_ENVS="${NUM_ENVS:-1}"
NUM_RUNS="${NUM_RUNS:-1}"
TASK_TIMEOUT_SECONDS="${TASK_TIMEOUT_SECONDS:-5400}"
COSMOS3_TASK_TIMEOUT_SECONDS="${COSMOS3_TASK_TIMEOUT_SECONDS:-$TASK_TIMEOUT_SECONDS}"
DREAMZERO_TASK_TIMEOUT_SECONDS="${DREAMZERO_TASK_TIMEOUT_SECONDS:-14400}"
GR00T_TASK_TIMEOUT_SECONDS="${GR00T_TASK_TIMEOUT_SECONDS:-$TASK_TIMEOUT_SECONDS}"
POST_REPAIR_ENABLED="${POST_REPAIR_ENABLED:-1}"
REMOTE_REPAIR_POLICY_ORDER="${REMOTE_REPAIR_POLICY_ORDER:-cosmos3 dreamzero gr00t}"
SUCCESS_POLICIES="${SUCCESS_POLICIES:-pi05 pi0 pi0_fast paligemma paligemma_fast cosmos3 dreamzero gr00t}"
MAX_REPAIR_PASSES="${MAX_REPAIR_PASSES:-0}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
START_STAGE="${START_STAGE:-cosmos3}"
PYTHON_ROBOLAB="${PYTHON_ROBOLAB:-$HOME/miniconda3/envs/agenticsim-unified/bin/python}"

COSMOS3_LOCAL_PORT="${COSMOS3_LOCAL_PORT:-18000}"
COSMOS3_REMOTE_PORT="${COSMOS3_REMOTE_PORT:-8000}"
DREAMZERO_LOCAL_PORT="${DREAMZERO_LOCAL_PORT:-15000}"
DREAMZERO_REMOTE_PORT="${DREAMZERO_REMOTE_PORT:-5000}"
GR00T_LOCAL_PORT="${GR00T_LOCAL_PORT:-15555}"
GR00T_REMOTE_PORT="${GR00T_REMOTE_PORT:-5555}"

ssh_remote() {
    ssh -n -p "$SSH_PORT" "$REMOTE" "$@"
}

local_port_open() {
    "$PYTHON_ROBOLAB" - "$1" <<'PY'
import sys

port_hex = f"{int(sys.argv[1]):04X}"
for name in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        lines = open(name).read().splitlines()[1:]
    except OSError:
        continue
    for line in lines:
        parts = line.split()
        if len(parts) >= 4 and parts[1].rsplit(":", 1)[-1].upper() == port_hex and parts[3] == "0A":
            raise SystemExit(0)
raise SystemExit(1)
PY
}

remote_port_open() {
    local port="$1"
    ssh_remote "python3 - '$port' <<'PY'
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

ensure_tunnel() {
    local local_port="$1"
    local remote_port="$2"
    local label="$3"

    if local_port_open "$local_port"; then
        echo "[$(date '+%F %T')] tunnel $label already open on 127.0.0.1:$local_port"
        return
    fi

    ssh -f -N \
        -L "${local_port}:127.0.0.1:${remote_port}" \
        -p "$SSH_PORT" "$REMOTE"

    for _ in $(seq 1 60); do
        if local_port_open "$local_port"; then
            echo "[$(date '+%F %T')] tunnel $label ready on 127.0.0.1:$local_port"
            return
        fi
        sleep 1
    done

    echo "tunnel $label did not open on 127.0.0.1:$local_port" >&2
    return 1
}

remote_start_cosmos3() {
    ssh_remote "pgrep -f '[c]osmos_framework.scripts.action_policy_server_robolab.*--port ${COSMOS3_REMOTE_PORT}' >/dev/null || (cd '${REMOTE_BASE}/cosmos-framework' && setsid -f env HF_HOME='${REMOTE_BASE}/hf-cache' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m cosmos_framework.scripts.action_policy_server_robolab --checkpoint-path '${REMOTE_BASE}/models/Cosmos3-Nano-Policy-DROID' --host 127.0.0.1 --port '${COSMOS3_REMOTE_PORT}' > '${REMOTE_BASE}/logs/cosmos3_robolab_${RUN_STAMP}.log' 2>&1 < /dev/null)"
}

remote_stop_cosmos3() {
    ssh_remote "pkill -f '[c]osmos_framework.scripts.action_policy_server_robolab.*--port ${COSMOS3_REMOTE_PORT}' || true"
}

remote_wait_dreamzero_downloads() {
    echo "[$(date '+%F %T')] waiting for DreamZero ancillary downloads"
    while ssh_remote "pgrep -f '[h]f download Wan-AI/Wan2.1-I2V-14B-480P' >/dev/null"; do
        ssh_remote "du -sh '${REMOTE_BASE}/hf-cache' 2>/dev/null || true"
        sleep 60
    done

    if ssh_remote "python3 - <<'PY'
from pathlib import Path

root = Path('${REMOTE_BASE}/hf-cache/hub/models--Wan-AI--Wan2.1-I2V-14B-480P/snapshots')
required = [
    'models_t5_umt5-xxl-enc-bf16.pth',
    'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',
    'Wan2.1_VAE.pth',
    'diffusion_pytorch_model.safetensors.index.json',
    *[f'diffusion_pytorch_model-{i:05d}-of-00007.safetensors' for i in range(1, 8)],
]
for snap in root.glob('*'):
    if snap.is_dir() and all((snap / name).exists() and (snap / name).stat().st_size > 0 for name in required):
        print(snap)
        raise SystemExit(0)
raise SystemExit(1)
PY"; then
        echo "[$(date '+%F %T')] DreamZero Wan2.1 cache already complete"
        return
    fi

    ssh_remote "cd '${REMOTE_BASE}/src/dreamzero' && HF_ENDPOINT=https://hf-mirror.com HF_HOME='${REMOTE_BASE}/hf-cache' .venv/bin/hf download Wan-AI/Wan2.1-I2V-14B-480P --include models_t5_umt5-xxl-enc-bf16.pth --include models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth --include Wan2.1_VAE.pth --include diffusion_pytorch_model.safetensors.index.json --include 'diffusion_pytorch_model-*.safetensors'"

    if ssh_remote "python3 - <<'PY'
from pathlib import Path

root = Path('${REMOTE_BASE}/hf-cache/hub/models--google--umt5-xxl/snapshots')
required = [
    'config.json',
    'special_tokens_map.json',
    'spiece.model',
    'tokenizer.json',
    'tokenizer_config.json',
]
for snap in root.glob('*'):
    if snap.is_dir() and all((snap / name).exists() and (snap / name).stat().st_size > 0 for name in required):
        print(snap)
        raise SystemExit(0)
raise SystemExit(1)
PY"; then
        echo "[$(date '+%F %T')] DreamZero google/umt5-xxl cache already complete"
    else
        ssh_remote "cd '${REMOTE_BASE}/src/dreamzero' && HF_ENDPOINT=https://hf-mirror.com HF_HOME='${REMOTE_BASE}/hf-cache' .venv/bin/hf download google/umt5-xxl --include config.json --include special_tokens_map.json --include spiece.model --include tokenizer.json --include tokenizer_config.json"
    fi
}

remote_start_dreamzero() {
    ssh_remote "pgrep -f '[s]ocket_test_optimized_AR.py.*--port ${DREAMZERO_REMOTE_PORT}' >/dev/null || (cd '${REMOTE_BASE}/src/dreamzero' && setsid -f env CUDA_VISIBLE_DEVICES=0 NO_ALBUMENTATIONS_UPDATE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ENABLE_TENSORRT=True HF_ENDPOINT=https://hf-mirror.com HF_HOME='${REMOTE_BASE}/hf-cache' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 socket_test_optimized_AR.py --port '${DREAMZERO_REMOTE_PORT}' --enable-dit-cache --model-path '${REMOTE_BASE}/models/DreamZero-DROID' > '${REMOTE_BASE}/logs/dreamzero_server_${RUN_STAMP}.log' 2>&1 < /dev/null)"
}

remote_stop_dreamzero() {
    ssh_remote "pkill -f '[s]ocket_test_optimized_AR.py.*--port ${DREAMZERO_REMOTE_PORT}' || true"
}

remote_start_gr00t() {
    ssh_remote "pkill -f '[r]un_gr00t_server.py.*--port ${GR00T_REMOTE_PORT}.*placeholder' || true; pgrep -f '[r]un_gr00t_server.py.*--model-path ${REMOTE_BASE}/models/GR00T-N1.7-DROID.*--use-sim-policy-wrapper.*--port ${GR00T_REMOTE_PORT}' >/dev/null || (cd '${REMOTE_BASE}/Isaac-GR00T' && setsid -f env HF_HOME='${REMOTE_HF_HOME}' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path '${REMOTE_BASE}/models/GR00T-N1.7-DROID' --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT --use-sim-policy-wrapper --host 127.0.0.1 --port '${GR00T_REMOTE_PORT}' > '${REMOTE_BASE}/logs/gr00t_server_${RUN_STAMP}.log' 2>&1 < /dev/null)"
}

remote_stop_gr00t() {
    ssh_remote "pkill -f '[r]un_gr00t_server.py.*--port ${GR00T_REMOTE_PORT}' || true"
}

remote_wait_gr00t_downloads() {
    echo "[$(date '+%F %T')] waiting for GR00T ancillary downloads"
    if ssh_remote "python3 - <<'PY'
from pathlib import Path

root = Path('${REMOTE_HF_HOME}/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots')
required = [
    'chat_template.json',
    'config.json',
    'generation_config.json',
    'merges.txt',
    'preprocessor_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'video_preprocessor_config.json',
    'vocab.json',
]
for snap in root.glob('*'):
    if snap.is_dir() and all((snap / name).exists() and (snap / name).stat().st_size > 0 for name in required):
        print(snap)
        raise SystemExit(0)
raise SystemExit(1)
PY"; then
        echo "[$(date '+%F %T')] GR00T Qwen3-VL cache already complete"
        return
    fi

    ssh_remote "cd '${REMOTE_BASE}/Isaac-GR00T' && HF_ENDPOINT=https://hf-mirror.com HF_HOME='${REMOTE_HF_HOME}' .venv/bin/hf download Qwen/Qwen3-VL-2B-Instruct chat_template.json config.json generation_config.json merges.txt preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json"
}

wait_remote_port() {
    local port="$1"
    local label="$2"
    local tries="${3:-240}"
    for _ in $(seq 1 "$tries"); do
        if remote_port_open "$port"; then
            echo "[$(date '+%F %T')] $label ready on remote port $port"
            return
        fi
        sleep 2
    done
    echo "$label did not become ready on remote port $port" >&2
    return 1
}

wait_local_port() {
    local port="$1"
    local label="$2"
    for _ in $(seq 1 240); do
        if local_port_open "$port"; then
            echo "[$(date '+%F %T')] $label ready on local port $port"
            return
        fi
        sleep 2
    done
    echo "$label did not become ready on local port $port" >&2
    return 1
}

stage_rank() {
    case "$1" in
        cosmos3) echo 0 ;;
        dreamzero) echo 1 ;;
        gr00t) echo 2 ;;
        repair|post_repair) echo 3 ;;
        *)
            echo "unknown stage: $1" >&2
            return 1
            ;;
    esac
}

should_run_stage() {
    local start_rank current_rank
    start_rank="$(stage_rank "$START_STAGE")"
    current_rank="$(stage_rank "$1")"
    (( start_rank <= current_rank ))
}

run_policy_batch() {
    local policy="$1"
    local local_port="$2"
    local run_prefix="$3"
    local task_timeout_seconds="$4"
    local task_list_file="$5"
    shift 5

    echo "[$(date '+%F %T')] starting $policy batch: $run_prefix"
    env -u TASKS -u TASK_LIMIT \
        SKIP_EXISTING_RESULTS=1 \
        POLICY="$policy" \
        REMOTE_HOST=127.0.0.1 \
        REMOTE_PORT="$local_port" \
        RUN_PREFIX="$run_prefix" \
        VIDEO_MODE="$VIDEO_MODE" \
        RENDERING_MODE="$RENDERING_MODE" \
        KIT_ARGS="$KIT_ARGS" \
        NUM_ENVS="$NUM_ENVS" \
        NUM_RUNS="$NUM_RUNS" \
        TASK_LIST_FILE="$task_list_file" \
        TASK_TIMEOUT_SECONDS="$task_timeout_seconds" \
        LINK_DASHBOARD=1 \
        GPU_CRASH_WATCHDOG=1 \
        PYTHON_ROBOLAB="$PYTHON_ROBOLAB" \
        ./scripts/run_all_benchmark_tasks_remote_policy.sh "$@"
    echo "[$(date '+%F %T')] finished $policy batch: $run_prefix"
}

write_missing_tasks() {
    local out_file="$1"
    local coverage_file="$2"
    "$PYTHON_ROBOLAB" - "$VIDEO_MODE" "$SUCCESS_POLICIES" "$out_file" "$coverage_file" <<'PY'
import json
import sys
from pathlib import Path

video_mode, policies, out_path, coverage_path = sys.argv[1:5]
target_policies = set(policies.split())
tasks = [
    row["task_name"]
    for row in sorted(json.loads(Path("robolab/tasks/_metadata/task_metadata.json").read_text()), key=lambda x: x["task_name"])
    if row.get("task_name")
]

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

success: dict[str, tuple[str, str, str]] = {}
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
                success[task] = (str(policy), str(run_dir), str(row.get("episode_step", "")))

missing = [task for task in tasks if task not in success]
Path(out_path).write_text("\n".join(missing) + ("\n" if missing else ""))

rows = ["task\tstatus\tpolicy\tepisode_step\trun_dir"]
for task in tasks:
    if task in success:
        policy, run_dir, step = success[task]
        rows.append(f"{task}\tsuccess_with_{video_mode}_media\t{policy}\t{step}\t{run_dir}")
    else:
        rows.append(f"{task}\tmissing_success_with_{video_mode}_media\t\t\t")
Path(coverage_path).write_text("\n".join(rows) + "\n")
print(f"covered={len(success)} missing={len(missing)} coverage={coverage_path}")
PY
}

run_repair_policy() {
    local policy="$1"
    local pass="$2"
    local missing_file="$LOG_DIR/repair_${policy}_${RUN_STAMP}_pass${pass}_missing.txt"
    local coverage_file="$LOG_DIR/repair_${RUN_STAMP}_pass${pass}_before_${policy}_coverage.tsv"

    write_missing_tasks "$missing_file" "$coverage_file"
    if [[ ! -s "$missing_file" ]]; then
        echo "[$(date '+%F %T')] all tasks covered before repair $policy pass $pass"
        return 0
    fi

    echo "[$(date '+%F %T')] starting repair $policy pass $pass for $(wc -l < "$missing_file") missing tasks"
    case "$policy" in
        cosmos3)
            remote_start_cosmos3
            wait_remote_port "$COSMOS3_REMOTE_PORT" cosmos3 240
            ensure_tunnel "$COSMOS3_LOCAL_PORT" "$COSMOS3_REMOTE_PORT" cosmos3
            wait_local_port "$COSMOS3_LOCAL_PORT" cosmos3
            run_policy_batch cosmos3 "$COSMOS3_LOCAL_PORT" "repair_cosmos3_remote_${RUN_STAMP}_pass${pass}" "$COSMOS3_TASK_TIMEOUT_SECONDS" "$missing_file"
            remote_stop_cosmos3
            ;;
        dreamzero)
            remote_wait_dreamzero_downloads
            remote_start_dreamzero
            wait_remote_port "$DREAMZERO_REMOTE_PORT" dreamzero 1800
            ensure_tunnel "$DREAMZERO_LOCAL_PORT" "$DREAMZERO_REMOTE_PORT" dreamzero
            wait_local_port "$DREAMZERO_LOCAL_PORT" dreamzero
            run_policy_batch dreamzero "$DREAMZERO_LOCAL_PORT" "repair_dreamzero_remote_${RUN_STAMP}_pass${pass}" "$DREAMZERO_TASK_TIMEOUT_SECONDS" "$missing_file"
            remote_stop_dreamzero
            ;;
        gr00t)
            remote_wait_gr00t_downloads
            remote_start_gr00t
            wait_remote_port "$GR00T_REMOTE_PORT" gr00t 450
            ensure_tunnel "$GR00T_LOCAL_PORT" "$GR00T_REMOTE_PORT" gr00t
            wait_local_port "$GR00T_LOCAL_PORT" gr00t
            run_policy_batch gr00t "$GR00T_LOCAL_PORT" "repair_gr00t_remote_${RUN_STAMP}_pass${pass}" "$GR00T_TASK_TIMEOUT_SECONDS" "$missing_file" --open-loop-horizon 8
            remote_stop_gr00t
            ;;
        *)
            echo "unsupported repair policy: $policy" >&2
            return 2
            ;;
    esac
}

run_post_repair() {
    if [[ "$POST_REPAIR_ENABLED" != "1" ]]; then
        echo "[$(date '+%F %T')] post repair disabled"
        return
    fi

    if ! [[ "$MAX_REPAIR_PASSES" =~ ^[0-9]+$ ]]; then
        echo "MAX_REPAIR_PASSES must be a non-negative integer; use 0 for unlimited" >&2
        return 2
    fi

    local pass=1
    while true; do
        if (( MAX_REPAIR_PASSES > 0 && pass > MAX_REPAIR_PASSES )); then
            break
        fi
        echo "[$(date '+%F %T')] post repair pass $pass start policy_order=[$REMOTE_REPAIR_POLICY_ORDER]"
        for policy in $REMOTE_REPAIR_POLICY_ORDER; do
            run_repair_policy "$policy" "$pass"
        done
        write_missing_tasks "$LOG_DIR/repair_${RUN_STAMP}_pass${pass}_final_missing.txt" "$LOG_DIR/repair_${RUN_STAMP}_pass${pass}_final_coverage.tsv"
        if [[ ! -s "$LOG_DIR/repair_${RUN_STAMP}_pass${pass}_final_missing.txt" ]]; then
            echo "[$(date '+%F %T')] post repair covered all tasks"
            return
        fi
        pass=$((pass + 1))
    done
    echo "[$(date '+%F %T')] post repair complete with remaining missing tasks; see $LOG_DIR/repair_${RUN_STAMP}_pass${MAX_REPAIR_PASSES}_final_missing.txt"
}

main() {
    echo "[$(date '+%F %T')] marathon start"

    if should_run_stage cosmos3; then
        remote_start_cosmos3
        wait_remote_port "$COSMOS3_REMOTE_PORT" cosmos3 240
        ensure_tunnel "$COSMOS3_LOCAL_PORT" "$COSMOS3_REMOTE_PORT" cosmos3
        wait_local_port "$COSMOS3_LOCAL_PORT" cosmos3
        run_policy_batch cosmos3 "$COSMOS3_LOCAL_PORT" "alltasks_cosmos3_remote_${RUN_STAMP}" "$COSMOS3_TASK_TIMEOUT_SECONDS" ""
        remote_stop_cosmos3
    fi

    if should_run_stage dreamzero; then
        remote_wait_dreamzero_downloads
        remote_start_dreamzero
        wait_remote_port "$DREAMZERO_REMOTE_PORT" dreamzero 1800
        ensure_tunnel "$DREAMZERO_LOCAL_PORT" "$DREAMZERO_REMOTE_PORT" dreamzero
        wait_local_port "$DREAMZERO_LOCAL_PORT" dreamzero
        run_policy_batch dreamzero "$DREAMZERO_LOCAL_PORT" "alltasks_dreamzero_remote_${RUN_STAMP}" "$DREAMZERO_TASK_TIMEOUT_SECONDS" ""
        remote_stop_dreamzero
    fi

    if should_run_stage gr00t; then
        remote_wait_gr00t_downloads
        remote_start_gr00t
        wait_remote_port "$GR00T_REMOTE_PORT" gr00t 450
        ensure_tunnel "$GR00T_LOCAL_PORT" "$GR00T_REMOTE_PORT" gr00t
        wait_local_port "$GR00T_LOCAL_PORT" gr00t
        run_policy_batch gr00t "$GR00T_LOCAL_PORT" "alltasks_gr00t_remote_${RUN_STAMP}" "$GR00T_TASK_TIMEOUT_SECONDS" "" --open-loop-horizon 8
        remote_stop_gr00t
    fi

    if should_run_stage repair; then
        run_post_repair
    fi

    echo "[$(date '+%F %T')] marathon complete"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
