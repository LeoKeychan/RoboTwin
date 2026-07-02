#!/bin/bash

# conda activate /meta_eon_cfs/home/lqc/miniconda3/envs/dreamtwin

# DREAMBASE_SERVER_PORT=8003 bash eval.sh dump_bin_bigbin demo_clean robotwin_baseline_16train 35000 3

# DREAMBASE_SERVER_PORT=8010 bash eval.sh shake_bottle demo_randomized robotwin_baseline_16train 35000 2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

policy_name=DreamBase
task_name=${1:-adjust_bottle}
task_config=${2:-demo_clean}
ckpt_setting=${3:-robotwin_baseline_full}
checkpoint_num=${4:-4000}
gpu_id=${5:-1}
seed=${SEED:-0}
test_num=${TEST_NUM:-100}

PYTHON_BIN="${PYTHON_BIN:-/meta_eon_cfs/home/lqc/miniconda3/envs/dreamtwin/bin/python}"  # 改成实际环境路径
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"  # 改成实际 cuda home
DREAMBASE_ROOT="${DREAMBASE_ROOT:-/meta_eon_cfs/home/lqc/dreambase}"  # 改成实际路径
DREAMBASE_SERVER_HOST="${DREAMBASE_SERVER_HOST:-127.0.0.1}"
DREAMBASE_SERVER_PORT="${DREAMBASE_SERVER_PORT:-8010}"
ACTION_STEPS="${ACTION_STEPS:-24}"
SOURCE_FRAME_STRIDE="${SOURCE_FRAME_STRIDE:-0}"
PERSISTENT_SOURCE_CACHE="${PERSISTENT_SOURCE_CACHE:-true}"  # 维护持久 cache
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-$((29540 + gpu_id))}"
SOURCE_WIDTH="${SOURCE_WIDTH:-320}"
SOURCE_HEIGHT="${SOURCE_HEIGHT:-176}"

export CUDA_VISIBLE_DEVICES=${gpu_id}
export CUDA_HOME
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MASTER_ADDR
export MASTER_PORT
if ! command -v ffmpeg >/dev/null 2>&1; then
    export PATH="/meta_eon_cfs/home/szj/miniconda3/envs/robotwinada/bin:$PATH"
fi
export PYTHONPATH="$ROBOTWIN_ROOT:$DREAMBASE_ROOT:$ROBOTWIN_ROOT/policy/pi05/packages/openpi-client/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_dreambase_robotwin}"
export NO_PROXY="127.0.0.1,localhost,::1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"
echo "python: $PYTHON_BIN"
echo "robotwin: $ROBOTWIN_ROOT"
echo "dreambase: $DREAMBASE_ROOT"
echo "dreambase server: ${DREAMBASE_SERVER_HOST}:${DREAMBASE_SERVER_PORT}"
echo "eval result label: ${ckpt_setting}_ckpt${checkpoint_num}"
echo "expected checkpoint num: checkpoint-${checkpoint_num}"
echo "action_steps: $ACTION_STEPS, source_frame_stride: $SOURCE_FRAME_STRIDE"
echo "persistent_source_cache: $PERSISTENT_SOURCE_CACHE"
echo "master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "source: ${SOURCE_WIDTH}x${SOURCE_HEIGHT}"

cd "$ROBOTWIN_ROOT"

PYTHONWARNINGS=ignore::UserWarning \
"$PYTHON_BIN" script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --ckpt_setting "${ckpt_setting}" \
    --checkpoint_num "${checkpoint_num}" \
    --seed "${seed}" \
    --test_num "${test_num}" \
    --dreambase_root "$DREAMBASE_ROOT" \
    --dreambase_server_host "$DREAMBASE_SERVER_HOST" \
    --dreambase_server_port "$DREAMBASE_SERVER_PORT" \
    --device cuda:0 \
    --action_steps "$ACTION_STEPS" \
    --source_frame_stride "$SOURCE_FRAME_STRIDE" \
    --persistent_source_cache "$PERSISTENT_SOURCE_CACHE" \
    --source_width "$SOURCE_WIDTH" \
    --source_height "$SOURCE_HEIGHT"
