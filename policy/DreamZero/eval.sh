#!/bin/bash

# conda activate /meta_eon_cfs/home/lqc/miniconda3/envs/dreamtwin

# cd /meta_eon_cfs/home/lqc/RoboTwin/policy/DreamZero
# TEST_NUM=100 bash eval.sh adjust_bottle demo_clean robotwin_crossview_merged 35000 3

# TEST_NUM=100 bash eval.sh adjust_bottle demo_randomized robotwin_crossview_merged 35000 4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

policy_name=DreamZero
task_name=${1:-adjust_bottle}
task_config=${2:-demo_clean}
ckpt_setting=${3:-robotwin_crossview_merged}
checkpoint_num=${4:-5000}
gpu_id=${5:-1}
seed=${SEED:-0}
test_num=${TEST_NUM:-50}

PYTHON_BIN="${PYTHON_BIN:-/meta_eon_cfs/home/lqc/miniconda3/envs/dreamtwin/bin/python}"
DREAMVIEW_ROOT="${DREAMVIEW_ROOT:-/meta_eon_cfs/home/lqc/dreamview}"
DREAMVIEW_SERVER_HOST="${DREAMVIEW_SERVER_HOST:-127.0.0.1}"
DREAMVIEW_SERVER_PORT="${DREAMVIEW_SERVER_PORT:-20800}"
CHUNK_FRAMES="${CHUNK_FRAMES:-0}"
ACTION_STEPS="${ACTION_STEPS:-24}"
SOURCE_FRAME_STRIDE="${SOURCE_FRAME_STRIDE:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-$((29530 + gpu_id))}"
SOURCE_WIDTH="${SOURCE_WIDTH:-320}"
SOURCE_HEIGHT="${SOURCE_HEIGHT:-176}"
TARGET_WIDTH="${TARGET_WIDTH:-640}"
TARGET_HEIGHT="${TARGET_HEIGHT:-352}"

export CUDA_VISIBLE_DEVICES=${gpu_id}
export MASTER_ADDR
export MASTER_PORT
if ! command -v ffmpeg >/dev/null 2>&1; then
    export PATH="/meta_eon_cfs/home/szj/miniconda3/envs/robotwinada/bin:$PATH"
fi
export PYTHONPATH="$ROBOTWIN_ROOT:$DREAMVIEW_ROOT:$ROBOTWIN_ROOT/policy/pi05/packages/openpi-client/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_dreamzero_robotwin}"
export NO_PROXY="127.0.0.1,localhost,::1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"
echo "python: $PYTHON_BIN"
echo "robotwin: $ROBOTWIN_ROOT"
echo "dreamview: $DREAMVIEW_ROOT"
echo "dreamview server: ${DREAMVIEW_SERVER_HOST}:${DREAMVIEW_SERVER_PORT}"
echo "eval result label: ${ckpt_setting}_ckpt${checkpoint_num}"
echo "expected checkpoint num: checkpoint-${checkpoint_num}"
echo "chunk_frames: $CHUNK_FRAMES, action_steps: $ACTION_STEPS, source_frame_stride: $SOURCE_FRAME_STRIDE"
echo "master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "source: ${SOURCE_WIDTH}x${SOURCE_HEIGHT}, target: ${TARGET_WIDTH}x${TARGET_HEIGHT}"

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
    --dreamview_root "$DREAMVIEW_ROOT" \
    --dreamview_server_host "$DREAMVIEW_SERVER_HOST" \
    --dreamview_server_port "$DREAMVIEW_SERVER_PORT" \
    --device cuda:0 \
    --chunk_frames "$CHUNK_FRAMES" \
    --action_steps "$ACTION_STEPS" \
    --source_frame_stride "$SOURCE_FRAME_STRIDE" \
    --source_width "$SOURCE_WIDTH" \
    --source_height "$SOURCE_HEIGHT" \
    --target_width "$TARGET_WIDTH" \
    --target_height "$TARGET_HEIGHT"
