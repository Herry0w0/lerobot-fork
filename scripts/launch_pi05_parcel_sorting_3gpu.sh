#!/usr/bin/env bash
set -euo pipefail

# Triple-GPU RTX 6000D launch script (strictly restricted to GPU 1, 2, 7).
# Usage:
#   bash scripts/launch_pi05_parcel_sorting_3gpu.sh [extra lerobot-train CLI overrides...]
# Example smoke override:
#   bash scripts/launch_pi05_parcel_sorting_3gpu.sh \
#     --steps=20 --eval_steps=10 --save_freq=20 --log_freq=5 \
#     --dataset.image_transforms.gpu_compile=false \
#     --trackio.enable=false \
#     --output_dir=/mnt/data3/jiangxirui/train_outputs/_smoke_pi05_3gpu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/train_pi05_parcel_sorting_rgbd_3gpu.yaml}"
PYTHON_ENV_BIN="${PYTHON_ENV_BIN:-/mnt/data3/jiangxirui/uv_envs/lerobot_pi05_py312/bin}"
MASTER_PORT="${MASTER_PORT:-29512}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,7}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "Launching Pi0.5 3-GPU training on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Config: ${CONFIG_PATH}"

exec "${PYTHON_ENV_BIN}/torchrun" \
  --standalone \
  --nproc_per_node=3 \
  --master_port="${MASTER_PORT}" \
  -m lerobot.scripts.lerobot_train \
  --config_path="${CONFIG_PATH}" \
  "$@"
