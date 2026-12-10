#!/usr/bin/env bash
set -euo pipefail

# Launch LeRobot native Zenoh rtc_trained policy server on localhost:7447 for SSH-tunneled clients.
# Usage:
#   CUDA_VISIBLE_DEVICES=1 bash scripts/launch_pi05_parcel_sorting_server.sh [extra CLI overrides...]
# Example (pin specific EMA checkpoint & enable torch.compile):
#   CUDA_VISIBLE_DEVICES=1 bash scripts/launch_pi05_parcel_sorting_server.sh \
#     --model.repo_or_path=/mnt/data3/jiangxirui/train_outputs/pi05_parcel_sorting_depth12_anchor7d_ft6d_sdrop_wdrop_rtc15_3gpu/checkpoints/013200/pretrained_model_ema \
#     --model.compile_model=true
#
# External robot client SSH port forwarding:
#   ssh -N -L 7447:127.0.0.1:7447 <user>@<gpu-host>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/remote_server_pi05_parcel_sorting.yaml}"
PYTHON_ENV_BIN="${PYTHON_ENV_BIN:-/mnt/data3/jiangxirui/uv_envs/lerobot_pi05_py312/bin}"

export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "Launching Pi0.5 rtc_trained policy server (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>})"
echo "Config: ${CONFIG_PATH}"

exec "${PYTHON_ENV_BIN}/python" -B -m lerobot.scripts.lerobot_policy_server \
  --config_path="${CONFIG_PATH}" \
  "$@"
