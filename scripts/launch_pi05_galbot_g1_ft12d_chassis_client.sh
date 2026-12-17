#!/usr/bin/env bash
set -euo pipefail

# Launch LeRobot native Zenoh rtc_trained remote rollout client on Galbot G1
# (28D raw-FT state + 17D dual-arm/gripper/chassis-yaw action).
# Assumes the remote GPU policy server is reachable on tcp/127.0.0.1:7447 (e.g. via SSH tunnel:
#   ssh -N -L 7447:127.0.0.1:7447 <user>@<gpu-host>)
#
# Built-in 3-task presets (verbatim match to training dataset tasks.parquet):
#   --task-id=0 (dir 1, right arm + rotate):
#     "Use the right arm to pick up the soft parcel, rotate left, and place it onto the left conveyor belt"
#   --task-id=1 (dir 2, bimanual box + rotate):
#     "Use both arms to lift the cardboard box, rotate left, and place it onto the left conveyor belt"
#   --task-id=2 (dir 3, left arm static):
#     "Use the left arm to pick up the soft parcel and place it onto the left conveyor belt"
#
# Usage:
#   # 1. Dry-run verification (real cameras/joints/raw 12D F/T + remote inference; zero motion):
#   bash scripts/launch_pi05_galbot_g1_ft12d_chassis_client.sh --dry-run --task-id=0 --duration=5
#
#   # 2. Live 30 Hz closed-loop run (JSONL logged automatically to logs/; chassis enabled):
#   bash scripts/launch_pi05_galbot_g1_ft12d_chassis_client.sh --task-id=0 --duration=60
#
#   # 3. Live run with optional Foxglove MCAP recording (3 cameras + 28D state + 17D action):
#   bash scripts/launch_pi05_galbot_g1_ft12d_chassis_client.sh --task-id=1 --mcap --duration=60
#
#   # 4. Arms-only test (disable chassis velocity dispatch) or custom prompt:
#   bash scripts/launch_pi05_galbot_g1_ft12d_chassis_client.sh --task-id=2 --no-chassis --duration=60
#   bash scripts/launch_pi05_galbot_g1_ft12d_chassis_client.sh --task="Custom prompt..." --duration=60

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 1. Resolve Python 3.12+ interpreter (prefer PYTHON_ENV_BIN, then local lerobot_cpu, then PATH).
if [[ -n "${PYTHON_ENV_BIN:-}" ]]; then
  PYTHON_BIN="${PYTHON_ENV_BIN}/python"
elif [[ -x "/home/galbot/miniforge3/envs/lerobot_cpu/bin/python" ]]; then
  PYTHON_BIN="/home/galbot/miniforge3/envs/lerobot_cpu/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.12)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "[ERROR] No Python 3.12+ interpreter found. Set PYTHON_ENV_BIN=/path/to/py312/bin." >&2
  exit 1
fi

# 2. Resolve GalbotSDK native + Python library directory.
ARCH="$(uname -m)"
if [[ -z "${GALBOT_SDK_LIB:-}" ]]; then
  if [[ -d "/data/galbot/lib" ]]; then
    GALBOT_SDK_LIB="/data/galbot/lib"
  elif [[ -d "${REPO_ROOT}/../GalbotSDK/galbot_sdk/linux-${ARCH}-gcc940/lib" ]]; then
    GALBOT_SDK_LIB="$(cd "${REPO_ROOT}/../GalbotSDK/galbot_sdk/linux-${ARCH}-gcc940/lib" && pwd)"
  fi
fi

if [[ -n "${GALBOT_SDK_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="${GALBOT_SDK_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  SDK_PY_PATHS="${GALBOT_SDK_LIB}"
  if [[ -d "${GALBOT_SDK_LIB}/python" ]]; then
    SDK_PY_PATHS="${GALBOT_SDK_LIB}/python:${SDK_PY_PATHS}"
  fi
  export PYTHONPATH="${REPO_ROOT}/src:${SDK_PY_PATHS}${PYTHONPATH:+:${PYTHONPATH}}"
else
  echo "[WARN] GALBOT_SDK_LIB not auto-detected; relying on existing PYTHONPATH / LD_LIBRARY_PATH." >&2
  export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# 3. Default inference, task, and logging configuration.
ENDPOINT="${ENDPOINT:-tcp/127.0.0.1:7447}"
DEPLOYMENT="${DEPLOYMENT:-galbot_g1_ft12d_chassis_pi05}"
MODE="${MODE:-rtc_trained}"
SEMANTICS="${SEMANTICS:-galbot-g1-ft12d-chassis-28s-17a-v1}"
REFILL_SECONDS="${REFILL_SECONDS:-1.34}"
MAX_OBS_AGE_S="${MAX_OBS_AGE_S:-3.0}"
ACTION_TIMEOUT_S="${ACTION_TIMEOUT_S:-5.0}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-15.0}"
STARVATION_GRACE_S="${STARVATION_GRACE_S:-1.0}"
ENCODING="${ENCODING:-jpeg}"
JPEG_QUALITY="${JPEG_QUALITY:-90}"
FPS="${FPS:-30}"
RENAME_MAP='{"observation.images.head_left": "observation.images.base_0_rgb", "observation.images.left_arm": "observation.images.left_wrist_0_rgb", "observation.images.right_arm": "observation.images.right_wrist_0_rgb"}'

TASK_ID="${TASK_ID:-0}"
CUSTOM_TASK="${TASK:-}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
LOG_NAME_PREFIX_OVERRIDE="${LOG_NAME_PREFIX:-}"
LOG_ADD_TIMESTAMP="${LOG_ADD_TIMESTAMP:-true}"
RECORD_JSONL="${RECORD_JSONL:-true}"
RECORD_MCAP="${RECORD_MCAP:-false}"
MCAP_IMAGE_MODE="${MCAP_IMAGE_MODE:-model_input}"
ENABLE_CHASSIS="${ENABLE_CHASSIS:-true}"

# 4. Parse convenience flags & deduplicate draccus overrides.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "${arg}" in
    --dry-run)
      EXTRA_ARGS+=("--robot.dry_run=true")
      ;;
    --no-chassis)
      ENABLE_CHASSIS="false"
      ;;
    --mcap|--record-mcap)
      RECORD_MCAP="true"
      ;;
    --no-mcap)
      RECORD_MCAP="false"
      ;;
    --no-jsonl)
      RECORD_JSONL="false"
      ;;
    --task-id=*)
      TASK_ID="${arg#--task-id=}"
      CUSTOM_TASK=""
      ;;
    --task-id)
      [[ $# -gt 0 ]] || { echo "[ERROR] --task-id requires 0, 1, or 2" >&2; exit 2; }
      TASK_ID="$1"
      CUSTOM_TASK=""
      shift
      ;;
    --task=*)
      CUSTOM_TASK="${arg#--task=}"
      ;;
    --task)
      [[ $# -gt 0 ]] || { echo "[ERROR] --task requires a prompt string" >&2; exit 2; }
      CUSTOM_TASK="$1"
      shift
      ;;
    --robot.enable_chassis=*)
      ENABLE_CHASSIS="${arg#--robot.enable_chassis=}"
      ;;
    --robot.log_dir=*)
      LOG_DIR="${arg#--robot.log_dir=}"
      ;;
    --robot.log_dir)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.log_dir requires a value" >&2; exit 2; }
      LOG_DIR="$1"
      shift
      ;;
    --robot.log_name_prefix=*)
      LOG_NAME_PREFIX_OVERRIDE="${arg#--robot.log_name_prefix=}"
      ;;
    --robot.log_add_timestamp=*)
      LOG_ADD_TIMESTAMP="${arg#--robot.log_add_timestamp=}"
      ;;
    --robot.record_jsonl=*)
      RECORD_JSONL="${arg#--robot.record_jsonl=}"
      ;;
    --robot.record_mcap=*)
      RECORD_MCAP="${arg#--robot.record_mcap=}"
      ;;
    --robot.mcap_image_mode=*)
      MCAP_IMAGE_MODE="${arg#--robot.mcap_image_mode=}"
      ;;
    *)
      EXTRA_ARGS+=("${arg}")
      ;;
  esac
done

if [[ -n "${CUSTOM_TASK}" ]]; then
  RESOLVED_TASK="${CUSTOM_TASK}"
  TASK_TAG="custom"
else
  case "${TASK_ID}" in
    0)
      RESOLVED_TASK="Use the right arm to pick up the soft parcel, rotate left, and place it onto the left conveyor belt"
      TASK_TAG="t0_right_rotate"
      ;;
    1)
      RESOLVED_TASK="Use both arms to lift the cardboard box, rotate left, and place it onto the left conveyor belt"
      TASK_TAG="t1_bimanual_rotate"
      ;;
    2)
      RESOLVED_TASK="Use the left arm to pick up the soft parcel and place it onto the left conveyor belt"
      TASK_TAG="t2_left_static"
      ;;
    *)
      echo "[ERROR] Invalid --task-id='${TASK_ID}'; expected 0, 1, or 2 (or pass --task=\"...\")." >&2
      exit 2
      ;;
  esac
fi

LOG_NAME_PREFIX="${LOG_NAME_PREFIX_OVERRIDE:-${DEPLOYMENT}_${TASK_TAG}_${MODE}_${FPS}hz${LOG_TAG:+_${LOG_TAG}}}"

echo "Launching Galbot G1 Pi0.5 28D/17D (ft12d + chassis) remote client"
echo "  Python:         ${PYTHON_BIN}"
echo "  GalbotSDK lib:  ${GALBOT_SDK_LIB:-<unset>}"
echo "  Endpoint:       ${ENDPOINT} (deployment=${DEPLOYMENT}, mode=${MODE})"
echo "  Task (${TASK_TAG}): ${RESOLVED_TASK}"
echo "  Chassis:        enable=${ENABLE_CHASSIS}"
echo "  Logging:        dir=${LOG_DIR:-<disabled>} prefix=${LOG_NAME_PREFIX} ts=${LOG_ADD_TIMESTAMP} jsonl=${RECORD_JSONL} mcap=${RECORD_MCAP}(${MCAP_IMAGE_MODE})"

exec "${PYTHON_BIN}" -B -m lerobot.scripts.lerobot_rollout \
  --strategy.type=base \
  --inference.type=remote \
  --inference.endpoint="${ENDPOINT}" \
  --inference.deployment="${DEPLOYMENT}" \
  --inference.mode="${MODE}" \
  --inference.semantics="${SEMANTICS}" \
  --inference.refill_seconds="${REFILL_SECONDS}" \
  --inference.max_observation_age_s="${MAX_OBS_AGE_S}" \
  --inference.action_timeout_s="${ACTION_TIMEOUT_S}" \
  --inference.startup_timeout_s="${STARTUP_TIMEOUT_S}" \
  --inference.action_starvation_grace_s="${STARVATION_GRACE_S}" \
  --inference.encoding="${ENCODING}" \
  --inference.jpeg_quality="${JPEG_QUALITY}" \
  --robot.type=galbot_one_golf \
  --robot.enable_chassis="${ENABLE_CHASSIS}" \
  --robot.log_dir="${LOG_DIR}" \
  --robot.log_name_prefix="${LOG_NAME_PREFIX}" \
  --robot.log_add_timestamp="${LOG_ADD_TIMESTAMP}" \
  --robot.record_jsonl="${RECORD_JSONL}" \
  --robot.record_mcap="${RECORD_MCAP}" \
  --robot.mcap_image_mode="${MCAP_IMAGE_MODE}" \
  --rename_map="${RENAME_MAP}" \
  --fps="${FPS}" \
  --task="${RESOLVED_TASK}" \
  --return_to_initial_position=false \
  --interactive=false \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
