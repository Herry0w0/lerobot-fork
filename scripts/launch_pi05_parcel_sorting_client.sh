#!/usr/bin/env bash
set -euo pipefail

# Launch LeRobot native Zenoh rtc_trained remote rollout client on Galbot G1 (galbot_one_golf).
# Assumes the remote GPU policy server is reachable on tcp/127.0.0.1:7447 (e.g. via SSH tunnel:
#   ssh -N -L 7447:127.0.0.1:7447 <user>@<gpu-host>)
#
# Logging behavior:
#   - Output directory is controlled by a single parameter: --robot.log_dir=<dir> (default: logs/)
#   - Filenames are auto-generated from launch config + mode + execution timestamp:
#       <log_dir>/<DEPLOYMENT>_<MODE>_<FPS>hz[_<LOG_TAG>]_<live|dryrun>_<YYYYMMDD_HHMMSS>.{jsonl,mcap}
#   - JSONL telemetry is recorded by default (--no-jsonl or --robot.record_jsonl=false to disable).
#   - Foxglove MCAP recording is optional (--mcap or --robot.record_mcap=true to enable).
#
# Usage:
#   # 1. Dry-run verification (JSONL recorded automatically to logs/; no motion):
#   bash scripts/launch_pi05_parcel_sorting_client.sh --dry-run
#
#   # 2. Live 30 Hz closed-loop execution (JSONL recorded automatically to logs/):
#   bash scripts/launch_pi05_parcel_sorting_client.sh --duration=120
#
#   # 3. Live execution with optional Foxglove MCAP recording + custom log directory:
#   bash scripts/launch_pi05_parcel_sorting_client.sh \
#     --robot.log_dir=logs \
#     --mcap \
#     --robot.mcap_image_mode=model_input \
#     --duration=120
#
#   # 4. Tag a specific checkpoint/experiment in auto-generated filenames:
#   LOG_TAG=ema22k bash scripts/launch_pi05_parcel_sorting_client.sh --mcap --duration=120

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

# 3. Default inference & logging configuration (override via env vars or CLI flags).
ENDPOINT="${ENDPOINT:-tcp/127.0.0.1:7447}"
DEPLOYMENT="${DEPLOYMENT:-galbot_g1_parcel_sorting_pi05}"
MODE="${MODE:-rtc_trained}"
SEMANTICS="${SEMANTICS:-galbot-g1-parcel-sorting-22s-23a-v1}"
REFILL_SECONDS="${REFILL_SECONDS:-1.34}"
MAX_OBS_AGE_S="${MAX_OBS_AGE_S:-3.0}"
ACTION_TIMEOUT_S="${ACTION_TIMEOUT_S:-5.0}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-15.0}"
STARVATION_GRACE_S="${STARVATION_GRACE_S:-1.0}"
ENCODING="${ENCODING:-jpeg}"
JPEG_QUALITY="${JPEG_QUALITY:-90}"
FPS="${FPS:-30}"
TASK="${TASK:-Sort the parcels onto the left conveyor belt}"
FT_CALIBRATION_PATH="${FT_CALIBRATION_PATH:-${REPO_ROOT}/configs/ft_calibration_parcel_sorting.json}"
RENAME_MAP='{"observation.images.head_left": "observation.images.base_0_rgb", "observation.images.left_arm": "observation.images.left_wrist_0_rgb", "observation.images.right_arm": "observation.images.right_wrist_0_rgb"}'

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
LOG_NAME_PREFIX="${LOG_NAME_PREFIX:-${DEPLOYMENT}_${MODE}_${FPS}hz${LOG_TAG:+_${LOG_TAG}}}"
LOG_ADD_TIMESTAMP="${LOG_ADD_TIMESTAMP:-true}"
RECORD_JSONL="${RECORD_JSONL:-true}"
RECORD_MCAP="${RECORD_MCAP:-false}"
MCAP_IMAGE_MODE="${MCAP_IMAGE_MODE:-raw}"

# 4. Parse convenience flags and deduplicate logging overrides cleanly for draccus.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "${arg}" in
    --dry-run)
      EXTRA_ARGS+=("--robot.dry_run=true")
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
    --robot.log_dir=*)
      LOG_DIR="${arg#--robot.log_dir=}"
      ;;
    --robot.log_dir)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.log_dir requires a value" >&2; exit 2; }
      LOG_DIR="$1"
      shift
      ;;
    --robot.log_name_prefix=*)
      LOG_NAME_PREFIX="${arg#--robot.log_name_prefix=}"
      ;;
    --robot.log_name_prefix)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.log_name_prefix requires a value" >&2; exit 2; }
      LOG_NAME_PREFIX="$1"
      shift
      ;;
    --robot.log_add_timestamp=*)
      LOG_ADD_TIMESTAMP="${arg#--robot.log_add_timestamp=}"
      ;;
    --robot.log_add_timestamp)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.log_add_timestamp requires a value" >&2; exit 2; }
      LOG_ADD_TIMESTAMP="$1"
      shift
      ;;
    --robot.record_jsonl=*)
      RECORD_JSONL="${arg#--robot.record_jsonl=}"
      ;;
    --robot.record_jsonl)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.record_jsonl requires a value" >&2; exit 2; }
      RECORD_JSONL="$1"
      shift
      ;;
    --robot.record_mcap=*)
      RECORD_MCAP="${arg#--robot.record_mcap=}"
      ;;
    --robot.record_mcap)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.record_mcap requires a value" >&2; exit 2; }
      RECORD_MCAP="$1"
      shift
      ;;
    --robot.mcap_image_mode=*)
      MCAP_IMAGE_MODE="${arg#--robot.mcap_image_mode=}"
      ;;
    --robot.mcap_image_mode)
      [[ $# -gt 0 ]] || { echo "[ERROR] --robot.mcap_image_mode requires a value" >&2; exit 2; }
      MCAP_IMAGE_MODE="$1"
      shift
      ;;
    *)
      EXTRA_ARGS+=("${arg}")
      ;;
  esac
done

echo "Launching Galbot G1 Pi0.5 parcel-sorting remote client"
echo "  Python:         ${PYTHON_BIN}"
echo "  GalbotSDK lib:  ${GALBOT_SDK_LIB:-<unset>}"
echo "  Endpoint:       ${ENDPOINT} (deployment=${DEPLOYMENT}, mode=${MODE})"
echo "  FT calibration: ${FT_CALIBRATION_PATH}"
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
  --robot.ft_calibration_path="${FT_CALIBRATION_PATH}" \
  --robot.log_dir="${LOG_DIR}" \
  --robot.log_name_prefix="${LOG_NAME_PREFIX}" \
  --robot.log_add_timestamp="${LOG_ADD_TIMESTAMP}" \
  --robot.record_jsonl="${RECORD_JSONL}" \
  --robot.record_mcap="${RECORD_MCAP}" \
  --robot.mcap_image_mode="${MCAP_IMAGE_MODE}" \
  --rename_map="${RENAME_MAP}" \
  --fps="${FPS}" \
  --task="${TASK}" \
  --return_to_initial_position=false \
  --interactive=false \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
