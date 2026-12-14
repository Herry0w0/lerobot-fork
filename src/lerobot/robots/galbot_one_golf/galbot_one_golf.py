#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Galbot G1 (galbot_one_golf) LeRobot hardware plugin for remote rtc_trained rollout."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import math
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.remote_inference.parcel_sorting_client import (
    ACTION_NAMES_23,
    STATE_NAMES_22,
    CausalWristForceProcessor,
    DecodedParcelAction,
    letterbox_resize_pad_uint8,
    split_parcel_action,
)
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_galbot_one_golf import (
    ARM_JOINT_NAMES_14,
    CAMERA_NAMES,
    HEAD_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    GalbotOneGolfConfig,
)
from .mcap_recorder import GalbotMcapRecorder, McapTickPayload
from .safety import (
    GalbotSafetyGuard,
    GripperCommandPlan,
    SafetyFilterResult,
    SafetyViolationError,
    assemble_16d,
    quat_xyzw_to_rotmat,
)

logger = logging.getLogger(__name__)

_CAMERA_SENSOR_ATTRS: dict[str, str] = {
    "head_left": "HEAD_LEFT_CAMERA",
    "left_arm": "LEFT_ARM_CAMERA",
    "right_arm": "RIGHT_ARM_CAMERA",
}


def _load_galbot_sdk() -> Any:
    """Lazily import ``galbot_sdk.g1`` so the plugin can be imported and unit-tested off-robot."""
    try:
        return importlib.import_module("galbot_sdk.g1")
    except ImportError as exc:
        raise ImportError(
            "Failed to import 'galbot_sdk.g1'. Ensure GalbotSDK is installed and "
            "PYTHONPATH / LD_LIBRARY_PATH include the Galbot SDK lib directory "
            "(e.g. /data/galbot/lib or GalbotSDK/galbot_sdk/linux-aarch64-gcc940/lib/python)."
        ) from exc


def _is_control_success(status: Any, control_status_cls: Any) -> bool:
    """Return True when a GalbotSDK ControlStatus represents SUCCESS."""
    success_enum = getattr(control_status_cls, "SUCCESS", None)
    if success_enum is not None and status == success_enum:
        return True
    return str(status).startswith("ControlStatus.SUCCESS")


def _sanitize_filename_token(token: str) -> str:
    """Normalize a log filename token into filesystem-safe ASCII characters."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "rollout"


def build_rollout_log_paths(
    config: GalbotOneGolfConfig,
    *,
    now: datetime | None = None,
) -> tuple[Path | None, Path | None]:
    """Generate collision-free ``(jsonl_path, mcap_path)`` under ``config.log_dir``.

    Naming rule:
    - Default (``log_add_timestamp=True``):
      ``<log_name_prefix>_<dryrun|live>_<YYYYMMDD_HHMMSS>[_<NN>].{jsonl,mcap}``
      Both JSONL and MCAP share the exact same stem so offline analysis and Foxglove playback pair 1-to-1.
    - When ``log_add_timestamp=False``:
      JSONL omits the timestamp (``<log_name_prefix>_<dryrun|live>.jsonl``), while MCAP always appends
      ``_<YYYYMMDD_HHMMSS>[_<NN>]`` so every MCAP run is timestamped and never overwrites a prior recording.
    """
    if not config.log_dir or (not config.record_jsonl and not config.record_mcap):
        return None, None

    out_dir = Path(config.log_dir).expanduser()
    prefix = _sanitize_filename_token(config.log_name_prefix)
    mode_tag = "dryrun" if config.dry_run else "live"
    dt = datetime.now().astimezone() if now is None else now
    ts_str = dt.strftime("%Y%m%d_%H%M%S")

    if config.log_add_timestamp:
        base_stem = f"{prefix}_{mode_tag}_{ts_str}"

        def _pair(stem: str) -> tuple[Path | None, Path | None]:
            return (
                (out_dir / f"{stem}.jsonl") if config.record_jsonl else None,
                (out_dir / f"{stem}.mcap") if config.record_mcap else None,
            )

        jsonl_path, mcap_path = _pair(base_stem)
        suffix = 1
        while (jsonl_path is not None and jsonl_path.exists()) or (
            mcap_path is not None and mcap_path.exists()
        ):
            jsonl_path, mcap_path = _pair(f"{base_stem}_{suffix:02d}")
            suffix += 1
        return jsonl_path, mcap_path

    jsonl_path = (out_dir / f"{prefix}_{mode_tag}.jsonl") if config.record_jsonl else None
    mcap_path: Path | None = None
    if config.record_mcap:
        mcap_stem = f"{prefix}_{mode_tag}_{ts_str}"
        mcap_path = out_dir / f"{mcap_stem}.mcap"
        suffix = 1
        while mcap_path.exists():
            mcap_path = out_dir / f"{mcap_stem}_{suffix:02d}.mcap"
            suffix += 1
    return jsonl_path, mcap_path


def _finite_list(arr: np.ndarray) -> list[float | None]:
    return [float(x) if math.isfinite(float(x)) else None for x in arr.reshape(-1)]


def _resolve_existing_path(path_str: str) -> Path:
    """Resolve an existing file path, checking CWD first and then the repository root."""
    candidate = Path(path_str).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        # src/lerobot/robots/galbot_one_golf/galbot_one_golf.py -> repo root is 5 parents up.
        repo_root = Path(__file__).resolve().parents[4]
        repo_candidate = repo_root / candidate
        if repo_candidate.is_file():
            return repo_candidate.resolve()
    raise FileNotFoundError(
        f"FT calibration file not found: {path_str!r}. "
        "Copy ft_calibration.json from the training dataset meta/ directory (e.g. "
        "/mnt/data3/jiangxirui/datasets/views/parcel_sorting_left_conveyor_v1_view_22s_23a_rgbd/meta/ft_calibration.json) "
        "to configs/ft_calibration_parcel_sorting.json or pass --robot.ft_calibration_path=<path>."
    )


def decode_galbot_rgb(frame_dict: dict[str, Any] | None) -> np.ndarray:
    """Decode a GalbotSDK compressed RGB camera message into an HWC uint8 RGB numpy array."""
    if not isinstance(frame_dict, dict) or not frame_dict.get("data"):
        raise ValueError("Empty or malformed GalbotSDK camera frame dictionary")
    fmt = str(frame_dict.get("format", "")).lower()
    if fmt == "16uc1" or "depth" in fmt:
        raise ValueError(f"Expected RGB camera frame, got depth format {frame_dict.get('format')!r}")
    raw = np.frombuffer(frame_dict["data"], dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cv2.imdecode failed for camera frame (format={frame_dict.get('format')!r})")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def parse_force_xyz(force_dict: dict[str, Any] | None) -> np.ndarray | None:
    """Extract 3D force ``[fx, fy, fz]`` in Newtons from a GalbotSDK force-sensor dict."""
    if not isinstance(force_dict, dict) or not force_dict:
        return None
    force = force_dict.get("force")
    if not isinstance(force, dict):
        return None
    try:
        vals = np.array(
            [float(force["x"]), float(force["y"]), float(force["z"])],
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(vals)):
        return None
    return vals


def parse_transform_pose(tf_result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract ``(pos_xyz, unit_quat_xyzw, rotmat_3x3)`` from ``robot.get_transform()`` output."""
    if not isinstance(tf_result, (tuple, list)) or not tf_result:
        return None
    pose_vec = tf_result[0]
    if not pose_vec or len(pose_vec) < 7:
        return None
    try:
        pos = np.asarray(pose_vec[0:3], dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos)):
            return None
        quat_raw = np.asarray(pose_vec[3:7], dtype=np.float64).reshape(4)
        rotmat = quat_xyzw_to_rotmat(quat_raw)
        quat_unit = quat_raw / float(np.linalg.norm(quat_raw))
        return pos, quat_unit, rotmat
    except ValueError:
        return None


def parse_transform_rotmat(tf_result: Any) -> np.ndarray | None:
    """Extract a ``(3, 3)`` rotation matrix from ``robot.get_transform(target, source)`` output."""
    parsed = parse_transform_pose(tf_result)
    return None if parsed is None else parsed[2]


class GalbotOneGolf(Robot):
    """Galbot G1 (galbot_one_golf) Robot plugin for native ``lerobot-rollout`` deployment.

    Aligns four hardware interfaces with the Pi0.5 parcel-sorting training contract:
    1. Cameras: ``HEAD_LEFT_CAMERA``, ``LEFT_ARM_CAMERA``, ``RIGHT_ARM_CAMERA`` decoded BGR->RGB
       and aspect-preserving letterboxed to ``224x224`` uint8.
    2. Proprioception (16D): ``[left_arm(7), left_gripper(m), right_arm(7), right_gripper(m)]``
       with native meter gripper widths (``0.00 ~ 0.10 m``).
    3. Wrist forces (6D): ``LEFT_WRIST_FORCE`` + ``RIGHT_WRIST_FORCE`` processed online through
       :class:`CausalWristForceProcessor` (SO(3) gravity compensation + first-10-frame causal tare
       + ``arcsinh(f / 5N)``).
    4. End-effector TF: ``get_transform("base_link", "{left,right}_arm_end_effector_mount_link")``.
    """

    config_class = GalbotOneGolfConfig
    name = "galbot_one_golf"
    # Action keys are canonical joint/anchor names without '.pos' suffix, so GalbotOneGolf
    # implements an explicit command hold rather than ThreadSafeRobot's generic '.pos' hold.
    supports_command_hold: bool = True

    def __init__(
        self,
        config: GalbotOneGolfConfig,
        *,
        sdk_loader: Callable[[], Any] | None = None,
        confirm_fn: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(config)
        self.config = config
        self._sdk_loader = _load_galbot_sdk if sdk_loader is None else sdk_loader
        self._confirm_fn = input if confirm_fn is None else confirm_fn

        self._sdk: Any = None
        self._robot: Any = None
        self._is_connected: bool = False

        self._force_processor: CausalWristForceProcessor | None = None
        self._safety_guard = GalbotSafetyGuard(config)
        self._reset_force_after_initial_probe: bool = False

        self._last_state_16d: np.ndarray | None = None
        self._last_gripper_efforts: tuple[float, float] = (0.0, 0.0)
        self._last_raw_force_6d: np.ndarray | None = None
        self._last_asinh_force_6d: np.ndarray | None = None
        self._last_tf_ok: tuple[bool, bool] = (False, False)
        self._last_eef_poses: tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray] | None,
            tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        ] = (None, None)
        self._last_raw_camera_bytes: dict[str, bytes] = {}
        self._last_model_images: dict[str, np.ndarray] = {}
        self._last_mcap_ts_ns: int = 0

        self._consecutive_tf_failures: int = 0
        self._consecutive_force_failures: int = 0
        self._obs_step_count: int = 0
        self._action_step_count: int = 0
        self._prev_safety_phase: str | None = None

        self._telemetry_file: TextIO | None = None
        self._telemetry_log_path: Path | None = None
        self._mcap_recorder: GalbotMcapRecorder | None = None
        self._mcap_log_path: Path | None = None

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        features: dict[str, type | tuple[int, int, int]] = {
            cam: (self.config.image_height, self.config.image_width, 3) for cam in CAMERA_NAMES
        }
        for name in STATE_NAMES_22:
            features[name] = float
        return features

    @property
    def action_features(self) -> dict[str, type]:
        names = ACTION_NAMES_23 if self.config.include_anchor_action else ACTION_NAMES_23[:16]
        return dict.fromkeys(names, float)

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return self._force_processor is not None

    @property
    def telemetry_log_path(self) -> Path | None:
        return self._telemetry_log_path

    @property
    def mcap_log_path(self) -> Path | None:
        return self._mcap_log_path

    def calibrate(self) -> None:
        """Offline FT calibration is loaded from ``ft_calibration_path`` during connect()."""

    def configure(self) -> None:
        """Controller activation and start-pose setup occur in connect()."""

    def reset_episode(self) -> None:
        """Reset episode-scoped causal wrist-force tare and motion safety state."""
        if self._force_processor is not None:
            self._force_processor.reset()
        self._safety_guard.reset()
        self._last_gripper_efforts = (0.0, 0.0)
        self._last_eef_poses = (None, None)
        self._last_raw_camera_bytes = {}
        self._last_model_images = {}
        self._consecutive_tf_failures = 0
        self._consecutive_force_failures = 0
        self._obs_step_count = 0
        self._action_step_count = 0
        self._prev_safety_phase = None

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected")

        # 1. Fail-fast on missing FT calibration or optional MCAP dependency before touching hardware.
        calib_path = _resolve_existing_path(self.config.ft_calibration_path)
        self._force_processor = CausalWristForceProcessor.from_json(
            calib_path,
            asinh_scale_n=self.config.force_asinh_scale_n,
            causal_tare_frames=self.config.force_causal_tare_frames,
        )
        logger.info("Loaded wrist FT calibration from %s", calib_path)
        if self.config.log_dir and self.config.record_mcap:
            if importlib.util.find_spec("foxglove") is None:
                raise ImportError(
                    "MCAP recording (--robot.record_mcap=true) requires 'foxglove-sdk'. "
                    "Install it with: pip install 'foxglove-sdk>=0.25.1,<0.33.0'"
                )

        # 2. Initialize GalbotSDK with only the 3 required cameras (before loading foxglove .so).
        self._sdk = self._sdk_loader()
        robot = self._sdk.GalbotRobot()
        sensor_set = {getattr(self._sdk.SensorType, attr) for attr in _CAMERA_SENSOR_ATTRS.values()}

        self._robot = robot
        try:
            logger.info("[GalbotOneGolf] Initializing GalbotRobot SDK (%d cameras)...", len(sensor_set))
            if not robot.init(sensor_set):
                raise RuntimeError("GalbotRobot.init() returned False")
            logger.info("[GalbotOneGolf] GalbotRobot.init() succeeded; waiting %.1fs...", self.config.sdk_init_wait_s)
            if self.config.sdk_init_wait_s > 0:
                time.sleep(self.config.sdk_init_wait_s)

            # 3. Wait until all 3 cameras, 16D state, 6D wrist forces, and both EEF TFs are live.
            self._warmup_sensors()

            if self.config.dry_run:
                logger.warning(
                    "[GalbotOneGolf] DRY-RUN enabled: controllers will NOT be started and no motor or "
                    "gripper commands will be dispatched."
                )
            else:
                st = robot.start_controller("all")
                logger.info("[GalbotOneGolf] start_controller('all') -> %s", st)
                if not _is_control_success(st, self._sdk.ControlStatus):
                    raise RuntimeError(
                        f"GalbotRobot.start_controller('all') failed ({st}); check E-stop and motor enable state"
                    )

                if self.config.reset_start_pose:
                    self._run_start_pose_reset()

                if self.config.confirm_before_motion:
                    self._confirm_live_motion()

            jsonl_path, mcap_path = build_rollout_log_paths(self.config)
            self._telemetry_log_path = jsonl_path
            self._mcap_log_path = mcap_path

            if jsonl_path is not None:
                jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                self._telemetry_file = jsonl_path.open("a", encoding="utf-8")
                logger.info("[GalbotOneGolf] Writing JSONL telemetry to %s", jsonl_path)

            if mcap_path is not None:
                self._mcap_recorder = GalbotMcapRecorder(
                    mcap_path,
                    base_frame=self.config.base_frame,
                    left_eef_frame=self.config.left_eef_frame,
                    right_eef_frame=self.config.right_eef_frame,
                    image_mode=self.config.mcap_image_mode,  # type: ignore[arg-type]
                    jpeg_quality=self.config.mcap_jpeg_quality,
                    queue_maxsize=self.config.mcap_queue_maxsize,
                    soft_force_limit_n=self.config.soft_force_limit_n,
                    sustained_force_limit_n=self.config.sustained_force_limit_n,
                )
                logger.info(
                    "[GalbotOneGolf] Recording Foxglove MCAP to %s (image_mode=%s, queue=%d)",
                    self._mcap_recorder.path,
                    self.config.mcap_image_mode,
                    self.config.mcap_queue_maxsize,
                )

            # Reset episode-local force tare and safety guard right before entering rollout.
            # Mark one connect-time probe skip so _connect_rollout_hardware()'s single initial
            # get_observation() does not consume tick 0 of the 10-frame causal tare window.
            self.reset_episode()
            self._reset_force_after_initial_probe = True
            self._is_connected = True
            logger.info(
                "[GalbotOneGolf] Connected and ready (dry_run=%s | gripper=%s vel=%.2fm/s "
                "joint_eff=%.1f stall_hold=%s | soft_margin=%.3frad | force_guard=%.0f/%.0f/%.0fN | "
                "anchor_hold=%s[%dt])",
                self.config.dry_run,
                self.config.gripper_control_mode,
                self.config.gripper_velocity_mps,
                self.config.gripper_joint_effort,
                self.config.gripper_hold_on_stall,
                self.config.soft_limit_margin_rad,
                self.config.soft_force_limit_n,
                self.config.sustained_force_limit_n,
                self.config.hard_force_limit_n,
                self.config.anchor_inactive_hold_enabled,
                self.config.anchor_inactive_hold_ticks,
            )
        except BaseException:
            self.disconnect()
            raise

    def _warmup_sensors(self) -> None:
        deadline = time.monotonic() + float(self.config.sensor_warmup_timeout_s)
        ready_cams: set[str] = set()
        state_ok = False
        force_ok = False
        tf_ok = False

        while time.monotonic() < deadline:
            for cam_name in CAMERA_NAMES:
                if cam_name in ready_cams:
                    continue
                sensor = getattr(self._sdk.SensorType, _CAMERA_SENSOR_ATTRS[cam_name])
                try:
                    img = decode_galbot_rgb(self._robot.get_rgb_data(sensor))
                    ready_cams.add(cam_name)
                    logger.info("[GalbotOneGolf] Camera %s ready: raw shape=%s", cam_name, img.shape)
                except Exception:
                    pass

            if not state_ok:
                try:
                    self._read_state_16d()
                    state_ok = True
                    logger.info("[GalbotOneGolf] 16D joint & gripper state ready")
                except Exception:
                    pass

            if not force_ok:
                f_raw = self._read_raw_force_6d()
                if f_raw is not None:
                    force_ok = True
                    logger.info(
                        "[GalbotOneGolf] Wrist force sensors ready: L=%s N, R=%s N",
                        np.round(f_raw[0:3], 2).tolist(),
                        np.round(f_raw[3:6], 2).tolist(),
                    )

            if not tf_ok:
                r_left, r_right = self._read_eef_rotmats()
                if r_left is not None and r_right is not None:
                    tf_ok = True
                    logger.info(
                        "[GalbotOneGolf] EEF TF ready (%s -> %s / %s)",
                        self.config.base_frame,
                        self.config.left_eef_frame,
                        self.config.right_eef_frame,
                    )

            if len(ready_cams) == len(CAMERA_NAMES) and state_ok and force_ok and tf_ok:
                return
            time.sleep(0.1)

        missing: list[str] = []
        for cam_name in CAMERA_NAMES:
            if cam_name not in ready_cams:
                missing.append(f"camera:{cam_name}")
        if not state_ok:
            missing.append("joints_and_grippers")
        if not force_ok:
            missing.append("wrist_force_sensors")
        if not tf_ok:
            missing.append(f"tf({self.config.base_frame}->{self.config.left_eef_frame}/{self.config.right_eef_frame})")
        raise TimeoutError(
            f"GalbotOneGolf sensor warmup timed out after {self.config.sensor_warmup_timeout_s:g}s; "
            f"missing: {', '.join(missing)}"
        )

    def _run_start_pose_reset(self) -> None:
        """Smoothly move grippers, dual arms + head, and optionally legs to the parcel-sorting start pose."""
        logger.info(
            "[GalbotOneGolf] Resetting to parcel-sorting start pose "
            "(arm/head=%.2f rad/s, leg=%s, gripper=%.3f m)...",
            self.config.start_pose_arm_speed_rad_s,
            "skipped" if self.config.skip_leg_reset else f"{self.config.start_pose_leg_speed_rad_s:.2f} rad/s",
            self.config.start_pose_gripper_m,
        )
        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        w = float(self.config.start_pose_gripper_m)
        st_lg = self._robot.set_gripper_command(left_group, w, 0.05, self.config.gripper_effort_n, False)
        st_rg = self._robot.set_gripper_command(right_group, w, 0.05, self.config.gripper_effort_n, False)
        if not _is_control_success(st_lg, self._sdk.ControlStatus) or not _is_control_success(
            st_rg, self._sdk.ControlStatus
        ):
            raise RuntimeError(f"Start-pose gripper open command failed: left={st_lg}, right={st_rg}")

        arm_head_names = list(LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES + HEAD_JOINT_NAMES)
        arm_head_targets = (
            list(self.config.start_pose_left_arm)
            + list(self.config.start_pose_right_arm)
            + list(self.config.start_pose_head)
        )
        t0 = time.monotonic()
        st_arm = self._robot.set_joint_positions(
            arm_head_targets,
            joint_names=arm_head_names,
            is_blocking=True,
            speed_rad_s=self.config.start_pose_arm_speed_rad_s,
            timeout_s=self.config.start_pose_timeout_s,
        )
        logger.info("[GalbotOneGolf] Arm + head reset -> %s (%.1fs)", st_arm, time.monotonic() - t0)
        if not _is_control_success(st_arm, self._sdk.ControlStatus):
            raise RuntimeError(f"Start-pose arm+head reset failed: {st_arm}")
        if self.config.start_pose_settle_arm_s > 0:
            time.sleep(self.config.start_pose_settle_arm_s)

        if not self.config.skip_leg_reset:
            t1 = time.monotonic()
            st_leg = self._robot.set_joint_positions(
                list(self.config.start_pose_leg),
                joint_names=list(LEG_JOINT_NAMES),
                is_blocking=True,
                speed_rad_s=self.config.start_pose_leg_speed_rad_s,
                timeout_s=self.config.start_pose_timeout_s,
            )
            logger.info("[GalbotOneGolf] Leg reset -> %s (%.1fs)", st_leg, time.monotonic() - t1)
            if not _is_control_success(st_leg, self._sdk.ControlStatus):
                raise RuntimeError(f"Start-pose leg reset failed: {st_leg}")
            if self.config.start_pose_settle_leg_s > 0:
                time.sleep(self.config.start_pose_settle_leg_s)

        state_16d = self._read_state_16d()
        expected_arm = np.array(
            list(self.config.start_pose_left_arm) + list(self.config.start_pose_right_arm),
            dtype=np.float64,
        )
        actual_arm = np.concatenate([state_16d[0:7], state_16d[8:15]])
        max_err = float(np.max(np.abs(expected_arm - actual_arm)))
        logger.info(
            "[GalbotOneGolf] Start-pose verified: max_arm_err=%.4f rad | grippers L=%.3fm R=%.3fm",
            max_err,
            float(state_16d[7]),
            float(state_16d[15]),
        )

    def _confirm_live_motion(self) -> None:
        prompt = (
            "\n[GalbotOneGolf] Ready to enter LIVE 30 Hz closed-loop motion.\n"
            "  Verify the physical E-stop is within reach and the dual-arm workspace is clear.\n"
            "  Press ENTER to start, or type 'q' + ENTER to abort: "
        )
        try:
            reply = self._confirm_fn(prompt)
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError("Live motion aborted before operator confirmation") from exc
        if reply is not None and reply.strip().lower() in {"q", "quit", "n", "no", "abort"}:
            raise RuntimeError("Live motion aborted by operator")

    def _read_state_16d(self) -> np.ndarray:
        arm_pos = self._robot.get_joint_positions([], list(ARM_JOINT_NAMES_14))
        if not arm_pos or len(arm_pos) != 14:
            got = 0 if not arm_pos else len(arm_pos)
            raise RuntimeError(f"Expected 14 arm joint positions, got {got}")

        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        left_gs = self._robot.get_gripper_state(left_group)
        right_gs = self._robot.get_gripper_state(right_group)
        if left_gs is None or right_gs is None:
            raise RuntimeError(
                f"Failed to read gripper state: left={left_gs is not None}, right={right_gs is not None}"
            )

        state_16d = np.empty(16, dtype=np.float32)
        state_16d[0:7] = np.asarray(arm_pos[0:7], dtype=np.float32)
        # Native meter width (0.00 ~ 0.10 m); NEVER scale by 100.
        state_16d[7] = float(left_gs.width)
        state_16d[8:15] = np.asarray(arm_pos[7:14], dtype=np.float32)
        state_16d[15] = float(right_gs.width)
        if not np.all(np.isfinite(state_16d)):
            raise RuntimeError(f"Non-finite values in 16D joint/gripper state: {state_16d}")

        left_eff = float(getattr(left_gs, "effort", 0.0))
        right_eff = float(getattr(right_gs, "effort", 0.0))
        self._last_gripper_efforts = (
            left_eff if np.isfinite(left_eff) else 0.0,
            right_eff if np.isfinite(right_eff) else 0.0,
        )
        return state_16d

    def _compensated_force_norm_lr(self) -> tuple[float, float]:
        """Recover compensated net wrist-force magnitudes (Newtons) from the latest asinh vector."""
        if self._last_asinh_force_6d is None:
            return (0.0, 0.0)
        asinh_vec = np.asarray(self._last_asinh_force_6d, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(asinh_vec)):
            return (float("nan"), float("nan"))
        f_net = float(self.config.force_asinh_scale_n) * np.sinh(asinh_vec)
        return (float(np.linalg.norm(f_net[0:3])), float(np.linalg.norm(f_net[3:6])))

    def _compensated_forces_sensor_and_base_6d(self) -> tuple[np.ndarray, np.ndarray]:
        """Return gravity-compensated wrist forces (N) in sensor frame and ``base_link`` frame."""
        comp_sensor = np.zeros(6, dtype=np.float64)
        comp_base = np.zeros(6, dtype=np.float64)
        if self._last_asinh_force_6d is None:
            return comp_sensor, comp_base
        asinh_vec = np.asarray(self._last_asinh_force_6d, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(asinh_vec)):
            return comp_sensor, comp_base
        comp_sensor = float(self.config.force_asinh_scale_n) * np.sinh(asinh_vec)
        left_pose, right_pose = self._last_eef_poses
        if self._force_processor is not None:
            if left_pose is not None:
                comp_base[0:3] = left_pose[2] @ (self._force_processor.left.R_se.T @ comp_sensor[0:3])
            if right_pose is not None:
                comp_base[3:6] = right_pose[2] @ (self._force_processor.right.R_se.T @ comp_sensor[3:6])
        return comp_sensor, comp_base

    def _read_raw_force_6d(self) -> np.ndarray | None:
        left_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE)
        right_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE)
        f_left = parse_force_xyz(left_fd)
        f_right = parse_force_xyz(right_fd)
        if f_left is None or f_right is None:
            return None
        return np.concatenate([f_left, f_right], axis=0)

    def _read_eef_poses(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ]:
        left_tf = self._robot.get_transform(
            self.config.base_frame, self.config.left_eef_frame, 0, self.config.tf_timeout_ms
        )
        right_tf = self._robot.get_transform(
            self.config.base_frame, self.config.right_eef_frame, 0, self.config.tf_timeout_ms
        )
        return parse_transform_pose(left_tf), parse_transform_pose(right_tf)

    def _read_eef_rotmats(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        left_pose, right_pose = self._read_eef_poses()
        return (None if left_pose is None else left_pose[2]), (None if right_pose is None else right_pose[2])

    def get_observation(self) -> RobotObservation:
        if not self._is_connected or self._robot is None or self._force_processor is None:
            raise DeviceNotConnectedError(f"{self} is not connected")

        # 1. Read and letterbox-resize the 3 RGB cameras (HEAD_LEFT, LEFT_ARM, RIGHT_ARM).
        obs: RobotObservation = {}
        raw_cam_bytes: dict[str, bytes] = {}
        model_imgs: dict[str, np.ndarray] = {}
        record_mcap = self._mcap_recorder is not None
        want_raw = record_mcap and self.config.mcap_image_mode in {"raw", "both"}
        want_model = record_mcap and self.config.mcap_image_mode in {"model_input", "both"}
        for cam_name in CAMERA_NAMES:
            sensor = getattr(self._sdk.SensorType, _CAMERA_SENSOR_ATTRS[cam_name])
            frame_dict = self._robot.get_rgb_data(sensor)
            rgb = decode_galbot_rgb(frame_dict)
            letterboxed = letterbox_resize_pad_uint8(rgb, self.config.image_height, self.config.image_width)
            obs[cam_name] = letterboxed
            if want_raw and isinstance(frame_dict, dict) and frame_dict.get("data"):
                raw_cam_bytes[cam_name] = bytes(frame_dict["data"])
            if want_model:
                model_imgs[cam_name] = letterboxed.copy()

        # 2. Read 16D dual-arm joints + native-meter gripper widths.
        state_16d = self._read_state_16d()

        # 3. Read 6D raw wrist forces and dual-arm 6-DoF EEF TF poses with drop protection.
        raw_force_6d = self._read_raw_force_6d()
        if raw_force_6d is None:
            self._consecutive_force_failures += 1
            if self._consecutive_force_failures >= self.config.max_consecutive_sensor_failures:
                raise RuntimeError(
                    f"Wrist force sensors returned invalid data for {self._consecutive_force_failures} consecutive ticks"
                )
            raw_force_for_filter = np.full(6, np.nan, dtype=np.float64)
            force_valid = False
        else:
            self._consecutive_force_failures = 0
            raw_force_for_filter = raw_force_6d
            force_valid = True

        left_pose, right_pose = self._read_eef_poses()
        r_left = None if left_pose is None else left_pose[2]
        r_right = None if right_pose is None else right_pose[2]
        left_tf_ok = r_left is not None
        right_tf_ok = r_right is not None
        tf_valid = left_tf_ok and right_tf_ok
        if not tf_valid:
            self._consecutive_tf_failures += 1
            if self._consecutive_tf_failures >= self.config.max_consecutive_sensor_failures:
                raise RuntimeError(
                    f"EEF TF lookup failed for {self._consecutive_tf_failures} consecutive ticks "
                    f"(left_ok={left_tf_ok}, right_ok={right_tf_ok})"
                )
        else:
            self._consecutive_tf_failures = 0

        asinh_force_6d = self._force_processor.step(
            state_16d,
            raw_force_for_filter,
            np.eye(3, dtype=np.float64) if r_left is None else r_left,
            np.eye(3, dtype=np.float64) if r_right is None else r_right,
            valid_tf=force_valid and tf_valid,
        )

        # Keep connect()-time probe from advancing the causal tare counter before tick 0.
        if self._reset_force_after_initial_probe:
            self._force_processor.reset()
            self._reset_force_after_initial_probe = False
        else:
            self._obs_step_count += 1

        self._last_state_16d = state_16d
        self._last_raw_force_6d = raw_force_6d
        self._last_asinh_force_6d = asinh_force_6d
        self._last_tf_ok = (left_tf_ok, right_tf_ok)
        self._last_eef_poses = (left_pose, right_pose)
        self._last_raw_camera_bytes = raw_cam_bytes
        self._last_model_images = model_imgs

        state_22d = np.concatenate([state_16d, asinh_force_6d], axis=0).astype(np.float32)
        for name, value in zip(STATE_NAMES_22, state_22d, strict=True):
            obs[name] = float(value)
        return obs

    def _send_arm_positions(self, arm_14: np.ndarray) -> None:
        cmds = []
        for pos in arm_14:
            cmd = self._sdk.JointCommand()
            cmd.position = float(pos)
            cmds.append(cmd)
        st = self._robot.set_joint_commands(
            cmds,
            joint_names=list(ARM_JOINT_NAMES_14),
            time_from_start_s=self.config.time_from_start_s,
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_trajectory()
            raise RuntimeError(f"GalbotRobot.set_joint_commands() failed with status {st}")

    def _send_gripper_joint_commands(
        self,
        left_plan: GripperCommandPlan | None,
        right_plan: GripperCommandPlan | None,
    ) -> None:
        cmds = []
        groups = []
        for side, plan in (("left", left_plan), ("right", right_plan)):
            if plan is None or not plan.should_send:
                continue
            cmd = self._sdk.JointCommand()
            cmd.position = float(plan.width_m)
            cmd.velocity = float(plan.velocity_mps)
            cmd.effort = float(plan.effort)
            cmds.append(cmd)
            group_attr = f"{side}_gripper"
            groups.append(getattr(self._sdk.G1JointGroup, group_attr, group_attr))
        if not cmds:
            return
        st = self._robot.set_joint_commands(
            cmds,
            joint_groups=groups,
            time_from_start_s=self.config.time_from_start_s,
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_trajectory()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(grippers={groups}) failed with status {st}")

    def _send_gripper_width(self, side: str, width_m: float) -> None:
        group_attr = f"{side}_gripper"
        group = getattr(self._sdk.G1JointGroup, group_attr, group_attr)
        st = self._robot.set_gripper_command(
            group,
            float(width_m),
            self.config.gripper_velocity_mps,
            self.config.gripper_effort_n,
            False,
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_trajectory()
            raise RuntimeError(f"GalbotRobot.set_gripper_command({group_attr}) failed with status {st}")

    def _safe_stop_trajectory(self) -> None:
        if self._robot is None or self.config.dry_run:
            return
        try:
            st = self._robot.stop_trajectory_execution()
            logger.warning("[GalbotOneGolf] stop_trajectory_execution() -> %s", st)
        except Exception:
            logger.exception("[GalbotOneGolf] stop_trajectory_execution() raised an exception")

    def send_action(self, action: RobotAction) -> RobotAction:
        if not self._is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self} is not connected")

        expected_keys = tuple(self.action_features)
        missing = [k for k in expected_keys if k not in action]
        if missing:
            raise ValueError(f"Action dict is missing required keys: {missing}")

        raw_vec = np.array([float(action[k]) for k in expected_keys], dtype=np.float32)
        decoded: DecodedParcelAction | None = None
        if self.config.include_anchor_action:
            decoded = split_parcel_action(raw_vec, active_threshold=self.config.anchor_active_threshold)
            target_16d = decoded.robot_action_16d
        else:
            target_16d = raw_vec[:16]

        measured_16d = self._last_state_16d if self._last_state_16d is not None else self._read_state_16d()
        force_norm_lr = self._compensated_force_norm_lr()
        anchor_active = None if decoded is None else decoded.anchor_active

        try:
            result = self._safety_guard.evaluate(
                target_16d,
                measured_16d,
                dry_run=self.config.dry_run,
                wrist_force_norm_lr=force_norm_lr,
                anchor_active=anchor_active,
                gripper_efforts_lr=self._last_gripper_efforts,
            )
        except SafetyViolationError as exc:
            self._safe_stop_trajectory()
            ts_ns = self._next_wall_ts_ns()
            crash_step = self._action_step_count + 1
            self._write_jsonl_violation(
                step=crash_step,
                ts_ns=ts_ns,
                target_16d=target_16d,
                measured_16d=measured_16d,
                decoded=decoded,
                safety_violation=str(exc),
            )
            self._enqueue_mcap_tick(
                step=crash_step,
                ts_ns=ts_ns,
                target_16d=target_16d,
                measured_16d=measured_16d,
                applied_16d=None,
                result=None,
                decoded=decoded,
                safety_violation=str(exc),
            )
            raise

        if not self.config.dry_run:
            self._send_arm_positions(result.arm_cmd_14)
            if self.config.gripper_control_mode == "joint":
                self._send_gripper_joint_commands(result.left_gripper_plan, result.right_gripper_plan)
            else:
                if result.send_left_gripper:
                    self._send_gripper_width("left", result.left_gripper_m)
                if result.send_right_gripper:
                    self._send_gripper_width("right", result.right_gripper_m)
            self._safety_guard.commit(result, measured_16d)

        self._action_step_count += 1
        ts_ns = self._next_wall_ts_ns()
        applied_16d = assemble_16d(result.arm_cmd_14, result.left_gripper_m, result.right_gripper_m)
        self._emit_diagnostics(target_16d, measured_16d, result, decoded, ts_ns=ts_ns)
        self._enqueue_mcap_tick(
            step=self._action_step_count,
            ts_ns=ts_ns,
            target_16d=target_16d,
            measured_16d=measured_16d,
            applied_16d=applied_16d,
            result=result,
            decoded=decoded,
        )

        applied: RobotAction = {
            name: float(applied_16d[idx]) for idx, name in enumerate(ACTION_NAMES_23[:16])
        }
        if self.config.include_anchor_action:
            for idx, name in enumerate(ACTION_NAMES_23[16:], start=16):
                applied[name] = float(raw_vec[idx])
        return applied

    def _next_wall_ts_ns(self) -> int:
        now_ns = time.time_ns()
        ts_ns = now_ns if now_ns > self._last_mcap_ts_ns else self._last_mcap_ts_ns + 1
        self._last_mcap_ts_ns = ts_ns
        return ts_ns

    def _write_jsonl_violation(
        self,
        *,
        step: int,
        ts_ns: int,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        decoded: DecodedParcelAction | None,
        safety_violation: str,
    ) -> None:
        if self._telemetry_file is None:
            return
        force_l, force_r = self._compensated_force_norm_lr()
        record: dict[str, Any] = {
            "ts_wall_ns": ts_ns,
            "ts_iso": datetime.fromtimestamp(ts_ns / 1e9).astimezone().isoformat(timespec="milliseconds"),
            "ts_monotonic": time.monotonic(),
            "step": int(step),
            "dry_run": self.config.dry_run,
            "phase": "safety_violation",
            "safety_violation": safety_violation,
            "measured_16d": _finite_list(np.asarray(measured_16d, dtype=np.float64)),
            "target_16d": _finite_list(np.asarray(target_16d, dtype=np.float64)),
            "applied_16d": None,
            "gripper_mode": self.config.gripper_control_mode,
            "send_gripper": [False, False],
            "gripper_hold": [False, False],
            "gripper_effort_meas": [float(self._last_gripper_efforts[0]), float(self._last_gripper_efforts[1])],
            "wrist_force_norm_lr_n": [
                force_l if math.isfinite(force_l) else None,
                force_r if math.isfinite(force_r) else None,
            ],
            "tf_ok": list(self._last_tf_ok),
            "raw_force_6d": None
            if self._last_raw_force_6d is None
            else _finite_list(self._last_raw_force_6d),
            "asinh_force_6d": None
            if self._last_asinh_force_6d is None
            else _finite_list(self._last_asinh_force_6d),
        }
        if decoded is not None:
            record["anchor"] = {
                "xyz": _finite_list(decoded.anchor_xyz),
                "size": _finite_list(decoded.anchor_size),
                "active_score": decoded.anchor_active_score
                if math.isfinite(decoded.anchor_active_score)
                else None,
                "active": decoded.anchor_active,
            }
        self._telemetry_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._telemetry_file.flush()

    def _emit_diagnostics(
        self,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        result: SafetyFilterResult,
        decoded: DecodedParcelAction | None,
        *,
        ts_ns: int,
    ) -> None:
        phase_changed = self._prev_safety_phase is not None and self._prev_safety_phase != result.phase
        self._prev_safety_phase = result.phase
        clamped_any = (
            result.hit_soft_limit
            or result.hit_tracking_lead_clamp
            or result.hit_soft_force_limit
            or result.hit_anchor_hold
        )
        should_log = (
            self._action_step_count == 1
            or phase_changed
            or clamped_any
            or (
                self.config.log_every_n_steps > 0
                and self._action_step_count % self.config.log_every_n_steps == 0
            )
        )

        left_hold = bool(result.left_gripper_plan and result.left_gripper_plan.stall_hold_active)
        right_hold = bool(result.right_gripper_plan and result.right_gripper_plan.stall_hold_active)

        def _grip_tag(send: bool, plan: GripperCommandPlan | None) -> str:
            if plan is not None and plan.stall_hold_active:
                return "HOLD_Q" if plan.quiet_skipped else "HOLD"
            if send:
                return "TX"
            return "SKIP" if self.config.gripper_control_mode == "joint" else "DB"

        if should_log:
            tare_l = self._force_processor.left._cnt_s if self._force_processor is not None else 0
            tare_r = self._force_processor.right._cnt_s if self._force_processor is not None else 0
            tare_n = self.config.force_causal_tare_frames
            f_raw_str = (
                "unavailable"
                if self._last_raw_force_6d is None
                else f"L={np.round(self._last_raw_force_6d[0:3], 2).tolist()} R={np.round(self._last_raw_force_6d[3:6], 2).tolist()}N"
            )
            f_asinh_str = (
                "unavailable"
                if self._last_asinh_force_6d is None
                else f"L={np.round(self._last_asinh_force_6d[0:3].astype(np.float64), 3).tolist()} R={np.round(self._last_asinh_force_6d[3:6].astype(np.float64), 3).tolist()}"
            )
            anchor_str = ""
            if decoded is not None:
                anchor_str = (
                    f" | anchor xyz={np.round(decoded.anchor_xyz.astype(np.float64), 3).tolist()} "
                    f"size={np.round(decoded.anchor_size.astype(np.float64), 3).tolist()} "
                    f"active={decoded.anchor_active_score:.2f}({'ON' if decoded.anchor_active else 'OFF'})"
                )
            flags = []
            if result.hit_soft_limit:
                flags.append("SOFT_LIM")
            if result.hit_velocity_limit:
                flags.append("VEL_LIM")
            if result.hit_tracking_lead_clamp:
                flags.append(f"LEAD_CLAMP({result.consecutive_lead_clamps})")
            if result.hit_soft_force_limit:
                flags.append(f"SOFT_FORCE(L={result.left_force_norm_n:.1f}N,R={result.right_force_norm_n:.1f}N)")
            if result.hit_anchor_hold:
                flags.append(f"ANCHOR_HOLD({result.consecutive_anchor_inactive})")
            if left_hold or right_hold:
                flags.append(f"GRIP_HOLD(L={int(left_hold)},R={int(right_hold)})")
            flag_str = f" flags=[{','.join(flags)}]" if flags else ""
            logger.info(
                "[GalbotOneGolf step=%d phase=%s] gap=%.3frad delta=%.3frad lead=%.3frad | "
                "grip[%s] L=%.3f->%.3fm(%s) R=%.3f->%.3fm(%s) | tf=L:%s/R:%s tare=%d,%d/%d | "
                "|F|=L%.1f/R%.1fN ft_raw=%s ft_asinh=%s%s%s",
                self._action_step_count,
                result.phase,
                result.max_target_gap_rad,
                result.max_cmd_delta_rad,
                result.max_tracking_lead_rad,
                self.config.gripper_control_mode,
                float(measured_16d[7]),
                result.left_gripper_m,
                _grip_tag(result.send_left_gripper, result.left_gripper_plan),
                float(measured_16d[15]),
                result.right_gripper_m,
                _grip_tag(result.send_right_gripper, result.right_gripper_plan),
                "OK" if self._last_tf_ok[0] else "BAD",
                "OK" if self._last_tf_ok[1] else "BAD",
                tare_l,
                tare_r,
                tare_n,
                result.left_force_norm_n,
                result.right_force_norm_n,
                f_raw_str,
                f_asinh_str,
                anchor_str,
                flag_str,
            )

        if self._telemetry_file is not None:
            record: dict[str, Any] = {
                "ts_wall_ns": ts_ns,
                "ts_iso": datetime.fromtimestamp(ts_ns / 1e9).astimezone().isoformat(timespec="milliseconds"),
                "ts_monotonic": time.monotonic(),
                "step": self._action_step_count,
                "dry_run": self.config.dry_run,
                "phase": result.phase,
                "measured_16d": np.asarray(measured_16d, dtype=np.float64).tolist(),
                "target_16d": np.asarray(target_16d, dtype=np.float64).tolist(),
                "applied_16d": assemble_16d(
                    result.arm_cmd_14, result.left_gripper_m, result.right_gripper_m
                ).tolist(),
                "gripper_mode": self.config.gripper_control_mode,
                "send_gripper": [result.send_left_gripper, result.send_right_gripper],
                "gripper_hold": [left_hold, right_hold],
                "gripper_effort_meas": [float(self._last_gripper_efforts[0]), float(self._last_gripper_efforts[1])],
                "max_target_gap_rad": result.max_target_gap_rad,
                "max_cmd_delta_rad": result.max_cmd_delta_rad,
                "max_tracking_lead_rad": result.max_tracking_lead_rad,
                "hit_soft_limit": result.hit_soft_limit,
                "hit_velocity_limit": result.hit_velocity_limit,
                "hit_tracking_lead_clamp": result.hit_tracking_lead_clamp,
                "wrist_force_norm_lr_n": [result.left_force_norm_n, result.right_force_norm_n],
                "hit_soft_force_limit": result.hit_soft_force_limit,
                "hit_anchor_hold": result.hit_anchor_hold,
                "tf_ok": list(self._last_tf_ok),
                "raw_force_6d": None
                if self._last_raw_force_6d is None
                else self._last_raw_force_6d.tolist(),
                "asinh_force_6d": None
                if self._last_asinh_force_6d is None
                else self._last_asinh_force_6d.tolist(),
            }
            if decoded is not None:
                record["anchor"] = {
                    "xyz": decoded.anchor_xyz.tolist(),
                    "size": decoded.anchor_size.tolist(),
                    "active_score": decoded.anchor_active_score,
                    "active": decoded.anchor_active,
                }
            self._telemetry_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._telemetry_file.flush()

    def _enqueue_mcap_tick(
        self,
        *,
        step: int,
        ts_ns: int,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        applied_16d: np.ndarray | None,
        result: SafetyFilterResult | None,
        decoded: DecodedParcelAction | None,
        safety_violation: str = "",
    ) -> None:
        if self._mcap_recorder is None:
            return

        comp_sensor_6d, comp_base_6d = self._compensated_forces_sensor_and_base_6d()
        asinh_6d = (
            np.zeros(6, dtype=np.float64)
            if self._last_asinh_force_6d is None
            else np.asarray(self._last_asinh_force_6d, dtype=np.float64).reshape(6).copy()
        )
        raw_f6 = (
            None
            if self._last_raw_force_6d is None
            else np.asarray(self._last_raw_force_6d, dtype=np.float64).reshape(6).copy()
        )
        tare_l = self._force_processor.left._cnt_s if self._force_processor is not None else 0
        tare_r = self._force_processor.right._cnt_s if self._force_processor is not None else 0

        payload = McapTickPayload(
            ts_ns=ts_ns,
            step=int(step),
            dry_run=bool(self.config.dry_run),
            gripper_mode=str(self.config.gripper_control_mode),
            measured_16d=np.asarray(measured_16d, dtype=np.float64).reshape(16).copy(),
            target_16d=np.asarray(target_16d, dtype=np.float64).reshape(16).copy(),
            applied_16d=None
            if applied_16d is None
            else np.asarray(applied_16d, dtype=np.float64).reshape(16).copy(),
            gripper_efforts_lr=self._last_gripper_efforts,
            raw_force_6d=raw_f6,
            comp_sensor_force_6d=comp_sensor_6d,
            comp_base_force_6d=comp_base_6d,
            asinh_force_6d=asinh_6d,
            tare_counts_lr=(tare_l, tare_r),
            left_eef_pose=self._last_eef_poses[0],
            right_eef_pose=self._last_eef_poses[1],
            decoded_anchor=decoded,
            safety_result=result,
            safety_violation=safety_violation,
            raw_camera_bytes=dict(self._last_raw_camera_bytes) if self._last_raw_camera_bytes else None,
            model_images_rgb=dict(self._last_model_images) if self._last_model_images else None,
        )
        self._mcap_recorder.record(payload)

    def hold(self) -> None:
        """Retain the last committed safe arm target without advancing motion."""
        if not self._is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        if self.config.dry_run:
            return
        measured_16d = self._last_state_16d if self._last_state_16d is not None else self._read_state_16d()
        hold_arm = self._safety_guard.hold_target(measured_16d)
        self._send_arm_positions(hold_arm)

    def disconnect(self) -> None:
        robot = self._robot
        self._robot = None
        self._is_connected = False

        if robot is not None:
            if not self.config.dry_run:
                try:
                    st = robot.stop_trajectory_execution()
                    logger.info("[GalbotOneGolf] disconnect stop_trajectory_execution() -> %s", st)
                except Exception:
                    logger.exception("[GalbotOneGolf] stop_trajectory_execution() failed during disconnect")
            try:
                robot.request_shutdown()
            except Exception:
                logger.exception("[GalbotOneGolf] request_shutdown() failed during disconnect")
            try:
                robot.wait_for_shutdown()
            except Exception:
                logger.exception("[GalbotOneGolf] wait_for_shutdown() failed during disconnect")
            try:
                robot.destroy()
            except Exception:
                logger.exception("[GalbotOneGolf] destroy() failed during disconnect")

        if self._telemetry_file is not None:
            try:
                self._telemetry_file.close()
            except Exception:
                logger.exception("[GalbotOneGolf] Failed to close telemetry log file")
            self._telemetry_file = None

        if self._mcap_recorder is not None:
            recorder = self._mcap_recorder
            self._mcap_recorder = None
            try:
                recorder.close()
            except Exception:
                logger.exception("[GalbotOneGolf] Failed to close MCAP recorder")
