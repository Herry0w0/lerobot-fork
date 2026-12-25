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

"""Galbot G1 (galbot_one_golf) LeRobot hardware plugin for 28D-state / 17D-chassis rollout."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_galbot_one_golf import (
    ACTION_NAMES_17,
    ARM_JOINT_NAMES_14,
    CAMERA_NAMES,
    HEAD_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    STATE_NAMES_28,
    GalbotOneGolfConfig,
)
from .mcap_recorder import GalbotMcapRecorder, McapTickPayload
from .safety import (
    GalbotSafetyGuard,
    GripperCommandPlan,
    SafetyFilterResult,
    SafetyViolationError,
    assemble_17d,
)

logger = logging.getLogger(__name__)

_CAMERA_SENSOR_ATTRS: dict[str, str] = {
    "head_left": "HEAD_LEFT_CAMERA",
    "left_arm": "LEFT_ARM_CAMERA",
    "right_arm": "RIGHT_ARM_CAMERA",
}


def _load_galbot_sdk() -> Any:
    """Lazily import ``galbot_sdk.g1`` so the plugin stays testable off-robot."""
    try:
        return importlib.import_module("galbot_sdk.g1")
    except ImportError as exc:
        raise ImportError(
            "Failed to import 'galbot_sdk.g1'. Ensure PYTHONPATH and LD_LIBRARY_PATH include "
            "the GalbotSDK library directory (e.g. /data/galbot/lib)."
        ) from exc


def _is_control_success(status: Any, control_status_cls: Any) -> bool:
    success_enum = getattr(control_status_cls, "SUCCESS", None)
    if success_enum is not None and status == success_enum:
        return True
    return str(status).startswith("ControlStatus.SUCCESS")


def letterbox_resize_pad_uint8(
    image_hwc: np.ndarray,
    target_height: int = 224,
    target_width: int = 224,
) -> np.ndarray:
    """Aspect-preserving centered black letterbox to ``(target_height, target_width, 3)`` uint8.

    Matches training-time ``resize_with_pad_torch`` (float32 bilinear, ``align_corners=False``).
    """
    arr = np.asarray(image_hwc)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected HWC uint8 RGB image, got shape={arr.shape}, dtype={arr.dtype}")
    cur_h, cur_w = arr.shape[:2]
    if cur_h == target_height and cur_w == target_width:
        return np.ascontiguousarray(arr)

    ratio = max(cur_w / target_width, cur_h / target_height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    resized = F.interpolate(tensor, size=(resized_h, resized_w), mode="bilinear", align_corners=False).clamp_(0.0, 1.0)
    resized_u8 = (resized * 255.0).round().clamp_(0.0, 255.0).to(torch.uint8)[0].permute(1, 2, 0).numpy()

    pad_h0 = (target_height - resized_h) // 2
    pad_w0 = (target_width - resized_w) // 2
    out = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    out[pad_h0 : pad_h0 + resized_h, pad_w0 : pad_w0 + resized_w] = resized_u8
    return out


def decode_galbot_rgb(frame_dict: dict[str, Any] | None) -> np.ndarray:
    """Decode a GalbotSDK compressed RGB message into an HWC uint8 RGB array."""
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


def parse_wrench_6d(force_dict: dict[str, Any] | None) -> np.ndarray | None:
    """Extract raw 6D wrench ``[fx, fy, fz, tx, ty, tz]`` (N, N*m) from GalbotSDK force data."""
    if not isinstance(force_dict, dict) or not force_dict:
        return None
    force = force_dict.get("force")
    torque = force_dict.get("torque")
    if not isinstance(force, dict) or not isinstance(torque, dict):
        return None
    try:
        vals = np.array(
            [
                float(force["x"]),
                float(force["y"]),
                float(force["z"]),
                float(torque["x"]),
                float(torque["y"]),
                float(torque["z"]),
            ],
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError):
        return None
    return vals if np.all(np.isfinite(vals)) else None


def _sanitize_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "rollout"


def build_rollout_log_paths(
    config: GalbotOneGolfConfig,
    *,
    now: datetime | None = None,
) -> tuple[Path | None, Path | None]:
    """Generate collision-free timestamped ``(jsonl_path, mcap_path)`` under ``config.log_dir``."""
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


class GalbotOneGolf(Robot):
    """Galbot G1 Robot plugin for native ``lerobot-rollout`` (28D raw-FT state / 17D chassis action)."""

    config_class = GalbotOneGolfConfig
    name = "galbot_one_golf"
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
        self._sdk_initialized: bool = False
        self._controllers_started: bool = False
        self._is_connected: bool = False
        self._safety_guard = GalbotSafetyGuard(config)

        self._last_state_16d: np.ndarray | None = None
        self._last_wrench_12d: np.ndarray = np.zeros(12, dtype=np.float64)
        self._last_raw_camera_bytes: dict[str, bytes] = {}
        self._last_model_images: dict[str, np.ndarray] = {}
        self._last_wall_ts_ns: int = 0
        self._chassis_lock = threading.Lock()
        self._chassis_moving: bool = False
        self._last_chassis_cmd_mono: float = 0.0
        self._chassis_watchdog_stop = threading.Event()
        self._chassis_watchdog_thread: threading.Thread | None = None
        self._consecutive_force_failures: int = 0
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
        for name in STATE_NAMES_28:
            features[name] = float
        return features

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(ACTION_NAMES_17, float)

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def telemetry_log_path(self) -> Path | None:
        return self._telemetry_log_path

    @property
    def mcap_log_path(self) -> Path | None:
        return self._mcap_log_path

    def calibrate(self) -> None:
        """No offline calibration is needed for raw 12D wrist F/T."""

    def configure(self) -> None:
        """Controller activation and start-pose setup occur in connect()."""

    def reset_episode(self) -> None:
        self._safety_guard.reset()
        self._last_raw_camera_bytes = {}
        self._last_model_images = {}
        with self._chassis_lock:
            self._chassis_moving = False
            self._last_chassis_cmd_mono = 0.0
        self._consecutive_force_failures = 0
        self._action_step_count = 0
        self._prev_safety_phase = None

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected")

        # Fail-fast on missing foxglove-sdk WITHOUT dlopen-ing its native .so before GalbotSDK init.
        if self.config.log_dir and self.config.record_mcap:
            if importlib.util.find_spec("foxglove") is None:
                raise ImportError(
                    "MCAP recording (--robot.record_mcap=true) requires 'foxglove-sdk'. "
                    "Install with: pip install 'foxglove-sdk>=0.25.1,<0.33.0'"
                )

        self._sdk = self._sdk_loader()
        robot = self._sdk.GalbotRobot()
        sensor_set = {getattr(self._sdk.SensorType, attr) for attr in _CAMERA_SENSOR_ATTRS.values()}

        self._robot = robot
        try:
            logger.info("[GalbotOneGolf] Initializing GalbotRobot SDK (%d cameras)...", len(sensor_set))
            if not robot.init(sensor_set):
                raise RuntimeError("GalbotRobot.init() returned False")
            self._sdk_initialized = True
            logger.info(
                "[GalbotOneGolf] GalbotRobot.init() succeeded; waiting %.1fs...", self.config.sdk_init_wait_s
            )
            if self.config.sdk_init_wait_s > 0:
                time.sleep(self.config.sdk_init_wait_s)

            self._warmup_sensors()

            if self.config.dry_run:
                logger.warning(
                    "[GalbotOneGolf] DRY-RUN enabled: controllers will NOT be started and no arm, "
                    "gripper, or chassis commands will be dispatched."
                )
            else:
                st = robot.start_controller("all")
                logger.info("[GalbotOneGolf] start_controller('all') -> %s", st)
                if not _is_control_success(st, self._sdk.ControlStatus):
                    raise RuntimeError(
                        f"GalbotRobot.start_controller('all') failed ({st}); check E-stop and motor enable state"
                    )
                self._controllers_started = True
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
                    image_mode=self.config.mcap_image_mode,  # type: ignore[arg-type]
                    jpeg_quality=self.config.mcap_jpeg_quality,
                    queue_maxsize=self.config.mcap_queue_maxsize,
                )
                logger.info(
                    "[GalbotOneGolf] Recording Foxglove MCAP to %s (image_mode=%s, queue=%d)",
                    mcap_path,
                    self.config.mcap_image_mode,
                    self.config.mcap_queue_maxsize,
                )

            self.reset_episode()
            self._start_chassis_watchdog()
            self._is_connected = True
            logger.info(
                "[GalbotOneGolf] Connected (dry_run=%s | 28S/17A | chassis=%s[max=%.2frad/s dz=%.2f sw_wd=%.2fs] | "
                "gripper=joint[stall_hold=%s] | soft_margin=%.3frad | raw_force_stop=%.0fN)",
                self.config.dry_run,
                self.config.enable_chassis,
                self.config.chassis_max_angular_vel_z,
                self.config.chassis_deadzone_rad_s,
                self.config.chassis_watchdog_timeout_s,
                self.config.gripper_hold_on_stall,
                self.config.soft_limit_margin_rad,
                self.config.hard_raw_force_limit_n,
            )
        except BaseException:
            self.disconnect()
            raise

    def _warmup_sensors(self) -> None:
        deadline = time.monotonic() + float(self.config.sensor_warmup_timeout_s)
        ready_cams: set[str] = set()
        state_ok = False
        force_ok = False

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
                w12 = self._read_raw_wrench_12d()
                if w12 is not None:
                    force_ok = True
                    self._last_wrench_12d = w12
                    logger.info(
                        "[GalbotOneGolf] 12D raw wrist F/T ready: L_F=%s N, R_F=%s N",
                        np.round(w12[0:3], 2).tolist(),
                        np.round(w12[6:9], 2).tolist(),
                    )

            if len(ready_cams) == len(CAMERA_NAMES) and state_ok and force_ok:
                return
            time.sleep(0.1)

        missing = [f"camera:{c}" for c in CAMERA_NAMES if c not in ready_cams]
        if not state_ok:
            missing.append("joints_and_grippers")
        if not force_ok:
            missing.append("wrist_ft_12d")
        raise TimeoutError(
            f"GalbotOneGolf sensor warmup timed out after {self.config.sensor_warmup_timeout_s:g}s; "
            f"missing: {', '.join(missing)}"
        )

    def _run_start_pose_reset(self) -> None:
        logger.info(
            "[GalbotOneGolf] Resetting to start pose (arm/head=%.2f rad/s, leg=%s, gripper=%.3f m)...",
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

    def _confirm_live_motion(self) -> None:
        chassis_note = (
            f"ENABLED (max |wz|={self.config.chassis_max_angular_vel_z:.2f} rad/s)"
            if self.config.enable_chassis
            else "DISABLED (arms-only)"
        )
        prompt = (
            f"\n[GalbotOneGolf] Ready to enter LIVE 30 Hz closed-loop motion (chassis={chassis_note}).\n"
            "  Verify the physical E-stop is within reach and the dual-arm + rotation clearance is clear.\n"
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
        return state_16d

    def _read_raw_wrench_12d(self) -> np.ndarray | None:
        left_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE)
        right_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE)
        w_left = parse_wrench_6d(left_fd)
        w_right = parse_wrench_6d(right_fd)
        if w_left is None or w_right is None:
            return None
        return np.concatenate([w_left, w_right], axis=0)

    def _raw_force_norm_lr(self) -> tuple[float, float]:
        w12 = self._last_wrench_12d
        return (float(np.linalg.norm(w12[0:3])), float(np.linalg.norm(w12[6:9])))

    def get_observation(self) -> RobotObservation:
        if not self._is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self} is not connected")

        # 1. Read 3 RGB cameras (HEAD_LEFT, LEFT_ARM, RIGHT_ARM) -> BGR->RGB -> 224x224 letterbox.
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

        # 3. Read 12D raw wrist 6D F/T (no gravity taring or TF required) with drop protection.
        wrench_12d = self._read_raw_wrench_12d()
        if wrench_12d is None:
            self._consecutive_force_failures += 1
            if self._consecutive_force_failures >= self.config.max_consecutive_sensor_failures:
                raise RuntimeError(
                    f"Wrist F/T sensors returned invalid data for {self._consecutive_force_failures} consecutive ticks"
                )
            wrench_12d = self._last_wrench_12d
        else:
            self._consecutive_force_failures = 0
            self._last_wrench_12d = wrench_12d

        self._last_state_16d = state_16d
        self._last_raw_camera_bytes = raw_cam_bytes
        self._last_model_images = model_imgs

        state_28d = np.concatenate([state_16d, wrench_12d.astype(np.float32)], axis=0)
        for name, value in zip(STATE_NAMES_28, state_28d, strict=True):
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
            self._safe_stop_all()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(arms) failed with status {st}")

    def _send_gripper_joint_commands(
        self, left_plan: GripperCommandPlan, right_plan: GripperCommandPlan
    ) -> None:
        cmds = []
        groups = []
        for side, plan in (("left", left_plan), ("right", right_plan)):
            if not plan.should_send:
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
            self._safe_stop_all()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(grippers={groups}) failed with status {st}")

    def _start_chassis_watchdog(self) -> None:
        if (
            self.config.dry_run
            or not self.config.enable_chassis
            or self.config.chassis_watchdog_timeout_s <= 0.0
        ):
            return
        self._chassis_watchdog_stop.clear()
        self._chassis_watchdog_thread = threading.Thread(
            target=self._chassis_watchdog_loop,
            name="galbot-chassis-watchdog",
            daemon=True,
        )
        self._chassis_watchdog_thread.start()

    def _stop_chassis_watchdog(self) -> None:
        self._chassis_watchdog_stop.set()
        thread = self._chassis_watchdog_thread
        self._chassis_watchdog_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _chassis_watchdog_loop(self) -> None:
        timeout_s = float(self.config.chassis_watchdog_timeout_s)
        poll_s = max(0.01, min(0.05, timeout_s / 4.0))
        while not self._chassis_watchdog_stop.wait(poll_s):
            with self._chassis_lock:
                robot = self._robot
                if (
                    robot is None
                    or not self._controllers_started
                    or not self._chassis_moving
                    or (time.monotonic() - self._last_chassis_cmd_mono) < timeout_s
                ):
                    continue
                try:
                    st = robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
                    logger.warning(
                        "[GalbotOneGolf] Chassis watchdog expired (%.2fs without command); "
                        "published zero velocity -> %s",
                        timeout_s,
                        st,
                    )
                except Exception:
                    logger.exception("[GalbotOneGolf] Chassis watchdog zero-velocity publish failed")
                finally:
                    self._chassis_moving = False

    def _send_chassis_velocity(self, wz: float) -> None:
        if abs(wz) > 0.0:
            # Always pass duration_s=0.0: GalbotSDK's duration_s > 0 synchronously nanosleeps
            # and calls stop_base() in the caller thread, stalling the 30 Hz control loop.
            with self._chassis_lock:
                st = self._robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, float(wz)], 0.0)
                ok = _is_control_success(st, self._sdk.ControlStatus)
                if ok:
                    self._chassis_moving = True
                    self._last_chassis_cmd_mono = time.monotonic()
            if not ok:
                self._safe_stop_all()
                raise RuntimeError(f"GalbotRobot.set_base_velocity(wz={wz:.3f}) failed with status {st}")
            return

        zero_failed_status: Any = None
        with self._chassis_lock:
            if not self._chassis_moving:
                return
            st = self._robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
            if _is_control_success(st, self._sdk.ControlStatus):
                self._chassis_moving = False
            else:
                zero_failed_status = st
        if zero_failed_status is not None:
            self._safe_stop_all()
            raise RuntimeError(
                f"GalbotRobot.set_base_velocity(wz=0.0) failed with status {zero_failed_status}"
            )

    def _safe_stop_base(self, *, only_if_moving: bool = False) -> None:
        with self._chassis_lock:
            if (
                self._robot is None
                or self.config.dry_run
                or not self._controllers_started
                or (not self.config.enable_chassis and not self._chassis_moving)
                or (only_if_moving and not self._chassis_moving)
            ):
                self._chassis_moving = False
                return
            try:
                st = self._robot.stop_base()
                if self._chassis_moving:
                    logger.info("[GalbotOneGolf] stop_base() -> %s", st)
            except Exception:
                logger.exception("[GalbotOneGolf] stop_base() raised an exception")
            finally:
                self._chassis_moving = False

    def _safe_stop_trajectory(self) -> None:
        if self._robot is None or self.config.dry_run or not self._controllers_started:
            return
        try:
            st = self._robot.stop_trajectory_execution()
            logger.warning("[GalbotOneGolf] stop_trajectory_execution() -> %s", st)
        except Exception:
            logger.exception("[GalbotOneGolf] stop_trajectory_execution() raised an exception")

    def _safe_stop_all(self) -> None:
        self._safe_stop_base()
        self._safe_stop_trajectory()

    def _next_wall_ts_ns(self) -> int:
        now_ns = time.time_ns()
        ts_ns = now_ns if now_ns > self._last_wall_ts_ns else self._last_wall_ts_ns + 1
        self._last_wall_ts_ns = ts_ns
        return ts_ns

    def send_action(self, action: RobotAction) -> RobotAction:
        if not self._is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self} is not connected")

        missing = [k for k in ACTION_NAMES_17 if k not in action]
        if missing:
            raise ValueError(f"Action dict is missing required keys: {missing}")

        target_17d = np.array([float(action[k]) for k in ACTION_NAMES_17], dtype=np.float32)
        measured_16d = self._last_state_16d if self._last_state_16d is not None else self._read_state_16d()
        raw_force_norm_lr = self._raw_force_norm_lr()

        try:
            result = self._safety_guard.evaluate(
                target_17d,
                measured_16d,
                dry_run=self.config.dry_run,
                raw_force_norm_lr=raw_force_norm_lr,
            )
        except SafetyViolationError as exc:
            self._safe_stop_all()
            ts_ns = self._next_wall_ts_ns()
            self._record_tick(
                step=self._action_step_count + 1,
                ts_ns=ts_ns,
                measured_16d=measured_16d,
                target_17d=target_17d,
                applied_17d=None,
                result=None,
                raw_force_norm_lr=raw_force_norm_lr,
                safety_violation=str(exc),
            )
            raise

        if not self.config.dry_run:
            self._send_arm_positions(result.arm_cmd_14)
            self._send_gripper_joint_commands(result.left_gripper_plan, result.right_gripper_plan)
            self._send_chassis_velocity(result.chassis_wz)
            self._safety_guard.commit(result, measured_16d)

        self._action_step_count += 1
        ts_ns = self._next_wall_ts_ns()
        applied_17d = assemble_17d(
            result.arm_cmd_14, result.left_gripper_m, result.right_gripper_m, result.chassis_wz
        )
        self._emit_console_diagnostics(measured_16d, target_17d, result)
        self._record_tick(
            step=self._action_step_count,
            ts_ns=ts_ns,
            measured_16d=measured_16d,
            target_17d=target_17d,
            applied_17d=applied_17d,
            result=result,
            raw_force_norm_lr=raw_force_norm_lr,
        )
        return {name: float(applied_17d[idx]) for idx, name in enumerate(ACTION_NAMES_17)}

    def _emit_console_diagnostics(
        self, measured_16d: np.ndarray, target_17d: np.ndarray, result: SafetyFilterResult
    ) -> None:
        phase_changed = self._prev_safety_phase is not None and self._prev_safety_phase != result.phase
        self._prev_safety_phase = result.phase
        flagged = (
            result.hit_soft_limit or result.hit_tracking_lead_clamp or result.hit_chassis_limit
        )
        should_log = (
            self._action_step_count == 1
            or phase_changed
            or flagged
            or (
                self.config.log_every_n_steps > 0
                and self._action_step_count % self.config.log_every_n_steps == 0
            )
        )
        if not should_log:
            return

        def _gtag(plan: GripperCommandPlan) -> str:
            if plan.stall_hold_active:
                return "HOLD_Q" if plan.quiet_skipped else "HOLD"
            return "TX" if plan.should_send else "SKIP"

        flags: list[str] = []
        if result.hit_soft_limit:
            flags.append("SOFT_LIM")
        if result.hit_velocity_limit:
            flags.append("VEL_LIM")
        if result.hit_tracking_lead_clamp:
            flags.append(f"LEAD_CLAMP({result.consecutive_lead_clamps})")
        if result.hit_chassis_limit:
            flags.append("CHASSIS_LIM")
        if result.left_gripper_plan.stall_hold_active or result.right_gripper_plan.stall_hold_active:
            flags.append(
                f"GHOLD(L={int(result.left_gripper_plan.stall_hold_active)},"
                f"R={int(result.right_gripper_plan.stall_hold_active)})"
            )
        flag_str = f" flags=[{','.join(flags)}]" if flags else ""
        logger.info(
            "[GalbotOneGolf step=%d phase=%s] gap=%.3frad delta=%.3frad lead=%.3frad | "
            "grip L=%.3f->%.3fm(%s) R=%.3f->%.3fm(%s) | wz=%.3f->%.3frad/s | |F_raw|=L%.1f/R%.1fN%s",
            self._action_step_count,
            result.phase,
            result.max_target_gap_rad,
            result.max_cmd_delta_rad,
            result.max_tracking_lead_rad,
            float(measured_16d[7]),
            result.left_gripper_m,
            _gtag(result.left_gripper_plan),
            float(measured_16d[15]),
            result.right_gripper_m,
            _gtag(result.right_gripper_plan),
            float(target_17d[16]),
            result.chassis_wz,
            result.raw_force_norm_lr_n[0],
            result.raw_force_norm_lr_n[1],
            flag_str,
        )

    def _record_tick(
        self,
        *,
        step: int,
        ts_ns: int,
        measured_16d: np.ndarray,
        target_17d: np.ndarray,
        applied_17d: np.ndarray | None,
        result: SafetyFilterResult | None,
        raw_force_norm_lr: tuple[float, float],
        safety_violation: str = "",
    ) -> None:
        state_28d = np.concatenate(
            [np.asarray(measured_16d, dtype=np.float64).reshape(16), self._last_wrench_12d], axis=0
        )
        if self._telemetry_file is not None:
            record: dict[str, Any] = {
                "ts_wall_ns": ts_ns,
                "ts_iso": datetime.fromtimestamp(ts_ns / 1e9).astimezone().isoformat(timespec="milliseconds"),
                "ts_monotonic": time.monotonic(),
                "step": int(step),
                "dry_run": self.config.dry_run,
                "phase": "safety_violation" if result is None else result.phase,
                "state_28d": _finite_list(state_28d),
                "target_17d": _finite_list(np.asarray(target_17d, dtype=np.float64)),
                "applied_17d": None if applied_17d is None else _finite_list(applied_17d.astype(np.float64)),
                "raw_force_norm_lr_n": [float(raw_force_norm_lr[0]), float(raw_force_norm_lr[1])],
                "gripper_hold": [False, False]
                if result is None
                else [
                    result.left_gripper_plan.stall_hold_active,
                    result.right_gripper_plan.stall_hold_active,
                ],
                "hit_soft_limit": False if result is None else result.hit_soft_limit,
                "hit_velocity_limit": False if result is None else result.hit_velocity_limit,
                "hit_tracking_lead_clamp": False if result is None else result.hit_tracking_lead_clamp,
                "hit_chassis_limit": False if result is None else result.hit_chassis_limit,
            }
            if safety_violation:
                record["safety_violation"] = safety_violation
            self._telemetry_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._telemetry_file.flush()

        if self._mcap_recorder is not None:
            self._mcap_recorder.record(
                McapTickPayload(
                    ts_ns=ts_ns,
                    step=int(step),
                    dry_run=bool(self.config.dry_run),
                    state_28d=state_28d,
                    target_17d=np.asarray(target_17d, dtype=np.float64).reshape(17).copy(),
                    applied_17d=None
                    if applied_17d is None
                    else np.asarray(applied_17d, dtype=np.float64).reshape(17).copy(),
                    raw_force_norm_lr_n=raw_force_norm_lr,
                    safety_result=result,
                    safety_violation=safety_violation,
                    raw_camera_bytes=dict(self._last_raw_camera_bytes) if self._last_raw_camera_bytes else None,
                    model_images_rgb=dict(self._last_model_images) if self._last_model_images else None,
                )
            )

    def hold(self) -> None:
        """Stop chassis if moving and hold the last safe dual-arm pose."""
        if not self._is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        if self.config.dry_run:
            return
        # Only invoke the blocking stop_base() RPC when the chassis is actively moving;
        # hold() runs at 30 Hz during startup/starvation waits and repeating stop_base()
        # while already stationary stalls the control loop.
        self._safe_stop_base(only_if_moving=True)
        measured_16d = self._last_state_16d if self._last_state_16d is not None else self._read_state_16d()
        self._send_arm_positions(self._safety_guard.hold_target(measured_16d))

    def disconnect(self) -> None:
        self._stop_chassis_watchdog()
        with self._chassis_lock:
            robot = self._robot
            sdk_initialized = self._sdk_initialized
            controllers_started = self._controllers_started
            was_chassis_moving = self._chassis_moving
            self._robot = None
            self._sdk_initialized = False
            self._controllers_started = False
            self._chassis_moving = False
            self._is_connected = False

        if robot is not None:
            if not self.config.dry_run and controllers_started:
                if self.config.enable_chassis or was_chassis_moving:
                    try:
                        st_base = robot.stop_base()
                        logger.info("[GalbotOneGolf] disconnect stop_base() -> %s", st_base)
                    except Exception:
                        logger.exception("[GalbotOneGolf] stop_base() failed during disconnect")
                try:
                    st_traj = robot.stop_trajectory_execution()
                    logger.info("[GalbotOneGolf] disconnect stop_trajectory_execution() -> %s", st_traj)
                except Exception:
                    logger.exception("[GalbotOneGolf] stop_trajectory_execution() failed during disconnect")
            if sdk_initialized:
                for method_name in ("request_shutdown", "wait_for_shutdown", "destroy"):
                    try:
                        getattr(robot, method_name)()
                    except Exception:
                        logger.exception("[GalbotOneGolf] %s() failed during disconnect", method_name)

        if self._telemetry_file is not None:
            try:
                self._telemetry_file.close()
            except Exception:
                logger.exception("[GalbotOneGolf] Failed to close JSONL telemetry file")
            self._telemetry_file = None

        if self._mcap_recorder is not None:
            recorder = self._mcap_recorder
            self._mcap_recorder = None
            try:
                recorder.close()
            except Exception:
                logger.exception("[GalbotOneGolf] Failed to close MCAP recorder")
