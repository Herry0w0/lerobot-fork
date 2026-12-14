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

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from lerobot.remote_inference.parcel_sorting_client import (
    ACTION_NAMES_23,
    STATE_NAMES_22,
    CausalWristForceProcessor,
    default_feature_contract,
)
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.galbot_one_golf import (
    ARM_JOINT_NAMES_14,
    DEFAULT_START_POSE_LEFT_ARM,
    DEFAULT_START_POSE_RIGHT_ARM,
    DEFAULT_URDF_ARM_LIMITS,
    GalbotMcapRecorder,
    GalbotOneGolf,
    GalbotOneGolfConfig,
    GalbotSafetyGuard,
    GripperStallHoldGuard,
    SafetyViolationError,
    build_rollout_log_paths,
    decode_galbot_rgb,
    detect_compressed_image_format,
    parse_transform_pose,
    quat_from_pos_x_to_vec,
    quat_xyzw_to_rotmat,
)
from lerobot.rollout.context import _aggregate_rollout_features, _feature_spec, _resolve_robot_processors
from lerobot.rollout.robot_wrapper import ThreadSafeRobot


class _FakeControlStatus(Enum):
    SUCCESS = 0
    FAILURE = 1


class _FakeSensorType(Enum):
    HEAD_LEFT_CAMERA = 0
    HEAD_RIGHT_CAMERA = 1
    LEFT_ARM_CAMERA = 2
    RIGHT_ARM_CAMERA = 3


class _FakeForceSensor(Enum):
    LEFT_WRIST_FORCE = 0
    RIGHT_WRIST_FORCE = 1


class _FakeJointGroup:
    left_gripper = "left_gripper"
    right_gripper = "right_gripper"


@dataclass
class _FakeJointCommand:
    position: float = 0.0
    velocity: float = 0.0
    effort: float = 0.0


@dataclass
class _FakeGripperState:
    width: float
    velocity: float = 0.0
    effort: float = 0.0
    is_moving: bool = False
    timestamp_ns: int = 1


def _encode_bgr_jpeg(bgr_hwc: np.ndarray) -> dict[str, Any]:
    ok, buf = cv2.imencode(".jpg", bgr_hwc, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
    assert ok
    return {"header": {"seq": 1}, "format": "rgb8", "data": buf.tobytes()}


class _FakeGalbotRobot:
    """Controllable in-memory double of ``galbot_sdk.g1.GalbotRobot``."""

    def __init__(self) -> None:
        self.init_sensors: set[_FakeSensorType] | None = None
        self.init_return: bool = True
        self.start_controller_calls: list[str] = []
        self.start_controller_status: _FakeControlStatus = _FakeControlStatus.SUCCESS
        self.set_joint_positions_calls: list[dict[str, Any]] = []
        self.set_joint_positions_status: _FakeControlStatus = _FakeControlStatus.SUCCESS
        self.set_joint_commands_calls: list[dict[str, Any]] = []
        self.set_joint_commands_status: _FakeControlStatus = _FakeControlStatus.SUCCESS
        self.set_gripper_calls: list[tuple[Any, float, float, float, bool]] = []
        self.set_gripper_status: _FakeControlStatus = _FakeControlStatus.SUCCESS
        self.stop_trajectory_calls: int = 0
        self.shutdown_calls: list[str] = []

        self.arm_positions_14: list[float] = list(DEFAULT_START_POSE_LEFT_ARM) + list(
            DEFAULT_START_POSE_RIGHT_ARM
        )
        self.left_gripper_m: float = 0.10
        self.right_gripper_m: float = 0.10
        self.left_gripper_effort: float = 0.0
        self.right_gripper_effort: float = 0.0

        # Distinct solid BGR colors on 480x640 frames to verify BGR->RGB and letterboxing.
        blue_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        blue_bgr[:, :, 0] = 240  # B=240 -> RGB (0, 0, 240)
        green_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        green_bgr[:, :, 1] = 220  # G=220 -> RGB (0, 220, 0)
        red_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        red_bgr[:, :, 2] = 200  # R=200 -> RGB (200, 0, 0)
        self.camera_frames: dict[_FakeSensorType, dict[str, Any]] = {
            _FakeSensorType.HEAD_LEFT_CAMERA: _encode_bgr_jpeg(blue_bgr),
            _FakeSensorType.LEFT_ARM_CAMERA: _encode_bgr_jpeg(green_bgr),
            _FakeSensorType.RIGHT_ARM_CAMERA: _encode_bgr_jpeg(red_bgr),
        }

        self.force_data: dict[_FakeForceSensor, dict[str, Any]] = {
            _FakeForceSensor.LEFT_WRIST_FORCE: {
                "timestamp_ns": 100,
                "force": {"x": 1.2, "y": -0.5, "z": -6.5},
                "torque": {"x": 0.0, "y": 0.0, "z": 0.0},
            },
            _FakeForceSensor.RIGHT_WRIST_FORCE: {
                "timestamp_ns": 100,
                "force": {"x": -0.8, "y": 0.9, "z": -7.2},
                "torque": {"x": 0.0, "y": 0.0, "z": 0.0},
            },
        }
        # Identity quaternion [qx, qy, qz, qw] = [0, 0, 0, 1].
        self.transforms: dict[tuple[str, str], tuple[list[float], int]] = {
            ("base_link", "left_arm_end_effector_mount_link"): ([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], 100),
            ("base_link", "right_arm_end_effector_mount_link"): ([0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 1.0], 100),
        }

    def init(self, enable_sensor_set: set[_FakeSensorType] | None = None) -> bool:
        self.init_sensors = set(enable_sensor_set or set())
        return self.init_return

    def start_controller(self, group_name: str = "all") -> _FakeControlStatus:
        self.start_controller_calls.append(group_name)
        return self.start_controller_status

    def get_rgb_data(self, camera_id: _FakeSensorType) -> dict[str, Any]:
        return self.camera_frames.get(camera_id, {})

    def get_joint_positions(
        self, joint_groups: list[str] | None = None, joint_names: list[str] | None = None
    ) -> list[float]:
        del joint_groups
        assert joint_names == list(ARM_JOINT_NAMES_14)
        return list(self.arm_positions_14)

    def get_gripper_state(self, end_effector: Any) -> _FakeGripperState | None:
        if end_effector == _FakeJointGroup.left_gripper:
            return _FakeGripperState(width=self.left_gripper_m, effort=self.left_gripper_effort)
        if end_effector == _FakeJointGroup.right_gripper:
            return _FakeGripperState(width=self.right_gripper_m, effort=self.right_gripper_effort)
        return None

    def get_force_sensor_data(self, sensor_type: _FakeForceSensor) -> dict[str, Any]:
        return self.force_data.get(sensor_type, {})

    def get_transform(
        self, target_frame: str, source_frame: str, timestamp_ns: int = 0, timeout_ms: int = 100
    ) -> tuple[list[float], int]:
        del timestamp_ns, timeout_ms
        return self.transforms.get((target_frame, source_frame), ([], 0))

    def set_joint_positions(
        self,
        joint_positions: list[float],
        joint_groups: list[str] | None = None,
        joint_names: list[str] | None = None,
        is_blocking: bool = True,
        speed_rad_s: float = 0.2,
        timeout_s: float = 15.0,
    ) -> _FakeControlStatus:
        self.set_joint_positions_calls.append(
            {
                "positions": list(joint_positions),
                "joint_groups": joint_groups,
                "joint_names": list(joint_names or []),
                "is_blocking": is_blocking,
                "speed_rad_s": speed_rad_s,
                "timeout_s": timeout_s,
            }
        )
        return self.set_joint_positions_status

    def set_joint_commands(
        self,
        joint_commands: list[_FakeJointCommand],
        joint_groups: list[str] | None = None,
        joint_names: list[str] | None = None,
        time_from_start_s: float = 0.0,
    ) -> _FakeControlStatus:
        self.set_joint_commands_calls.append(
            {
                "positions": [c.position for c in joint_commands],
                "velocities": [c.velocity for c in joint_commands],
                "efforts": [c.effort for c in joint_commands],
                "joint_groups": None if joint_groups is None else list(joint_groups),
                "joint_names": list(joint_names or []),
                "time_from_start_s": time_from_start_s,
            }
        )
        return self.set_joint_commands_status

    def set_gripper_command(
        self,
        end_effector: Any,
        width_m: float,
        velocity_mps: float = 0.03,
        effort: float = 30.0,
        is_blocking: bool = True,
    ) -> _FakeControlStatus:
        self.set_gripper_calls.append((end_effector, width_m, velocity_mps, effort, is_blocking))
        return self.set_gripper_status

    def stop_trajectory_execution(self) -> _FakeControlStatus:
        self.stop_trajectory_calls += 1
        return _FakeControlStatus.SUCCESS

    def request_shutdown(self) -> None:
        self.shutdown_calls.append("request_shutdown")

    def wait_for_shutdown(self) -> None:
        self.shutdown_calls.append("wait_for_shutdown")

    def destroy(self) -> None:
        self.shutdown_calls.append("destroy")


def _make_sdk(fake_robot: _FakeGalbotRobot) -> Any:
    return SimpleNamespace(
        GalbotRobot=lambda: fake_robot,
        SensorType=_FakeSensorType,
        GalbotOneFoxtrotSensor=_FakeForceSensor,
        G1JointGroup=_FakeJointGroup,
        JointCommand=_FakeJointCommand,
        ControlStatus=_FakeControlStatus,
    )


def _write_calibration(tmp_path: Path) -> Path:
    calib = {
        "left_arm": {
            "mode": "so3_gravity",
            "mg_n": 6.0,
            "R_sensor_eef": np.eye(3).tolist(),
            "bias_xyz": [1.0, -0.5, -0.5],
        },
        "right_arm": {
            "mode": "so3_gravity",
            "mg_n": 6.5,
            "R_sensor_eef": np.eye(3).tolist(),
            "bias_xyz": [-0.8, 0.9, -0.7],
        },
    }
    path = tmp_path / "ft_calibration.json"
    path.write_text(json.dumps(calib), encoding="utf-8")
    return path


def _make_action_dict(
    left_arm: list[float] | None = None,
    left_grip: float = 0.10,
    right_arm: list[float] | None = None,
    right_grip: float = 0.10,
    anchor: list[float] | None = None,
) -> dict[str, float]:
    la = list(DEFAULT_START_POSE_LEFT_ARM) if left_arm is None else left_arm
    ra = list(DEFAULT_START_POSE_RIGHT_ARM) if right_arm is None else right_arm
    anc = [0.45, 0.12, 0.85, 0.18, 0.14, 0.08, 0.92] if anchor is None else anchor
    vec = [*la, left_grip, *ra, right_grip, *anc]
    assert len(vec) == 23
    return {k: float(v) for k, v in zip(ACTION_NAMES_23, vec, strict=True)}


# ---------------------------------------------------------------------------
# Config, registration & geometry
# ---------------------------------------------------------------------------


def test_config_registration_and_factory(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    cfg = GalbotOneGolfConfig(ft_calibration_path=str(calib_path))
    assert RobotConfig.get_choice_name(GalbotOneGolfConfig) == "galbot_one_golf"
    assert cfg.type == "galbot_one_golf"

    robot = make_robot_from_config(cfg)
    assert isinstance(robot, GalbotOneGolf)
    assert robot.name == "galbot_one_golf"
    assert robot.supports_command_hold is True

    wrapper = ThreadSafeRobot(robot)
    wrapper.configure_hold()
    assert wrapper.supports_hold is True
    assert wrapper.supports_command_hold is True


def test_config_validation_rejects_invalid_ranges(tmp_path: Path):
    calib = str(_write_calibration(tmp_path))
    default_cfg = GalbotOneGolfConfig(ft_calibration_path=calib)
    assert default_cfg.gripper_control_mode == "joint"
    assert default_cfg.gripper_velocity_mps == pytest.approx(0.15)
    assert default_cfg.gripper_joint_effort == pytest.approx(10.0)
    assert default_cfg.gripper_hold_on_stall is True
    assert default_cfg.gripper_hold_max_entry_m == pytest.approx(0.090)
    assert default_cfg.gripper_hold_relax_m == pytest.approx(0.0)
    assert default_cfg.soft_limit_margin_rad == pytest.approx(0.01)
    assert default_cfg.soft_force_limit_n == pytest.approx(35.0)
    assert default_cfg.sustained_force_limit_n == pytest.approx(55.0)
    assert default_cfg.hard_force_limit_n == pytest.approx(80.0)
    assert default_cfg.anchor_inactive_hold_enabled is True
    assert default_cfg.anchor_inactive_hold_ticks == 15
    assert default_cfg.log_dir == "logs"
    assert default_cfg.log_name_prefix == "galbot_one_golf"
    assert default_cfg.log_add_timestamp is True
    assert default_cfg.record_jsonl is True
    assert default_cfg.record_mcap is False
    assert default_cfg.mcap_image_mode == "raw"

    assert GalbotOneGolfConfig(ft_calibration_path=calib, log_dir="   ").log_dir is None

    with pytest.raises(ValueError, match="hard_tracking_lead_rad"):
        GalbotOneGolfConfig(ft_calibration_path=calib, soft_tracking_lead_rad=0.30, hard_tracking_lead_rad=0.20)
    with pytest.raises(ValueError, match="gripper_min_m"):
        GalbotOneGolfConfig(ft_calibration_path=calib, gripper_min_m=0.10, gripper_max_m=0.05)
    with pytest.raises(ValueError, match="gripper_control_mode"):
        GalbotOneGolfConfig(ft_calibration_path=calib, gripper_control_mode="invalid")
    with pytest.raises(ValueError, match="gripper_hold_max_entry_m"):
        GalbotOneGolfConfig(ft_calibration_path=calib, gripper_hold_max_entry_m=0.12)
    with pytest.raises(ValueError, match="log_name_prefix"):
        GalbotOneGolfConfig(ft_calibration_path=calib, log_name_prefix="   ")
    with pytest.raises(ValueError, match="mcap_image_mode"):
        GalbotOneGolfConfig(ft_calibration_path=calib, mcap_image_mode="invalid")
    with pytest.raises(ValueError, match="mcap_jpeg_quality"):
        GalbotOneGolfConfig(ft_calibration_path=calib, mcap_jpeg_quality=101)
    with pytest.raises(ValueError, match="mcap_queue_maxsize"):
        GalbotOneGolfConfig(ft_calibration_path=calib, mcap_queue_maxsize=0)
    with pytest.raises(ValueError, match="hard_force_limit_n"):
        GalbotOneGolfConfig(ft_calibration_path=calib, soft_force_limit_n=50.0, hard_force_limit_n=40.0)
    with pytest.raises(ValueError, match="hard_force_limit_n"):
        GalbotOneGolfConfig(ft_calibration_path=calib, sustained_force_limit_n=70.0, hard_force_limit_n=60.0)
    with pytest.raises(ValueError, match="force_soft_step_scale"):
        GalbotOneGolfConfig(ft_calibration_path=calib, force_soft_step_scale=1.5)
    with pytest.raises(ValueError, match="anchor_inactive_hold_ticks"):
        GalbotOneGolfConfig(ft_calibration_path=calib, anchor_inactive_hold_ticks=0)
    with pytest.raises(ValueError, match="start_pose_left_arm"):
        GalbotOneGolfConfig(ft_calibration_path=calib, start_pose_left_arm=[0.0, 0.0])


def test_quat_xyzw_to_rotmat_matches_analytical_rotations():
    np.testing.assert_allclose(quat_xyzw_to_rotmat([0.0, 0.0, 0.0, 1.0]), np.eye(3), atol=1e-12)

    s = math.sqrt(0.5)
    rx90 = quat_xyzw_to_rotmat([s, 0.0, 0.0, s])
    np.testing.assert_allclose(rx90 @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(rx90 @ rx90.T, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(rx90)), 1.0, abs_tol=1e-12)

    # Non-unit quaternion is normalized.
    rz90 = quat_xyzw_to_rotmat([0.0, 0.0, 2.0 * s, 2.0 * s])
    np.testing.assert_allclose(rz90 @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)

    with pytest.raises(ValueError):
        quat_xyzw_to_rotmat([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        quat_xyzw_to_rotmat([float("nan"), 0.0, 0.0, 1.0])


def test_rollout_feature_contract_matches_parcel_sorting_server(tmp_path: Path):
    cfg = GalbotOneGolfConfig(ft_calibration_path=str(_write_calibration(tmp_path)))
    robot = GalbotOneGolf(cfg)
    processors = _resolve_robot_processors(None, None, None)

    features = _aggregate_rollout_features(
        processors,
        robot.action_features,
        robot.observation_features,
        use_videos=True,
    )
    rename_map = {
        "observation.images.head_left": "observation.images.base_0_rgb",
        "observation.images.left_arm": "observation.images.left_wrist_0_rgb",
        "observation.images.right_arm": "observation.images.right_wrist_0_rgb",
    }
    mapped = {
        rename_map.get(name, name): feat
        for name, feat in features.items()
        if name.startswith("observation.")
    }

    expected_features, expected_action = default_feature_contract()
    actual_features = tuple(
        _feature_spec(spec.name, mapped[spec.name], spec.semantics) for spec in expected_features
    )
    actual_action = _feature_spec("action", features["action"], expected_action.semantics)

    assert actual_features == expected_features
    assert actual_action == expected_action


# ---------------------------------------------------------------------------
# Hardware bridge & 4 sensor alignment checks
# ---------------------------------------------------------------------------


def test_connect_fails_fast_when_ft_calibration_missing(tmp_path: Path):
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(tmp_path / "missing_ft.json"),
        sdk_init_wait_s=0.0,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    with pytest.raises(FileNotFoundError, match="FT calibration file not found"):
        robot.connect()
    assert fake_robot.init_sensors is None


def test_dry_run_reads_aligned_sensors_and_never_actuates(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    log_dir = tmp_path / "run_logs"
    fake_robot = _FakeGalbotRobot()
    fake_robot.left_gripper_m = 0.088
    fake_robot.right_gripper_m = 0.092

    cfg = GalbotOneGolfConfig(
        dry_run=True,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=str(log_dir),
        log_name_prefix="parcel_pi05_rtc_trained_30hz",
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    assert robot.telemetry_log_path is not None
    assert robot.mcap_log_path is None
    assert re.match(
        r"^parcel_pi05_rtc_trained_30hz_dryrun_\d{8}_\d{6}\.jsonl$",
        robot.telemetry_log_path.name,
    )

    # 1. Exact camera sensor set: HEAD_LEFT_CAMERA (NOT HEAD_RIGHT_CAMERA).
    assert fake_robot.init_sensors == {
        _FakeSensorType.HEAD_LEFT_CAMERA,
        _FakeSensorType.LEFT_ARM_CAMERA,
        _FakeSensorType.RIGHT_ARM_CAMERA,
    }
    assert fake_robot.start_controller_calls == []
    assert fake_robot.set_joint_positions_calls == []

    # First read simulates _connect_rollout_hardware()'s connect-time probe (resets tare after).
    probe_obs = robot.get_observation()
    assert probe_obs["head_left"].shape == (224, 224, 3)
    assert probe_obs["head_left"].dtype == np.uint8

    # Verify BGR->RGB conversion and centered black letterbox bars on 480x640 -> 224x224.
    # 480x640 scaled by 224/640 = 0.35 -> 168x224, padded 28px top & 28px bottom.
    head = probe_obs["head_left"]
    assert np.all(head[:20, :, :] == 0)
    assert np.all(head[-20:, :, :] == 0)
    center_rgb = head[112, 112]
    assert center_rgb[2] > 200 and center_rgb[0] < 20 and center_rgb[1] < 20  # Blue in RGB

    # Verify gripper values remain native meters (0.088m / 0.092m, NOT *100).
    assert math.isclose(probe_obs["left_arm_gripper"], 0.088, abs_tol=1e-6)
    assert math.isclose(probe_obs["right_arm_gripper"], 0.092, abs_tol=1e-6)

    # Verify connect-time probe did NOT advance causal tare window; next tick matches fresh processor.
    ref_proc = CausalWristForceProcessor.from_json(calib_path)
    obs = robot.get_observation()
    state_16d = np.array([obs[k] for k in STATE_NAMES_22[:16]], dtype=np.float32)
    raw_f6 = np.array([1.2, -0.5, -6.5, -0.8, 0.9, -7.2], dtype=np.float64)
    expected_f6 = ref_proc.step(state_16d, raw_f6, np.eye(3), np.eye(3), valid_tf=True)
    actual_f6 = np.array([obs[k] for k in STATE_NAMES_22[16:]], dtype=np.float32)
    np.testing.assert_allclose(actual_f6, expected_f6, atol=1e-6)

    # send_action & hold in dry-run must never touch motor/gripper SDK calls.
    action = _make_action_dict(
        left_arm=[x + 0.15 for x in DEFAULT_START_POSE_LEFT_ARM],
        left_grip=0.03,
        right_grip=0.04,
    )
    applied = robot.send_action(action)
    robot.hold()
    assert set(applied) == set(ACTION_NAMES_23)
    assert fake_robot.set_joint_commands_calls == []
    assert fake_robot.set_gripper_calls == []
    assert fake_robot.stop_trajectory_calls == 0

    robot.disconnect()
    assert fake_robot.stop_trajectory_calls == 0
    assert fake_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]

    # Telemetry JSONL recorded cleanly with auto-generated timestamped filename + per-tick timestamps.
    telem_path = robot.telemetry_log_path
    assert telem_path is not None and telem_path.is_file()
    lines = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert isinstance(lines[0]["ts_wall_ns"], int) and lines[0]["ts_wall_ns"] > 0
    assert isinstance(lines[0]["ts_iso"], str) and "T" in lines[0]["ts_iso"]
    assert lines[0]["dry_run"] is True
    assert lines[0]["phase"] == "dry_run"
    assert lines[0]["gripper_mode"] == "joint"
    assert lines[0]["gripper_hold"] == [False, False]
    assert lines[0]["hit_soft_force_limit"] is False
    assert lines[0]["hit_anchor_hold"] is False
    assert lines[0]["anchor"]["active"] is True


def test_live_connect_runs_start_pose_and_operator_confirmation(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    fake_robot = _FakeGalbotRobot()
    prompts: list[str] = []

    cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        reset_start_pose=True,
        skip_leg_reset=False,
        confirm_before_motion=True,
        start_pose_settle_arm_s=0.0,
        start_pose_settle_leg_s=0.0,
    )
    robot = GalbotOneGolf(
        cfg,
        sdk_loader=lambda: _make_sdk(fake_robot),
        confirm_fn=lambda p: (prompts.append(p) or ""),
    )
    robot.connect()

    assert fake_robot.start_controller_calls == ["all"]
    assert len(fake_robot.set_gripper_calls) == 2
    assert all(call[1] == pytest.approx(0.10) and call[4] is False for call in fake_robot.set_gripper_calls)
    assert len(fake_robot.set_joint_positions_calls) == 2  # arm+head, then leg
    assert len(fake_robot.set_joint_positions_calls[0]["joint_names"]) == 16
    assert len(fake_robot.set_joint_positions_calls[1]["joint_names"]) == 5
    assert len(prompts) == 1

    robot.disconnect()
    assert fake_robot.stop_trajectory_calls == 1
    assert fake_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]


def test_live_connect_aborts_cleanly_on_operator_cancel(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        reset_start_pose=False,
        confirm_before_motion=True,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot), confirm_fn=lambda _: "q")
    with pytest.raises(RuntimeError, match="aborted"):
        robot.connect()
    assert robot.is_connected is False
    assert fake_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]


def test_transient_tf_drop_recovers_and_consecutive_drops_raise(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=True,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        max_consecutive_sensor_failures=3,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    robot.get_observation()  # consume connect-time probe

    # Drop TF for 2 ticks (< 3): should output finite zeros without raising.
    saved_tf = fake_robot.transforms.pop(("base_link", "left_arm_end_effector_mount_link"))
    obs1 = robot.get_observation()
    obs2 = robot.get_observation()
    assert obs1["left_wrist_fx"] == 0.0
    assert obs2["left_wrist_fx"] == 0.0

    # 3rd consecutive TF drop trips sensor failure protection.
    with pytest.raises(RuntimeError, match="EEF TF lookup failed"):
        robot.get_observation()

    # Restoring TF resets counter on next valid read.
    fake_robot.transforms[("base_link", "left_arm_end_effector_mount_link")] = saved_tf
    robot.reset_episode()
    obs_ok = robot.get_observation()
    assert math.isfinite(obs_ok["left_wrist_fx"])
    robot.disconnect()


# ---------------------------------------------------------------------------
# Safety guardrails & live command dispatch
# ---------------------------------------------------------------------------


def test_safety_guard_soft_limits_auto_approach_and_gripper_deadband(tmp_path: Path):
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(_write_calibration(tmp_path)),
        control_fps=30.0,
        gripper_control_mode="command",
        soft_limit_margin_rad=0.03,
        auto_approach_enabled=True,
        auto_approach_speed_rad_s=0.30,  # 0.01 rad/tick
        auto_approach_done_tol_rad=0.02,
        max_joint_delta_rad=0.05,
        gripper_deadband_m=0.002,
    )
    guard = GalbotSafetyGuard(cfg)

    meas = np.zeros(16, dtype=np.float32)
    meas[7] = 0.10
    meas[15] = 0.10

    # 1. Auto-approach: target is +0.04 rad on left_arm_joint1 -> step capped to 0.01 rad/tick.
    tgt = meas.copy()
    tgt[0] = 0.04
    tgt[7] = 0.095
    tgt[15] = 0.099

    r1 = guard.evaluate(tgt, meas)
    assert r1.phase == "auto_approach"
    assert r1.hit_velocity_limit is True
    assert r1.arm_cmd_14[0] == pytest.approx(0.01, abs=1e-6)
    assert r1.send_left_gripper is True  # first gripper command always sends
    assert r1.send_right_gripper is True
    guard.commit(r1, meas)

    # 2. Gripper deadband: 1 mm change skipped; 3 mm change dispatched.
    meas[0] = 0.01
    tgt[7] = 0.094  # 1 mm delta from 0.095 -> skip
    tgt[15] = 0.096  # 3 mm delta from 0.099 -> send
    r2 = guard.evaluate(tgt, meas)
    assert r2.send_left_gripper is False
    assert r2.send_right_gripper is True
    guard.commit(r2, meas)

    # 3. Converge into closed_loop and test URDF soft-limit clamping on asymmetric left_arm_joint6.
    meas[0] = 0.03
    tgt[0] = 0.035
    r3 = guard.evaluate(tgt, meas)
    guard.commit(r3, meas)
    meas[0] = 0.035
    r4 = guard.evaluate(tgt, meas)
    assert r4.phase == "closed_loop"
    guard.commit(r4, meas)

    # Drive left_arm_joint6 past upper limit (0.7354 - 0.03 = 0.7054).
    j6_soft_hi = DEFAULT_URDF_ARM_LIMITS[5][1] - 0.03
    meas[5] = j6_soft_hi - 0.01
    tgt_lim = meas.copy()
    tgt_lim[5] = 1.50  # way beyond URDF upper limit
    guard.reset()
    guard._phase = "closed_loop"
    r_lim = guard.evaluate(tgt_lim, meas)
    assert r_lim.hit_soft_limit is True
    assert r_lim.arm_cmd_14[5] == pytest.approx(j6_soft_hi, abs=1e-6)


def test_safety_guard_tiered_tracking_lead_soft_clamp_and_hard_stop(tmp_path: Path):
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(_write_calibration(tmp_path)),
        auto_approach_enabled=False,
        max_joint_delta_rad=0.05,
        soft_tracking_lead_rad=0.20,
        hard_tracking_lead_rad=0.35,
        max_consecutive_tracking_clamps=3,
    )
    guard = GalbotSafetyGuard(cfg)

    # Arm stays physically stuck at 0 while target demands +0.50 rad.
    meas = np.zeros(16, dtype=np.float32)
    tgt = np.zeros(16, dtype=np.float32)
    tgt[0] = 0.50

    # Ticks 1..4 reach 0.05, 0.10, 0.15, 0.20 cleanly without clamping lead.
    for expected in (0.05, 0.10, 0.15, 0.20):
        res = guard.evaluate(tgt, meas)
        assert res.hit_tracking_lead_clamp is False
        assert res.arm_cmd_14[0] == pytest.approx(expected, abs=1e-6)
        guard.commit(res, meas)

    # Ticks 5 & 6 soft-clamp to 0.20 rad; tick 7 (3rd consecutive clamp) trips hard SafetyViolationError.
    for count in (1, 2):
        res = guard.evaluate(tgt, meas)
        assert res.hit_tracking_lead_clamp is True
        assert res.consecutive_lead_clamps == count
        assert res.arm_cmd_14[0] == pytest.approx(0.20, abs=1e-6)
        guard.commit(res, meas)

    with pytest.raises(SafetyViolationError, match="Sustained tracking-lead saturation"):
        guard.evaluate(tgt, meas)

    # Instantaneous external disturbance (> 0.35 rad away from last committed cmd) trips immediately.
    meas_pushed = np.zeros(16, dtype=np.float32)
    meas_pushed[0] = -0.20  # |0.20 - (-0.20)| = 0.40 > 0.35
    with pytest.raises(SafetyViolationError, match="Hard tracking-lead limit exceeded"):
        guard.evaluate(tgt, meas_pushed)


def test_live_send_action_triggers_stop_trajectory_on_safety_or_sdk_failure(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    robot.get_observation()  # probe
    robot.get_observation()  # tick 0

    # Normal action succeeds and streams arms + grippers via set_joint_commands (NOT set_gripper_command).
    ok_act = _make_action_dict(left_grip=0.08, right_grip=0.09)
    robot.send_action(ok_act)
    assert len(fake_robot.set_joint_commands_calls) == 2  # 1 arm call + 1 dual-gripper streaming call
    assert fake_robot.set_joint_commands_calls[0]["joint_names"] == list(ARM_JOINT_NAMES_14)
    grip_call = fake_robot.set_joint_commands_calls[1]
    assert grip_call["joint_groups"] == [_FakeJointGroup.left_gripper, _FakeJointGroup.right_gripper]
    assert grip_call["positions"] == pytest.approx([0.08, 0.09], abs=1e-6)
    assert grip_call["velocities"] == pytest.approx([0.15, 0.15], abs=1e-6)
    assert grip_call["efforts"] == pytest.approx([10.0, 10.0], abs=1e-6)
    assert fake_robot.set_gripper_calls == []

    # Non-finite action trips SafetyViolationError and immediately stops trajectory execution.
    bad_act = _make_action_dict()
    bad_act["left_arm_joint1"] = float("nan")
    with pytest.raises(SafetyViolationError):
        robot.send_action(bad_act)
    assert fake_robot.stop_trajectory_calls == 1

    # hold() resends last committed safe arm command.
    robot.hold()
    assert len(fake_robot.set_joint_commands_calls) == 3

    # SDK write failure triggers stop_trajectory_execution() and raises RuntimeError.
    fake_robot.set_joint_commands_status = _FakeControlStatus.FAILURE
    with pytest.raises(RuntimeError, match="set_joint_commands"):
        robot.send_action(ok_act)
    assert fake_robot.stop_trajectory_calls == 2

    robot.disconnect()


def test_gripper_stall_hold_guard_lifecycle(tmp_path: Path):
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(_write_calibration(tmp_path)),
        gripper_control_mode="joint",
        gripper_velocity_mps=0.15,
        gripper_joint_effort=10.0,
        gripper_hold_on_stall=True,
        gripper_hold_gap_m=0.005,
        gripper_hold_exit_m=0.003,
        gripper_hold_margin_m=0.001,
        gripper_hold_plateau_m=0.0008,
        gripper_hold_window=4,
        gripper_hold_effort=4.0,
        gripper_hold_velocity_mps=0.05,
        gripper_hold_relax_m=0.0003,
        gripper_hold_relax_effort=90.0,
        gripper_hold_quiet_ticks=2,
    )
    guard = GripperStallHoldGuard(cfg)

    # 1. Empty-air full closure (meas=0.0, target=0.0) never triggers stall hold.
    for _ in range(6):
        plan, st = guard.evaluate_side("left", target_m=0.0, measured_m=0.0, effort_meas=5.0)
        assert plan.stall_hold_active is False
        assert plan.should_send is True
        assert plan.velocity_mps == pytest.approx(0.15)
        assert plan.effort == pytest.approx(10.0)
        guard.commit_side("left", st)

    # 2. Pinching a 25 mm soft parcel while policy commands 0.0 m: first 3 ticks close normally,
    #    4th tick completes plateau window and enters stall-hold at 24.0 mm with reduced effort/vel.
    guard.reset()
    for tick in range(3):
        plan, st = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=20.0)
        assert plan.stall_hold_active is False
        assert plan.width_m == pytest.approx(0.0)
        guard.commit_side("left", st)

    # Tick 4 enters hold (quiet tick 1/2 -> sends), tick 5 sends (quiet tick 2/2), tick 6 skips quietly.
    p4, s4 = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=20.0)
    assert p4.stall_hold_active is True
    assert p4.should_send is True
    assert p4.quiet_skipped is False
    assert p4.width_m == pytest.approx(0.024, abs=1e-6)
    assert p4.velocity_mps == pytest.approx(0.05, abs=1e-6)
    assert p4.effort == pytest.approx(4.0, abs=1e-6)
    guard.commit_side("left", s4)

    p5, s5 = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=20.0)
    assert p5.stall_hold_active is True
    assert p5.should_send is True
    guard.commit_side("left", s5)

    p6, s6 = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=20.0)
    assert p6.stall_hold_active is True
    assert p6.should_send is False
    assert p6.quiet_skipped is True
    guard.commit_side("left", s6)

    # 3. Six consecutive high-effort ticks (>= 90) micro-relax target outward by +0.3 mm and resume sending.
    for tick in range(5):
        p_hi, s_hi = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=95.0)
        assert p_hi.width_m == pytest.approx(0.024, abs=1e-6)
        assert p_hi.should_send is False
        guard.commit_side("left", s_hi)

    p_rel, s_rel = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=95.0)
    assert p_rel.stall_hold_active is True
    assert p_rel.should_send is True
    assert p_rel.width_m == pytest.approx(0.0243, abs=1e-6)
    guard.commit_side("left", s_rel)

    # 4. Release intent (target >= meas + 3 mm) immediately exits hold at full speed & effort.
    p_open, s_open = guard.evaluate_side("left", target_m=0.095, measured_m=0.025, effort_meas=10.0)
    assert p_open.stall_hold_active is False
    assert p_open.should_send is True
    assert p_open.width_m == pytest.approx(0.095, abs=1e-6)
    assert p_open.velocity_mps == pytest.approx(0.15, abs=1e-6)
    assert p_open.effort == pytest.approx(10.0, abs=1e-6)
    guard.commit_side("left", s_open)


def test_safety_guard_tiered_wrist_force_overload_and_live_stop(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(calib_path),
        auto_approach_enabled=False,
        max_joint_delta_rad=0.04,
        soft_force_limit_n=35.0,
        force_soft_step_scale=0.25,
        sustained_force_limit_n=55.0,
        max_consecutive_force_violations=3,
        hard_force_limit_n=80.0,
    )
    guard = GalbotSafetyGuard(cfg)

    meas = np.zeros(16, dtype=np.float32)
    tgt = np.zeros(16, dtype=np.float32)
    tgt[0] = 0.20  # left_arm_joint1
    tgt[8] = 0.20  # right_arm_joint1

    # 1. Soft force on LEFT only (42 N > 35 N, < 55 N): left arm damped to 0.01 rad/tick, right stays 0.04.
    r_soft = guard.evaluate(tgt, meas, wrist_force_norm_lr=(42.0, 5.0))
    assert r_soft.hit_soft_force_limit is True
    assert r_soft.consecutive_force_violations == 0
    assert r_soft.arm_cmd_14[0] == pytest.approx(0.01, abs=1e-6)
    assert r_soft.arm_cmd_14[7] == pytest.approx(0.04, abs=1e-6)
    guard.commit(r_soft, meas)

    # 2. Sustained force > 55 N: ticks 1 & 2 allowed (still damped), tick 3 trips hard SafetyViolationError.
    meas[0] = 0.01
    meas[8] = 0.04
    for expected_cnt in (1, 2):
        r_sus = guard.evaluate(tgt, meas, wrist_force_norm_lr=(62.0, 4.0))
        assert r_sus.consecutive_force_violations == expected_cnt
        guard.commit(r_sus, meas)

    with pytest.raises(SafetyViolationError, match="Sustained wrist-force overload"):
        guard.evaluate(tgt, meas, wrist_force_norm_lr=(62.0, 4.0))

    # 3. Dropping below 55 N resets sustained counter; instantaneous > 80 N trips immediately.
    r_ok = guard.evaluate(tgt, meas, wrist_force_norm_lr=(10.0, 4.0))
    assert r_ok.consecutive_force_violations == 0
    guard.commit(r_ok, meas)

    with pytest.raises(SafetyViolationError, match="Hard wrist-force limit exceeded"):
        guard.evaluate(tgt, meas, wrist_force_norm_lr=(85.0, 2.0))

    # 4. Dry-run never raises on high force, but still surfaces hit_soft_force_limit.
    r_dry = guard.evaluate(tgt, meas, dry_run=True, wrist_force_norm_lr=(120.0, 0.0))
    assert r_dry.phase == "dry_run"
    assert r_dry.hit_soft_force_limit is True

    # 5. Live GalbotOneGolf end-to-end check: 95 N compensated spike trips stop_trajectory_execution().
    fake_robot = _FakeGalbotRobot()
    live_cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        hard_force_limit_n=80.0,
    )
    robot = GalbotOneGolf(live_cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    robot.get_observation()  # probe
    robot.get_observation()  # tick 0 (establishes causal tare around baseline force)

    # Inject a +95 N Z-force collision spike on the left wrist.
    fake_robot.force_data[_FakeForceSensor.LEFT_WRIST_FORCE]["force"]["z"] = -6.5 + 95.0
    robot.get_observation()
    with pytest.raises(SafetyViolationError, match="Hard wrist-force limit exceeded"):
        robot.send_action(_make_action_dict())
    assert fake_robot.stop_trajectory_calls == 1
    robot.disconnect()


def test_safety_guard_anchor_inactive_hold_and_smooth_reentry(tmp_path: Path):
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(_write_calibration(tmp_path)),
        control_fps=30.0,
        auto_approach_enabled=True,
        auto_approach_speed_rad_s=0.30,  # 0.01 rad/tick
        auto_approach_done_tol_rad=0.02,
        max_joint_delta_rad=0.05,
        anchor_inactive_hold_enabled=True,
        anchor_inactive_hold_ticks=3,
        hard_force_limit_n=80.0,
    )
    guard = GalbotSafetyGuard(cfg)

    meas = np.zeros(16, dtype=np.float32)
    meas[7] = 0.10
    meas[15] = 0.10
    tgt = meas.copy()

    # Converge into closed_loop with active anchor.
    r0 = guard.evaluate(tgt, meas, anchor_active=True)
    assert r0.phase == "closed_loop"
    guard.commit(r0, meas)

    # 2 inactive ticks (< 3) still follow target normally.
    tgt[0] = 0.04
    for expected_cnt, expected_q in ((1, 0.04), (2, 0.04)):
        r = guard.evaluate(tgt, meas, anchor_active=False)
        assert r.phase == "closed_loop"
        assert r.hit_anchor_hold is False
        assert r.consecutive_anchor_inactive == expected_cnt
        assert r.arm_cmd_14[0] == pytest.approx(expected_q, abs=1e-6)
        guard.commit(r, meas)
        meas[0] = expected_q

    # 3rd consecutive inactive tick enters anchor_hold: arm freezes at ref_arm (0.04) even if target jumps.
    tgt[0] = 0.12
    tgt[7] = 0.00
    r_hold = guard.evaluate(tgt, meas, anchor_active=False)
    assert r_hold.phase == "anchor_hold"
    assert r_hold.hit_anchor_hold is True
    assert r_hold.arm_cmd_14[0] == pytest.approx(0.04, abs=1e-6)
    assert r_hold.send_left_gripper is False
    assert r_hold.send_right_gripper is False
    guard.commit(r_hold, meas)

    # Hard force overload still trips even while in anchor_hold.
    with pytest.raises(SafetyViolationError, match="Hard wrist-force limit exceeded"):
        guard.evaluate(tgt, meas, anchor_active=False, wrist_force_norm_lr=(90.0, 0.0))

    # When anchor becomes active again, re-entry routes through auto_approach (capped to 0.01 rad/tick).
    r_resume = guard.evaluate(tgt, meas, anchor_active=True)
    assert r_resume.phase == "auto_approach"
    assert r_resume.hit_anchor_hold is False
    assert r_resume.consecutive_anchor_inactive == 0
    assert r_resume.arm_cmd_14[0] == pytest.approx(0.05, abs=1e-6)  # 0.04 + 0.01 auto_approach cap
    assert r_resume.send_left_gripper is True
    guard.commit(r_resume, meas)


def test_default_soft_limit_margin_allows_near_urdf_wrist_pitch(tmp_path: Path):
    cfg = GalbotOneGolfConfig(
        ft_calibration_path=str(_write_calibration(tmp_path)),
        auto_approach_enabled=False,
        max_joint_delta_rad=0.05,
    )
    guard = GalbotSafetyGuard(cfg)
    meas = np.zeros(16, dtype=np.float32)
    meas[5] = -0.80  # left_arm_joint6 at -0.80 rad (was clipped by old 0.03 margin, now allowed by 0.01)
    tgt = meas.copy()
    tgt[5] = -0.812  # URDF lower is -0.8227 -> soft lower is -0.8127
    res = guard.evaluate(tgt, meas)
    assert res.hit_soft_limit is False
    assert res.arm_cmd_14[5] == pytest.approx(-0.812, abs=1e-6)


def test_legacy_command_gripper_mode_still_uses_set_gripper_command(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        log_dir=None,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        gripper_control_mode="command",
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    robot.get_observation()
    robot.get_observation()

    robot.send_action(_make_action_dict(left_grip=0.08, right_grip=0.09))
    assert len(fake_robot.set_joint_commands_calls) == 1  # arm only
    assert len(fake_robot.set_gripper_calls) == 2
    robot.disconnect()


def test_decode_galbot_rgb_rejects_depth_format():
    with pytest.raises(ValueError, match="depth format"):
        decode_galbot_rgb({"format": "16UC1", "data": b"\x00\x01"})


def test_gripper_stall_hold_guard_98mm_never_locks_up(tmp_path: Path):
    calib = str(_write_calibration(tmp_path))

    # 1. Default config reproduces Run 1 hesitation at 98 mm: must NEVER enter stall-hold.
    cfg = GalbotOneGolfConfig(ft_calibration_path=calib, gripper_hold_window=4)
    guard = GripperStallHoldGuard(cfg)
    for _ in range(20):
        plan, st = guard.evaluate_side("left", target_m=0.0, measured_m=0.098, effort_meas=100.0)
        assert plan.stall_hold_active is False
        assert plan.should_send is True
        assert plan.width_m == pytest.approx(0.0, abs=1e-6)
        guard.commit_side("left", st)

    # 2. Even if max_entry_m is raised to 0.10 and hold engages at 98 mm, full-open (0.100 m) exits immediately.
    cfg_hi = GalbotOneGolfConfig(
        ft_calibration_path=calib,
        gripper_hold_window=3,
        gripper_hold_max_entry_m=0.10,
        gripper_hold_exit_m=0.003,
    )
    guard_hi = GripperStallHoldGuard(cfg_hi)
    for _ in range(3):
        plan, st = guard_hi.evaluate_side("left", target_m=0.0, measured_m=0.098, effort_meas=100.0)
        guard_hi.commit_side("left", st)
    assert plan.stall_hold_active is True

    p_exit, s_exit = guard_hi.evaluate_side("left", target_m=0.100, measured_m=0.098, effort_meas=100.0)
    assert p_exit.stall_hold_active is False
    assert p_exit.should_send is True
    assert p_exit.width_m == pytest.approx(0.100, abs=1e-6)
    guard_hi.commit_side("left", s_exit)

    # 3. Default gripper_hold_relax_m=0.0 ignores constant effort=100.0 telemetry without relaxing target.
    guard.reset()
    for _ in range(15):
        p_pinch, s_pinch = guard.evaluate_side("left", target_m=0.0, measured_m=0.025, effort_meas=100.0)
        guard.commit_side("left", s_pinch)
    assert p_pinch.stall_hold_active is True
    assert p_pinch.width_m == pytest.approx(0.024, abs=1e-6)


def test_parse_transform_pose_and_force_arrow_quat():
    parsed = parse_transform_pose(([0.35, 0.12, 0.82, 0.0, 0.0, 0.0, 2.0], 12345))
    assert parsed is not None
    pos, quat, rot = parsed
    np.testing.assert_allclose(pos, [0.35, 0.12, 0.82], atol=1e-12)
    np.testing.assert_allclose(quat, [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(rot, np.eye(3), atol=1e-12)
    assert parse_transform_pose(([float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1)) is None

    for vec in (
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([3.0, -4.0, 12.0]),
        np.array([-7.0, 2.0, -5.0]),
    ):
        q = quat_from_pos_x_to_vec(vec)
        rotated_x = quat_xyzw_to_rotmat(q) @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(rotated_x, vec / np.linalg.norm(vec), atol=1e-6)

    assert detect_compressed_image_format(b"\xff\xd8\xff\xe0abc") == "jpeg"
    assert detect_compressed_image_format(b"\x89PNG\r\n\x1a\n123") == "png"
    assert detect_compressed_image_format(b"not-an-image") is None


def test_build_rollout_log_paths_timestamp_pairing_and_collision_avoidance(tmp_path: Path):
    calib_path = _write_calibration(tmp_path)
    out_dir = tmp_path / "logs"
    out_dir.mkdir()
    fixed_now = datetime(2026, 12, 14, 16, 55, 12, tzinfo=timezone.utc)

    # 1. Default: JSONL enabled, MCAP disabled, timestamp appended.
    cfg_default = GalbotOneGolfConfig(
        ft_calibration_path=str(calib_path),
        log_dir=str(out_dir),
        log_name_prefix="galbot_g1_parcel_sorting_pi05_rtc_trained_30hz",
    )
    j1, m1 = build_rollout_log_paths(cfg_default, now=fixed_now)
    assert j1 == out_dir / "galbot_g1_parcel_sorting_pi05_rtc_trained_30hz_live_20261214_165512.jsonl"
    assert m1 is None

    # 2. Both JSONL & MCAP enabled: exact paired stem + collision suffix on same-second re-run.
    cfg_both = GalbotOneGolfConfig(
        ft_calibration_path=str(calib_path),
        dry_run=True,
        log_dir=str(out_dir),
        log_name_prefix="parcel / test:run",
        record_jsonl=True,
        record_mcap=True,
    )
    j2, m2 = build_rollout_log_paths(cfg_both, now=fixed_now)
    assert j2 == out_dir / "parcel_test_run_dryrun_20261214_165512.jsonl"
    assert m2 == out_dir / "parcel_test_run_dryrun_20261214_165512.mcap"
    assert j2.stem == m2.stem

    m2.write_bytes(b"existing")
    j3, m3 = build_rollout_log_paths(cfg_both, now=fixed_now)
    assert j3 == out_dir / "parcel_test_run_dryrun_20261214_165512_01.jsonl"
    assert m3 == out_dir / "parcel_test_run_dryrun_20261214_165512_01.mcap"

    # 3. Even when log_add_timestamp=False, MCAP still appends timestamp and never overwrites.
    cfg_no_ts = GalbotOneGolfConfig(
        ft_calibration_path=str(calib_path),
        log_dir=str(out_dir),
        log_name_prefix="g1_parcel",
        log_add_timestamp=False,
        record_jsonl=True,
        record_mcap=True,
    )
    j4, m4 = build_rollout_log_paths(cfg_no_ts, now=fixed_now)
    assert j4 == out_dir / "g1_parcel_live.jsonl"
    assert m4 == out_dir / "g1_parcel_live_20261214_165512.mcap"

    # 4. log_dir=None disables both outputs cleanly.
    cfg_off = GalbotOneGolfConfig(ft_calibration_path=str(calib_path), log_dir=None, record_mcap=True)
    assert build_rollout_log_paths(cfg_off, now=fixed_now) == (None, None)


def test_mcap_recorder_writes_all_foxglove_topics_and_crash_frame(tmp_path: Path):
    pytest.importorskip("foxglove")
    calib_path = _write_calibration(tmp_path)
    log_dir = tmp_path / "mcap_logs"
    fake_robot = _FakeGalbotRobot()
    fake_robot.transforms = {
        ("base_link", "left_arm_end_effector_mount_link"): ([0.40, 0.15, 0.82, 0.0, 0.0, 0.0, 1.0], 100),
        ("base_link", "right_arm_end_effector_mount_link"): ([0.40, -0.15, 0.84, 0.0, 0.0, 0.0, 1.0], 100),
    }

    cfg = GalbotOneGolfConfig(
        dry_run=False,
        ft_calibration_path=str(calib_path),
        sdk_init_wait_s=0.0,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        hard_force_limit_n=80.0,
        log_dir=str(log_dir),
        log_name_prefix="g1_parcel_rtc_trained_30hz",
        record_jsonl=True,
        record_mcap=True,
        mcap_image_mode="both",
        mcap_jpeg_quality=80,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_sdk(fake_robot))
    robot.connect()
    assert isinstance(robot._mcap_recorder, GalbotMcapRecorder)
    assert robot.telemetry_log_path is not None
    assert robot.mcap_log_path is not None
    assert robot.telemetry_log_path.stem == robot.mcap_log_path.stem
    assert re.match(r"^g1_parcel_rtc_trained_30hz_live_\d{8}_\d{6}\.mcap$", robot.mcap_log_path.name)

    robot.get_observation()  # consume connect-time probe

    # Record 3 normal closed-loop ticks (including moderate contact force to emit 3D force arrows).
    for step in range(3):
        fake_robot.force_data[_FakeForceSensor.LEFT_WRIST_FORCE]["force"]["z"] = -6.5 + 15.0 * step
        robot.get_observation()
        robot.send_action(_make_action_dict(left_grip=0.08 - 0.02 * step, right_grip=0.09))

    # Inject a 95 N crash spike -> SafetyViolationError should STILL record crash frame in JSONL + MCAP.
    fake_robot.force_data[_FakeForceSensor.LEFT_WRIST_FORCE]["force"]["z"] = -6.5 + 95.0
    robot.get_observation()
    with pytest.raises(SafetyViolationError, match="Hard wrist-force limit exceeded"):
        robot.send_action(_make_action_dict())

    recorder = robot._mcap_recorder
    jsonl_path = robot.telemetry_log_path
    mcap_path = robot.mcap_log_path
    robot.disconnect()
    assert recorder.writer_error is None
    assert recorder.written_frames == 4
    assert recorder.dropped_frames == 0

    jsonl_records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(jsonl_records) == 4
    assert jsonl_records[-1]["phase"] == "safety_violation"
    assert "Hard wrist-force limit exceeded" in jsonl_records[-1]["safety_violation"]
    assert all(isinstance(r["ts_wall_ns"], int) and "ts_iso" in r for r in jsonl_records)

    data = mcap_path.read_bytes()
    assert data.startswith(b"\x89MCAP0\r\n")
    assert data.endswith(b"\x89MCAP0\r\n")
    for expected_topic in (
        b"/camera/head_left/compressed",
        b"/camera/left_arm/compressed",
        b"/camera/right_arm/compressed",
        b"/camera/head_left/model_input/compressed",
        b"/tf",
        b"/tf/eef_pose",
        b"/policy/anchor_3d",
        b"/policy/anchor",
        b"/wrist_force/left",
        b"/wrist_force/right",
        b"/robot/state",
        b"/robot/action_target",
        b"/robot/action_applied",
        b"/robot/safety",
    ):
        assert expected_topic in data, f"Missing MCAP topic {expected_topic!r}"
