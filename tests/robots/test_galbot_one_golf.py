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

"""Unit tests for the lean Galbot G1 28D-state / 17D-chassis remote rollout plugin."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from lerobot.datasets import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.processor import make_default_processors
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.galbot_one_golf import (
    ACTION_NAMES_17,
    ARM_JOINT_NAMES_14,
    CAMERA_NAMES,
    DEFAULT_START_POSE_LEFT_ARM,
    DEFAULT_START_POSE_RIGHT_ARM,
    STATE_NAMES_28,
    GalbotMcapRecorder,
    GalbotOneGolf,
    GalbotOneGolfConfig,
    GalbotSafetyGuard,
    GripperStallHoldGuard,
    SafetyViolationError,
    build_rollout_log_paths,
    decode_galbot_rgb,
    letterbox_resize_pad_uint8,
    parse_wrench_6d,
)
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import hw_to_dataset_features

_HAS_FOXGLOVE = importlib.util.find_spec("foxglove") is not None


class _FakeSensorType(Enum):
    HEAD_LEFT_CAMERA = "HEAD_LEFT_CAMERA"
    HEAD_RIGHT_CAMERA = "HEAD_RIGHT_CAMERA"
    LEFT_ARM_CAMERA = "LEFT_ARM_CAMERA"
    RIGHT_ARM_CAMERA = "RIGHT_ARM_CAMERA"


class _FakeForceSensor(Enum):
    LEFT_WRIST_FORCE = "LEFT_WRIST_FORCE"
    RIGHT_WRIST_FORCE = "RIGHT_WRIST_FORCE"


class _FakeJointGroup(Enum):
    left_gripper = "left_gripper"
    right_gripper = "right_gripper"


class _FakeControlStatus(Enum):
    SUCCESS = 0
    FAILURE = 1


@dataclass
class _FakeJointCommand:
    position: float = 0.0
    velocity: float = 0.0
    effort: float = 0.0


@dataclass
class _FakeGripperState:
    width: float
    velocity: float = 0.0
    effort: float = 100.0


def _encode_jpeg_rgb(rgb: np.ndarray) -> dict[str, Any]:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return {"format": "jpeg", "data": buf.tobytes()}


class _FakeGalbotRobot:
    """In-memory mock of ``galbot_sdk.g1.GalbotRobot`` for deterministic unit tests."""

    def __init__(self) -> None:
        self.init_sensors: set[Any] | None = None
        self.init_return: bool = True
        self.init_called: bool = False
        self.on_init_hook: Any = None
        self.controllers_started: list[str] = []
        self.start_controller_status: Any = _FakeControlStatus.SUCCESS

        self.arm_positions: list[float] = list(DEFAULT_START_POSE_LEFT_ARM) + list(DEFAULT_START_POSE_RIGHT_ARM)
        self.left_gripper_width: float = 0.095
        self.right_gripper_width: float = 0.092
        self.left_wrench: list[float] = [45.0, -6.0, 20.0, 0.4, -0.2, 0.1]
        self.right_wrench: list[float] = [18.0, -4.0, 38.0, -0.3, 0.5, -0.1]
        self.force_override: dict[_FakeForceSensor, Any] = {}

        # Distinct pure colors per camera to validate BGR->RGB conversion and routing.
        red_img = np.zeros((240, 320, 3), dtype=np.uint8)
        red_img[:, :, 0] = 240  # Red in RGB
        green_img = np.zeros((240, 320, 3), dtype=np.uint8)
        green_img[:, :, 1] = 240  # Green in RGB
        blue_img = np.zeros((240, 320, 3), dtype=np.uint8)
        blue_img[:, :, 2] = 240  # Blue in RGB
        self.camera_frames: dict[_FakeSensorType, dict[str, Any]] = {
            _FakeSensorType.HEAD_LEFT_CAMERA: _encode_jpeg_rgb(red_img),
            _FakeSensorType.LEFT_ARM_CAMERA: _encode_jpeg_rgb(green_img),
            _FakeSensorType.RIGHT_ARM_CAMERA: _encode_jpeg_rgb(blue_img),
        }

        self.arm_commands: list[tuple[list[float], list[str], float]] = []
        self.gripper_joint_commands: list[tuple[list[_FakeJointCommand], list[Any], float]] = []
        self.gripper_commands: list[tuple[Any, float, float, float, bool]] = []
        self.joint_position_resets: list[tuple[list[float], list[str], float]] = []
        self.base_velocities: list[tuple[list[float], list[float], float]] = []
        self.stop_base_calls: int = 0
        self.stop_trajectory_calls: int = 0
        self.shutdown_calls: list[str] = []

        self.arm_cmd_status: Any = _FakeControlStatus.SUCCESS
        self.gripper_cmd_status: Any = _FakeControlStatus.SUCCESS
        self.base_vel_status: Any = _FakeControlStatus.SUCCESS

    def init(self, sensor_set: set[Any]) -> bool:
        self.init_called = True
        self.init_sensors = set(sensor_set)
        if self.on_init_hook is not None:
            self.on_init_hook()
        return self.init_return

    def start_controller(self, group: str) -> Any:
        self.controllers_started.append(group)
        return self.start_controller_status

    def get_rgb_data(self, sensor: _FakeSensorType) -> dict[str, Any]:
        if sensor not in self.camera_frames:
            raise KeyError(f"Unexpected camera sensor {sensor}")
        return self.camera_frames[sensor]

    def get_joint_positions(self, groups: list[Any], joint_names: list[str]) -> list[float]:
        assert groups == []
        assert joint_names == list(ARM_JOINT_NAMES_14)
        return list(self.arm_positions)

    def get_gripper_state(self, group: Any) -> _FakeGripperState:
        if group == _FakeJointGroup.left_gripper:
            return _FakeGripperState(width=self.left_gripper_width)
        if group == _FakeJointGroup.right_gripper:
            return _FakeGripperState(width=self.right_gripper_width)
        raise KeyError(f"Unknown gripper group {group}")

    def get_force_sensor_data(self, sensor: _FakeForceSensor) -> dict[str, Any] | None:
        if sensor in self.force_override:
            return self.force_override[sensor]
        vals = self.left_wrench if sensor == _FakeForceSensor.LEFT_WRIST_FORCE else self.right_wrench
        return {
            "force": {"x": vals[0], "y": vals[1], "z": vals[2]},
            "torque": {"x": vals[3], "y": vals[4], "z": vals[5]},
        }

    def set_gripper_command(
        self, group: Any, width_m: float, velocity: float, effort: float, is_blocking: bool
    ) -> Any:
        self.gripper_commands.append((group, width_m, velocity, effort, is_blocking))
        return _FakeControlStatus.SUCCESS

    def set_joint_positions(
        self,
        positions: list[float],
        joint_names: list[str],
        is_blocking: bool = True,
        speed_rad_s: float = 0.15,
        timeout_s: float = 45.0,
    ) -> Any:
        del is_blocking, timeout_s
        self.joint_position_resets.append((list(positions), list(joint_names), speed_rad_s))
        return _FakeControlStatus.SUCCESS

    def set_joint_commands(
        self,
        cmds: list[_FakeJointCommand],
        *,
        joint_names: list[str] | None = None,
        joint_groups: list[Any] | None = None,
        time_from_start_s: float = 0.0,
    ) -> Any:
        if joint_names is not None:
            self.arm_commands.append(([c.position for c in cmds], list(joint_names), time_from_start_s))
            return self.arm_cmd_status
        if joint_groups is not None:
            self.gripper_joint_commands.append((list(cmds), list(joint_groups), time_from_start_s))
            return self.gripper_cmd_status
        raise AssertionError("set_joint_commands requires joint_names or joint_groups")

    def set_base_velocity(
        self, linear_velocity: list[float], angular_velocity: list[float], duration_s: float
    ) -> Any:
        self.base_velocities.append((list(linear_velocity), list(angular_velocity), float(duration_s)))
        return self.base_vel_status

    def stop_base(self) -> Any:
        self.stop_base_calls += 1
        return _FakeControlStatus.SUCCESS

    def stop_trajectory_execution(self) -> Any:
        self.stop_trajectory_calls += 1
        return _FakeControlStatus.SUCCESS

    def request_shutdown(self) -> None:
        self.shutdown_calls.append("request_shutdown")

    def wait_for_shutdown(self) -> None:
        self.shutdown_calls.append("wait_for_shutdown")

    def destroy(self) -> None:
        self.shutdown_calls.append("destroy")


def _make_fake_sdk(fake_robot: _FakeGalbotRobot) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        GalbotRobot=lambda: fake_robot,
        SensorType=_FakeSensorType,
        GalbotOneFoxtrotSensor=_FakeForceSensor,
        G1JointGroup=_FakeJointGroup,
        ControlStatus=_FakeControlStatus,
        JointCommand=_FakeJointCommand,
    )


def _action_dict_from_state(
    fake_robot: _FakeGalbotRobot,
    *,
    arm_delta: float = 0.0,
    left_gripper: float | None = None,
    right_gripper: float | None = None,
    chassis_wz: float = 0.0,
) -> dict[str, float]:
    vec = np.empty(17, dtype=np.float64)
    vec[0:7] = np.asarray(fake_robot.arm_positions[0:7], dtype=np.float64) + arm_delta
    vec[7] = fake_robot.left_gripper_width if left_gripper is None else left_gripper
    vec[8:15] = np.asarray(fake_robot.arm_positions[7:14], dtype=np.float64) + arm_delta
    vec[15] = fake_robot.right_gripper_width if right_gripper is None else right_gripper
    vec[16] = chassis_wz
    return {name: float(vec[idx]) for idx, name in enumerate(ACTION_NAMES_17)}


def test_config_registration_and_validation() -> None:
    assert RobotConfig.get_choice_name(GalbotOneGolfConfig) == "galbot_one_golf"
    cfg = GalbotOneGolfConfig(dry_run=True, log_dir=None)
    robot = make_robot_from_config(cfg)
    assert isinstance(robot, GalbotOneGolf)
    assert robot.supports_command_hold is True
    assert ThreadSafeRobot(robot).supports_command_hold is True

    with pytest.raises(ValueError, match="chassis_watchdog_timeout_s"):
        GalbotOneGolfConfig(chassis_watchdog_timeout_s=-0.1)
    with pytest.raises(ValueError, match="chassis_max_angular_vel_z"):
        GalbotOneGolfConfig(chassis_max_angular_vel_z=-0.1)
    with pytest.raises(ValueError, match="hard_raw_force_limit_n"):
        GalbotOneGolfConfig(hard_raw_force_limit_n=-5.0)
    with pytest.raises(ValueError, match="mcap_image_mode"):
        GalbotOneGolfConfig(mcap_image_mode="invalid")


def test_rollout_feature_contract_matches_28s_17a() -> None:
    robot = GalbotOneGolf(GalbotOneGolfConfig(dry_run=True, log_dir=None))
    _, _, obs_proc = make_default_processors()
    obs_features = aggregate_pipeline_dataset_features(
        pipeline=obs_proc,
        initial_features=create_initial_features(observation=robot.observation_features),
        use_videos=False,
    )
    action_features = hw_to_dataset_features(robot.action_features, ACTION, use_video=False)
    combined = {**obs_features, **action_features}

    assert combined["observation.state"]["shape"] == (28,)
    assert tuple(combined["observation.state"]["names"]) == STATE_NAMES_28
    assert combined["action"]["shape"] == (17,)
    assert tuple(combined["action"]["names"]) == ACTION_NAMES_17
    for cam in CAMERA_NAMES:
        key = f"{OBS_STR}.images.{cam}"
        assert combined[key]["shape"] == (224, 224, 3)


def test_dry_run_sensor_alignment_and_zero_actuation(tmp_path: Path) -> None:
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=True,
        sdk_init_wait_s=0.0,
        log_dir=str(tmp_path),
        log_name_prefix="unit_dry",
        record_jsonl=True,
        record_mcap=False,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_fake_sdk(fake_robot))
    robot.connect()
    try:
        assert fake_robot.init_sensors == {
            _FakeSensorType.HEAD_LEFT_CAMERA,
            _FakeSensorType.LEFT_ARM_CAMERA,
            _FakeSensorType.RIGHT_ARM_CAMERA,
        }
        assert _FakeSensorType.HEAD_RIGHT_CAMERA not in fake_robot.init_sensors
        assert fake_robot.controllers_started == []
        assert fake_robot.joint_position_resets == []

        obs = robot.get_observation()
        for cam in CAMERA_NAMES:
            assert obs[cam].shape == (224, 224, 3)
            assert obs[cam].dtype == np.uint8

        # Centered letterbox for 240x320 -> 168x224: top/bottom 28 px black, center preserves RGB channels.
        assert int(obs["head_left"][0, 112].sum()) == 0
        assert obs["head_left"][112, 112, 0] > 200 and obs["head_left"][112, 112, 2] < 30  # Red
        assert obs["left_arm"][112, 112, 1] > 200 and obs["left_arm"][112, 112, 0] < 30  # Green
        assert obs["right_arm"][112, 112, 2] > 200 and obs["right_arm"][112, 112, 0] < 30  # Blue

        # Native meter gripper widths (NEVER *100) and raw 12D wrist F/T pass-through.
        assert obs["left_arm_gripper"] == pytest.approx(0.095, abs=1e-5)
        assert obs["right_arm_gripper"] == pytest.approx(0.092, abs=1e-5)
        assert [obs[k] for k in STATE_NAMES_28[16:22]] == pytest.approx(fake_robot.left_wrench, abs=1e-4)
        assert [obs[k] for k in STATE_NAMES_28[22:28]] == pytest.approx(fake_robot.right_wrench, abs=1e-4)

        action = _action_dict_from_state(fake_robot, arm_delta=0.01, chassis_wz=0.25)
        applied = robot.send_action(action)
        assert applied["chassis_angular_vel_z"] == pytest.approx(0.25, abs=1e-5)
        robot.hold()

        # Zero motion calls in dry_run.
        assert fake_robot.arm_commands == []
        assert fake_robot.gripper_joint_commands == []
        assert fake_robot.base_velocities == []
        assert fake_robot.stop_base_calls == 0
        assert fake_robot.stop_trajectory_calls == 0

        assert robot.telemetry_log_path is not None and robot.telemetry_log_path.exists()
        assert robot.mcap_log_path is None
        lines = robot.telemetry_log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["dry_run"] is True
        assert rec["phase"] == "dry_run"
        assert len(rec["state_28d"]) == 28
        assert len(rec["target_17d"]) == 17
        assert len(rec["applied_17d"]) == 17
    finally:
        robot.disconnect()

    assert fake_robot.stop_base_calls == 0
    assert fake_robot.stop_trajectory_calls == 0
    assert fake_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]


def test_live_connect_start_pose_and_abort_cleanup() -> None:
    # 1. Init failure must not call stop_base/stop_trajectory/shutdown on an uninitialized SDK handle.
    fail_robot = _FakeGalbotRobot()
    fail_robot.init_return = False
    r_fail = GalbotOneGolf(
        GalbotOneGolfConfig(dry_run=False, sdk_init_wait_s=0.0, log_dir=None),
        sdk_loader=lambda: _make_fake_sdk(fail_robot),
    )
    with pytest.raises(RuntimeError, match="init"):
        r_fail.connect()
    assert fail_robot.stop_base_calls == 0
    assert fail_robot.stop_trajectory_calls == 0
    assert fail_robot.shutdown_calls == []

    # 2. Operator abort after start-pose reset stops base & trajectory cleanly.
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        sdk_init_wait_s=0.0,
        start_pose_settle_arm_s=0.0,
        start_pose_settle_leg_s=0.0,
        log_dir=None,
    )
    robot = GalbotOneGolf(
        cfg,
        sdk_loader=lambda: _make_fake_sdk(fake_robot),
        confirm_fn=lambda _: "q",
    )
    with pytest.raises(RuntimeError, match="aborted"):
        robot.connect()
    assert fake_robot.controllers_started == ["all"]
    assert len(fake_robot.gripper_commands) == 2
    assert len(fake_robot.joint_position_resets) == 2  # arm+head and leg
    assert fake_robot.stop_base_calls == 1
    assert fake_robot.stop_trajectory_calls == 1
    assert fake_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]


def test_arm_safety_guardrails_and_auto_approach_freezes_chassis() -> None:
    cfg = GalbotOneGolfConfig(
        auto_approach_enabled=True,
        auto_approach_speed_rad_s=0.25,
        auto_approach_done_tol_rad=0.03,
        max_joint_delta_rad=0.05,
        soft_tracking_lead_rad=0.10,
        hard_tracking_lead_rad=0.20,
        max_consecutive_tracking_clamps=2,
        max_excursion_rad=0.50,
        chassis_max_angular_vel_z=0.50,
        chassis_deadzone_rad_s=0.03,
    )
    guard = GalbotSafetyGuard(cfg)
    meas = np.zeros(16, dtype=np.float64)
    meas[7] = 0.08
    meas[15] = 0.08

    # During auto_approach, arm steps at <= 0.25/30 rad and chassis wz MUST be frozen to 0.0!
    tgt = np.zeros(17, dtype=np.float64)
    tgt[0] = 0.04  # > auto_approach_done_tol_rad (0.03)
    tgt[16] = 0.45
    res = guard.evaluate(tgt, meas)
    assert res.phase == "auto_approach"
    assert res.arm_cmd_14[0] == pytest.approx(0.25 / 30.0, abs=1e-5)
    assert res.chassis_wz == 0.0
    guard.commit(res, meas)

    # Once measured & target are within tolerance, transitions to closed_loop and enables chassis wz.
    meas_aligned = meas.copy()
    meas_aligned[0] = 0.025
    tgt_cl = np.zeros(17, dtype=np.float64)
    tgt_cl[0] = 0.025
    tgt_cl[16] = 0.80  # exceeds 0.50 -> clipped
    res_cl = guard.evaluate(tgt_cl, meas_aligned)
    assert res_cl.phase == "closed_loop"
    assert res_cl.chassis_wz == pytest.approx(0.50, abs=1e-6)
    assert res_cl.hit_chassis_limit is True
    guard.commit(res_cl, meas_aligned)

    # Deadzone suppresses tiny chassis yaw (< 0.03 rad/s -> 0.0).
    tgt_dz = tgt_cl.copy()
    tgt_dz[16] = -0.025
    res_dz = guard.evaluate(tgt_dz, meas_aligned)
    assert res_dz.chassis_wz == 0.0
    assert res_dz.hit_chassis_limit is False

    # Sustained soft tracking-lead clamp trips SafetyViolationError on 2nd consecutive tick.
    guard2 = GalbotSafetyGuard(
        GalbotOneGolfConfig(
            auto_approach_enabled=False,
            max_joint_delta_rad=0.15,
            soft_tracking_lead_rad=0.08,
            hard_tracking_lead_rad=0.25,
            max_consecutive_tracking_clamps=2,
        )
    )
    tgt_lead = np.zeros(17, dtype=np.float64)
    tgt_lead[0] = 0.12
    r1 = guard2.evaluate(tgt_lead, meas)
    assert r1.hit_tracking_lead_clamp is True
    assert r1.arm_cmd_14[0] == pytest.approx(0.08, abs=1e-5)
    guard2.commit(r1, meas)
    with pytest.raises(SafetyViolationError, match="Sustained tracking-lead"):
        guard2.evaluate(tgt_lead, meas)


def test_gripper_stall_hold_and_98mm_non_lockup_regression() -> None:
    cfg = GalbotOneGolfConfig(
        gripper_hold_on_stall=True,
        gripper_hold_gap_m=0.005,
        gripper_hold_exit_m=0.003,
        gripper_hold_margin_m=0.001,
        gripper_hold_plateau_m=0.0008,
        gripper_hold_max_entry_m=0.090,
        gripper_hold_window=4,
        gripper_hold_quiet_ticks=2,
    )
    guard = GripperStallHoldGuard(cfg)

    # Regression 1: plateau at 98 mm (> 90 mm max_entry) with target 90 mm MUST NOT lock up!
    for _ in range(10):
        plan, st = guard.evaluate_side("left", target_m=0.090, measured_m=0.098)
        guard.commit_side("left", st)
        assert plan.stall_hold_active is False
        assert plan.should_send is True

    # Normal pinch at 40 mm with target 15 mm engages on tick 4, enters quiet hold after 2 ticks.
    for tick in range(1, 8):
        plan, st = guard.evaluate_side("right", target_m=0.015, measured_m=0.040)
        guard.commit_side("right", st)
        if tick < 4:
            assert plan.stall_hold_active is False
        else:
            assert plan.stall_hold_active is True
            assert plan.width_m == pytest.approx(0.039, abs=1e-6)
            assert plan.quiet_skipped is (tick >= 6)
            assert plan.should_send is (tick < 6)

    # Releasing gripper (target >= measured + 3 mm) exits stall-hold immediately.
    plan_rel, st_rel = guard.evaluate_side("right", target_m=0.080, measured_m=0.040)
    guard.commit_side("right", st_rel)
    assert plan_rel.stall_hold_active is False
    assert plan_rel.should_send is True
    assert plan_rel.width_m == pytest.approx(0.080, abs=1e-6)


def test_chassis_dispatch_lifecycle_and_no_chassis_mode() -> None:
    # 1. Chassis enabled: deadzone stays quiet, active wz streams non-blocking with duration_s=0.0,
    # zero-transition publishes non-blocking zero velocity, hold/disconnect call stop_base RPC.
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        sdk_init_wait_s=0.0,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        enable_chassis=True,
        chassis_deadzone_rad_s=0.03,
        chassis_max_angular_vel_z=0.50,
        chassis_watchdog_timeout_s=0.08,
        log_dir=None,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_fake_sdk(fake_robot))
    robot.connect()
    try:
        robot.get_observation()

        # Static Task 2 (tiny wz inside deadzone): zero set_base_velocity and zero stop_base calls.
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.01))
        assert fake_robot.base_velocities == []
        assert fake_robot.stop_base_calls == 0

        # Active rotation (clipped at 0.50 rad/s; duration_s MUST be 0.0 so SDK never nanosleeps).
        applied = robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.75))
        assert applied["chassis_angular_vel_z"] == pytest.approx(0.50, abs=1e-6)
        assert fake_robot.base_velocities == [([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], 0.0)]
        assert fake_robot.stop_base_calls == 0

        # Transition back to zero publishes non-blocking zero twist (does NOT block 30 Hz loop with stop_base).
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.0))
        assert fake_robot.base_velocities == [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], 0.0),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0),
        ]
        assert fake_robot.stop_base_calls == 0

        # Staying at zero does NOT spam zero velocity or stop_base.
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.0))
        assert len(fake_robot.base_velocities) == 2
        assert fake_robot.stop_base_calls == 0

        # Software watchdog: if non-zero wz stalls without refresh > 0.08s, watchdog publishes zero twist.
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.30))
        assert len(fake_robot.base_velocities) == 3
        deadline = time.monotonic() + 0.5
        while len(fake_robot.base_velocities) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(fake_robot.base_velocities) == 4
        assert fake_robot.base_velocities[-1] == ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)

        # hold() while already stationary (after watchdog zeroed chassis) holds arm pose
        # without invoking blocking stop_base() RPC.
        robot.hold()
        assert fake_robot.stop_base_calls == 0
        assert len(fake_robot.arm_commands) == 6  # 5 send_action + 1 hold

        # hold() while actively rotating invokes stop_base() once, then skips it on subsequent
        # stationary hold ticks so 30 Hz startup/starvation waits are never stalled.
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=-0.25))
        assert len(fake_robot.base_velocities) == 5
        robot.hold()
        assert fake_robot.stop_base_calls == 1
        robot.hold()
        assert fake_robot.stop_base_calls == 1
        assert len(fake_robot.arm_commands) == 9  # 6 + 1 send_action + 2 holds
    finally:
        robot.disconnect()
    assert fake_robot.stop_base_calls == 2

    # 2. Arms-only mode (--no-chassis): NEVER touches set_base_velocity or stop_base!
    fake_arms_only = _FakeGalbotRobot()
    cfg_arms = GalbotOneGolfConfig(
        dry_run=False,
        sdk_init_wait_s=0.0,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        enable_chassis=False,
        log_dir=None,
    )
    robot_arms = GalbotOneGolf(cfg_arms, sdk_loader=lambda: _make_fake_sdk(fake_arms_only))
    robot_arms.connect()
    try:
        robot_arms.get_observation()
        applied_arms = robot_arms.send_action(_action_dict_from_state(fake_arms_only, chassis_wz=0.40))
        assert applied_arms["chassis_angular_vel_z"] == 0.0
        robot_arms.hold()
    finally:
        robot_arms.disconnect()
    assert fake_arms_only.base_velocities == []
    assert fake_arms_only.stop_base_calls == 0
    assert fake_arms_only.stop_trajectory_calls == 1


def test_raw_wrist_force_hard_stop_and_crash_logging(tmp_path: Path) -> None:
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        sdk_init_wait_s=0.0,
        reset_start_pose=False,
        confirm_before_motion=False,
        auto_approach_enabled=False,
        hard_raw_force_limit_n=120.0,
        log_dir=str(tmp_path),
        log_name_prefix="force_stop",
        record_jsonl=True,
        record_mcap=_HAS_FOXGLOVE,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_fake_sdk(fake_robot))
    robot.connect()
    try:
        # Normal tick (~49.6 N left, ~42.2 N right) succeeds.
        robot.get_observation()
        robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.20))
        assert len(fake_robot.base_velocities) == 1

        # Spike left raw force to 150 N -> immediate hard stop + crash frame logged.
        fake_robot.left_wrench = [0.0, 0.0, -150.0, 0.0, 0.0, 0.0]
        robot.get_observation()
        with pytest.raises(SafetyViolationError, match="Hard raw wrist-force"):
            robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.20))

        assert fake_robot.stop_base_calls >= 1
        assert fake_robot.stop_trajectory_calls >= 1
        assert robot.telemetry_log_path is not None
        records = [
            json.loads(line)
            for line in robot.telemetry_log_path.read_text(encoding="utf-8").strip().splitlines()
        ]
        assert len(records) == 2
        assert records[1]["phase"] == "safety_violation"
        assert records[1]["applied_17d"] is None
        assert "Hard raw wrist-force" in records[1]["safety_violation"]
    finally:
        robot.disconnect()

    if _HAS_FOXGLOVE:
        assert robot.mcap_log_path is not None and robot.mcap_log_path.exists()
        assert robot.mcap_log_path.stat().st_size > 0


def test_wrist_ft_drop_protection() -> None:
    fake_robot = _FakeGalbotRobot()
    cfg = GalbotOneGolfConfig(
        dry_run=True,
        sdk_init_wait_s=0.0,
        max_consecutive_sensor_failures=3,
        log_dir=None,
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_fake_sdk(fake_robot))
    robot.connect()
    try:
        obs0 = robot.get_observation()
        assert obs0["left_wrist_fx"] == pytest.approx(45.0, abs=1e-4)

        # 2 consecutive drops hold last valid wrench; 3rd drop raises RuntimeError.
        fake_robot.force_override[_FakeForceSensor.LEFT_WRIST_FORCE] = None
        obs1 = robot.get_observation()
        obs2 = robot.get_observation()
        assert obs1["left_wrist_fx"] == pytest.approx(45.0, abs=1e-4)
        assert obs2["left_wrist_fx"] == pytest.approx(45.0, abs=1e-4)
        with pytest.raises(RuntimeError, match="3 consecutive ticks"):
            robot.get_observation()
    finally:
        robot.disconnect()


def test_build_rollout_log_paths_timestamp_and_collision(tmp_path: Path) -> None:
    fixed_dt = datetime(2026, 12, 16, 17, 5, 30, tzinfo=timezone.utc)
    cfg = GalbotOneGolfConfig(
        dry_run=False,
        log_dir=str(tmp_path),
        log_name_prefix="galbot g1/t0",
        log_add_timestamp=True,
        record_jsonl=True,
        record_mcap=True,
    )
    j1, m1 = build_rollout_log_paths(cfg, now=fixed_dt)
    assert j1 == tmp_path / "galbot_g1_t0_live_20261216_170530.jsonl"
    assert m1 == tmp_path / "galbot_g1_t0_live_20261216_170530.mcap"
    j1.touch()
    j2, m2 = build_rollout_log_paths(cfg, now=fixed_dt)
    assert j2 == tmp_path / "galbot_g1_t0_live_20261216_170530_01.jsonl"
    assert m2 == tmp_path / "galbot_g1_t0_live_20261216_170530_01.mcap"

    # Even with log_add_timestamp=False, MCAP still includes a timestamp so recordings are never clobbered.
    cfg_nots = GalbotOneGolfConfig(
        dry_run=True,
        log_dir=str(tmp_path),
        log_name_prefix="run",
        log_add_timestamp=False,
        record_jsonl=True,
        record_mcap=True,
    )
    j3, m3 = build_rollout_log_paths(cfg_nots, now=fixed_dt)
    assert j3 == tmp_path / "run_dryrun.jsonl"
    assert m3 == tmp_path / "run_dryrun_20261216_170530.mcap"


@pytest.mark.skipif(not _HAS_FOXGLOVE, reason="foxglove-sdk not installed")
def test_mcap_recorder_topics_and_deferred_foxglove_import(tmp_path: Path) -> None:
    # Verify foxglove is NOT imported prior to GalbotRobot.init().
    had_foxglove = "foxglove" in sys.modules
    if not had_foxglove:
        seen_foxglove_at_init: list[bool] = []
        fake_robot = _FakeGalbotRobot()
        fake_robot.on_init_hook = lambda: seen_foxglove_at_init.append("foxglove" in sys.modules)
    else:
        seen_foxglove_at_init = [False]
        fake_robot = _FakeGalbotRobot()

    cfg = GalbotOneGolfConfig(
        dry_run=True,
        sdk_init_wait_s=0.0,
        log_dir=str(tmp_path),
        log_name_prefix="mcap_e2e",
        record_jsonl=True,
        record_mcap=True,
        mcap_image_mode="model_input",
    )
    robot = GalbotOneGolf(cfg, sdk_loader=lambda: _make_fake_sdk(fake_robot))
    robot.connect()
    try:
        assert seen_foxglove_at_init == [False]
        for step_idx in range(3):
            robot.get_observation()
            robot.send_action(_action_dict_from_state(fake_robot, chassis_wz=0.1 * step_idx))
        assert robot._mcap_recorder is not None
        rec_ref = robot._mcap_recorder
    finally:
        robot.disconnect()

    assert rec_ref.writer_error is None
    assert rec_ref.dropped_frames == 0
    assert rec_ref.written_frames == 3

    mcap_path = robot.mcap_log_path
    assert mcap_path is not None and mcap_path.exists()
    raw = mcap_path.read_bytes()
    assert raw[:8] == b"\x89MCAP0\r\n"
    assert raw[-8:] == b"\x89MCAP0\r\n"
    for topic in (
        b"/camera/head_left/compressed",
        b"/camera/left_arm/compressed",
        b"/camera/right_arm/compressed",
        b"/robot/state",
        b"/robot/action_target",
        b"/robot/action_applied",
        b"/robot/safety",
    ):
        assert topic in raw, f"Missing expected MCAP topic {topic!r}"


def test_decode_letterbox_and_wrench_helpers() -> None:
    with pytest.raises(ValueError, match="depth"):
        decode_galbot_rgb({"format": "16UC1", "data": b"1234"})
    assert parse_wrench_6d(None) is None
    assert parse_wrench_6d({"force": {"x": 1.0}}) is None
    w = parse_wrench_6d(
        {"force": {"x": 1, "y": 2, "z": 3}, "torque": {"x": 0.1, "y": 0.2, "z": 0.3}}
    )
    assert w is not None and w.tolist() == pytest.approx([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    rgb = np.full((120, 240, 3), 128, dtype=np.uint8)
    out = letterbox_resize_pad_uint8(rgb, 224, 224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert int(out[0, 0].sum()) == 0
    assert int(out[112, 112, 0]) == 128
