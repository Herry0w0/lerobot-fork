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

"""Configuration for Galbot G1 (galbot_one_golf) 28D-state / 17D-chassis remote rollout."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import RobotConfig

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
ARM_JOINT_NAMES_14: tuple[str, ...] = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
HEAD_JOINT_NAMES: tuple[str, ...] = ("head_joint1", "head_joint2")
LEG_JOINT_NAMES: tuple[str, ...] = tuple(f"leg_joint{i}" for i in range(1, 6))
CAMERA_NAMES: tuple[str, str, str] = ("head_left", "left_arm", "right_arm")

STATE_NAMES_16: tuple[str, ...] = (
    *LEFT_ARM_JOINT_NAMES,
    "left_arm_gripper",
    *RIGHT_ARM_JOINT_NAMES,
    "right_arm_gripper",
)
WRIST_FT_NAMES_12: tuple[str, ...] = (
    "left_wrist_fx",
    "left_wrist_fy",
    "left_wrist_fz",
    "left_wrist_tx",
    "left_wrist_ty",
    "left_wrist_tz",
    "right_wrist_fx",
    "right_wrist_fy",
    "right_wrist_fz",
    "right_wrist_tx",
    "right_wrist_ty",
    "right_wrist_tz",
)
STATE_NAMES_28: tuple[str, ...] = STATE_NAMES_16 + WRIST_FT_NAMES_12
ACTION_NAMES_17: tuple[str, ...] = (*STATE_NAMES_16, "chassis_angular_vel_z")

# Exact dual-arm joint limits (rad) extracted from galbot_one_golf.urdf.
# Order: left_arm_joint1..7, right_arm_joint1..7 (note mirror asymmetry on j4 and j6).
DEFAULT_URDF_ARM_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.00432619, 3.00432619),  # left_arm_joint1
    (-1.608062789, 1.608062789),  # left_arm_joint2
    (-2.916972222, 2.916972222),  # left_arm_joint3
    (-2.5679938779914946, 1.869862177),  # left_arm_joint4
    (-2.916972222, 2.916972222),  # left_arm_joint5
    (-0.8226646259971648, 0.7353981633974483),  # left_arm_joint6
    (-1.538202778, 1.538202778),  # left_arm_joint7
    (-3.00432619, 3.00432619),  # right_arm_joint1
    (-1.608062789, 1.608062789),  # right_arm_joint2
    (-2.916972222, 2.916972222),  # right_arm_joint3
    (-1.869862177, 2.5679938779914946),  # right_arm_joint4
    (-2.916972222, 2.916972222),  # right_arm_joint5
    (-0.7353981633974483, 0.8226646259971648),  # right_arm_joint6
    (-1.538202778, 1.538202778),  # right_arm_joint7
)

# Dual-arm starting pose aligned with the 161-episode frame-0 mean of
# galbot_g1_ft12d_chassis_view_28s_17a (avoids wrist-camera pitch OOD vs teleop demos).
DEFAULT_START_POSE_LEFT_ARM: tuple[float, ...] = (
    1.4619,
    -0.8316,
    -0.8873,
    -1.7365,
    -0.5918,
    -0.2706,
    1.3339,
)
DEFAULT_START_POSE_RIGHT_ARM: tuple[float, ...] = (
    -1.6774,
    0.7137,
    1.0643,
    1.6918,
    0.6967,
    0.3821,
    -1.2369,
)
DEFAULT_START_POSE_HEAD: tuple[float, float] = (-0.0006, 0.4936)
DEFAULT_START_POSE_LEG: tuple[float, ...] = (0.7068, 1.9138, 1.3607, -0.0002, 0.0)
DEFAULT_START_POSE_GRIPPER_M: float = 0.10


@RobotConfig.register_subclass("galbot_one_golf")
@dataclass
class GalbotOneGolfConfig(RobotConfig):
    """Configuration for Galbot G1 28D-state (16q + 12 raw F/T) / 17D-action (16q + chassis wz)."""

    # Dry-run: read real cameras, joints, and 12D raw wrist F/T + run remote inference,
    # but never start controllers, reset start pose, or actuate arms/grippers/chassis.
    dry_run: bool = False

    # Camera letterbox resolution expected by Pi0.5.
    image_height: int = 224
    image_width: int = 224

    # Sensor initialization & runtime drop protection.
    sdk_init_wait_s: float = 1.0
    sensor_warmup_timeout_s: float = 15.0
    max_consecutive_sensor_failures: int = 5

    # Startup sequence (active only when dry_run=False).
    reset_start_pose: bool = True
    skip_leg_reset: bool = False
    confirm_before_motion: bool = True
    start_pose_arm_speed_rad_s: float = 0.15
    start_pose_leg_speed_rad_s: float = 0.20
    start_pose_timeout_s: float = 45.0
    start_pose_settle_arm_s: float = 1.0
    start_pose_settle_leg_s: float = 2.0
    start_pose_left_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEFT_ARM))
    start_pose_right_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_RIGHT_ARM))
    start_pose_head: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_HEAD))
    start_pose_leg: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEG))
    start_pose_gripper_m: float = DEFAULT_START_POSE_GRIPPER_M

    # 30 Hz closed-loop command dispatch parameters.
    control_fps: float = 30.0
    time_from_start_s: float = 0.0

    # Streaming gripper dispatch via set_joint_commands(joint_groups=[left_gripper, right_gripper])
    # avoids the ~1.2 s dead-time latency of set_gripper_command. Native meter units [0.00, 0.10] m.
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.10
    gripper_velocity_mps: float = 0.15
    gripper_joint_effort: float = 10.0
    gripper_effort_n: float = 30.0  # Used only for start-pose open command.

    # Stall-hold protection for streaming gripper mode (with 98 mm non-lockup & effort=100 fixes).
    gripper_hold_on_stall: bool = True
    gripper_hold_gap_m: float = 0.005
    gripper_hold_exit_m: float = 0.003
    gripper_hold_margin_m: float = 0.001
    gripper_hold_plateau_m: float = 0.0008
    gripper_hold_max_entry_m: float = 0.090
    gripper_hold_window: int = 12
    gripper_hold_effort: float = 4.0
    gripper_hold_velocity_mps: float = 0.05
    gripper_hold_quiet_ticks: int = 9

    # 1D chassis yaw velocity control (chassis_angular_vel_z, rad/s).
    # NOTE: GalbotSDK set_base_velocity(..., duration_s > 0) synchronously nanosleeps + calls stop_base().
    # Always stream with duration_s=0.0 (non-blocking) and guard with our software watchdog instead.
    enable_chassis: bool = True
    chassis_max_angular_vel_z: float = 0.6
    chassis_deadzone_rad_s: float = 0.03
    chassis_watchdog_timeout_s: float = 0.25

    # Core dual-arm & calibration-free raw wrist-force safety guardrails.
    soft_limit_margin_rad: float = 0.01
    auto_approach_enabled: bool = True
    auto_approach_speed_rad_s: float = 0.25
    auto_approach_done_tol_rad: float = 0.03
    max_joint_delta_rad: float = 0.05
    soft_tracking_lead_rad: float = 0.20
    hard_tracking_lead_rad: float = 0.35
    max_consecutive_tracking_clamps: int = 15
    max_excursion_rad: float = 3.0
    # Calibration-free raw 3D force magnitude hard-stop (Newtons; 0 disables).
    hard_raw_force_limit_n: float = 120.0

    # Structured timestamped rollout logging (JSONL on by default; lean MCAP optional).
    log_every_n_steps: int = 15
    log_dir: str | None = "logs"
    log_name_prefix: str = "galbot_g1_ft12d_chassis"
    log_add_timestamp: bool = True
    record_jsonl: bool = True
    record_mcap: bool = False
    mcap_image_mode: str = "model_input"
    mcap_jpeg_quality: int = 85
    mcap_queue_maxsize: int = 120

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError(f"Invalid image size: {self.image_height}x{self.image_width}")
        if self.control_fps <= 0.0:
            raise ValueError(f"control_fps must be > 0, got {self.control_fps}")
        if self.time_from_start_s < 0.0:
            raise ValueError(f"time_from_start_s must be >= 0, got {self.time_from_start_s}")
        if not (0.0 <= self.gripper_min_m < self.gripper_max_m):
            raise ValueError(
                f"Expected 0 <= gripper_min_m < gripper_max_m, got [{self.gripper_min_m}, {self.gripper_max_m}]"
            )
        if self.gripper_velocity_mps <= 0.0 or self.gripper_joint_effort <= 0.0 or self.gripper_effort_n <= 0.0:
            raise ValueError("Gripper velocity and effort limits must be > 0")
        if not (self.gripper_min_m <= self.gripper_hold_max_entry_m <= self.gripper_max_m):
            raise ValueError(
                f"gripper_hold_max_entry_m ({self.gripper_hold_max_entry_m}) outside "
                f"[{self.gripper_min_m}, {self.gripper_max_m}]"
            )
        if self.gripper_hold_window < 2:
            raise ValueError(f"gripper_hold_window must be >= 2, got {self.gripper_hold_window}")
        if self.chassis_max_angular_vel_z < 0.0:
            raise ValueError(
                f"chassis_max_angular_vel_z must be >= 0, got {self.chassis_max_angular_vel_z}"
            )
        if self.chassis_deadzone_rad_s < 0.0:
            raise ValueError(f"chassis_deadzone_rad_s must be >= 0, got {self.chassis_deadzone_rad_s}")
        if self.chassis_watchdog_timeout_s < 0.0:
            raise ValueError(
                f"chassis_watchdog_timeout_s must be >= 0, got {self.chassis_watchdog_timeout_s}"
            )
        if self.soft_limit_margin_rad < 0.0:
            raise ValueError(f"soft_limit_margin_rad must be >= 0, got {self.soft_limit_margin_rad}")
        if self.auto_approach_speed_rad_s <= 0.0 or self.max_joint_delta_rad <= 0.0:
            raise ValueError("auto_approach_speed_rad_s and max_joint_delta_rad must be > 0")
        if self.soft_tracking_lead_rad <= 0.0 or self.hard_tracking_lead_rad < self.soft_tracking_lead_rad:
            raise ValueError(
                f"Expected 0 < soft_tracking_lead_rad ({self.soft_tracking_lead_rad}) "
                f"<= hard_tracking_lead_rad ({self.hard_tracking_lead_rad})"
            )
        if self.max_consecutive_tracking_clamps <= 0:
            raise ValueError(
                f"max_consecutive_tracking_clamps must be > 0, got {self.max_consecutive_tracking_clamps}"
            )
        if self.max_excursion_rad < 0.0 or self.hard_raw_force_limit_n < 0.0:
            raise ValueError("max_excursion_rad and hard_raw_force_limit_n must be >= 0")
        if len(self.start_pose_left_arm) != 7 or len(self.start_pose_right_arm) != 7:
            raise ValueError("start_pose_left_arm and start_pose_right_arm must each have 7 joints")
        if len(self.start_pose_head) != 2 or len(self.start_pose_leg) != 5:
            raise ValueError("start_pose_head must have 2 joints and start_pose_leg must have 5 joints")
        if not (self.gripper_min_m <= self.start_pose_gripper_m <= self.gripper_max_m):
            raise ValueError(
                f"start_pose_gripper_m ({self.start_pose_gripper_m}) outside "
                f"[{self.gripper_min_m}, {self.gripper_max_m}]"
            )
        if self.max_consecutive_sensor_failures <= 0:
            raise ValueError(
                f"max_consecutive_sensor_failures must be > 0, got {self.max_consecutive_sensor_failures}"
            )
        if self.log_dir is not None and isinstance(self.log_dir, str) and not self.log_dir.strip():
            self.log_dir = None
        if not self.log_name_prefix or not self.log_name_prefix.strip():
            raise ValueError("log_name_prefix must be a non-empty string")
        if self.mcap_image_mode not in {"raw", "model_input", "both"}:
            raise ValueError(
                f"mcap_image_mode must be 'raw', 'model_input', or 'both', got {self.mcap_image_mode!r}"
            )
        if not (1 <= self.mcap_jpeg_quality <= 100):
            raise ValueError(f"mcap_jpeg_quality must be in [1, 100], got {self.mcap_jpeg_quality}")
        if self.mcap_queue_maxsize <= 0:
            raise ValueError(f"mcap_queue_maxsize must be > 0, got {self.mcap_queue_maxsize}")
