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

"""Configuration for the Galbot G1 (galbot_one_golf) LeRobot hardware plugin."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import RobotConfig

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
ARM_JOINT_NAMES_14: tuple[str, ...] = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
HEAD_JOINT_NAMES: tuple[str, ...] = ("head_joint1", "head_joint2")
LEG_JOINT_NAMES: tuple[str, ...] = tuple(f"leg_joint{i}" for i in range(1, 6))
CAMERA_NAMES: tuple[str, str, str] = ("head_left", "left_arm", "right_arm")

# Exact dual-arm joint limits (rad) extracted from galbot_one_golf.urdf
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

# Parcel-sorting standard starting pose (aligned with tools/set_start_pose.py, 2026-12-04).
DEFAULT_START_POSE_LEFT_ARM: tuple[float, ...] = (
    1.5203,
    -0.6245,
    -0.9635,
    -1.5254,
    -0.7034,
    -0.1852,
    1.3015,
)
DEFAULT_START_POSE_RIGHT_ARM: tuple[float, ...] = (
    -1.5203,
    0.6245,
    0.9635,
    1.5254,
    0.7034,
    0.1852,
    -1.3015,
)
DEFAULT_START_POSE_HEAD: tuple[float, float] = (-0.0006, 0.4936)
DEFAULT_START_POSE_LEG: tuple[float, ...] = (0.7068, 1.9138, 1.3607, -0.0002, 0.0)
DEFAULT_START_POSE_GRIPPER_M: float = 0.10


@RobotConfig.register_subclass("galbot_one_golf")
@dataclass
class GalbotOneGolfConfig(RobotConfig):
    """Configuration for the Galbot G1 (galbot_one_golf) dual-arm parcel-sorting robot."""

    # Dry-run mode: read real cameras, joints, wrist force, and TF, and run remote inference,
    # but never start controllers, move to start pose, or dispatch motor/gripper commands.
    dry_run: bool = False

    # Required offline FT gravity-compensation calibration JSON (must exist at connect time).
    ft_calibration_path: str = "configs/ft_calibration_parcel_sorting.json"
    force_asinh_scale_n: float = 5.0
    force_causal_tare_frames: int = 10

    # Expose 23D actions (16D dual-arm/gripper + 7D visual anchor) to match the parcel sorting
    # policy server contract; only the first 16D motor channels are commanded to hardware.
    include_anchor_action: bool = True

    # Camera letterbox resolution expected by Pi0.5.
    image_height: int = 224
    image_width: int = 224

    # TF frames used for online SO(3) gravity compensation (matching mcap_processor/schema.py).
    base_frame: str = "base_link"
    left_eef_frame: str = "left_arm_end_effector_mount_link"
    right_eef_frame: str = "right_arm_end_effector_mount_link"
    tf_timeout_ms: int = 100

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
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.10
    gripper_velocity_mps: float = 0.10
    gripper_effort_n: float = 30.0
    gripper_deadband_m: float = 0.002

    # Multi-layer safety guardrails.
    soft_limit_margin_rad: float = 0.03
    auto_approach_enabled: bool = True
    auto_approach_speed_rad_s: float = 0.25
    auto_approach_done_tol_rad: float = 0.03
    max_joint_delta_rad: float = 0.05
    soft_tracking_lead_rad: float = 0.20
    hard_tracking_lead_rad: float = 0.35
    max_consecutive_tracking_clamps: int = 15
    max_excursion_rad: float = 3.0
    anchor_active_threshold: float = 0.5

    # Diagnostics & optional per-tick JSONL telemetry output.
    log_every_n_steps: int = 15
    telemetry_log_path: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.ft_calibration_path:
            raise ValueError("ft_calibration_path must be a non-empty path to ft_calibration.json")
        if self.force_asinh_scale_n <= 0.0:
            raise ValueError(f"force_asinh_scale_n must be > 0, got {self.force_asinh_scale_n}")
        if self.force_causal_tare_frames < 0:
            raise ValueError(f"force_causal_tare_frames must be >= 0, got {self.force_causal_tare_frames}")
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
        if self.gripper_velocity_mps <= 0.0:
            raise ValueError(f"gripper_velocity_mps must be > 0, got {self.gripper_velocity_mps}")
        if self.gripper_effort_n <= 0.0:
            raise ValueError(f"gripper_effort_n must be > 0, got {self.gripper_effort_n}")
        if self.gripper_deadband_m < 0.0:
            raise ValueError(f"gripper_deadband_m must be >= 0, got {self.gripper_deadband_m}")
        if self.soft_limit_margin_rad < 0.0:
            raise ValueError(f"soft_limit_margin_rad must be >= 0, got {self.soft_limit_margin_rad}")
        if self.auto_approach_speed_rad_s <= 0.0:
            raise ValueError(f"auto_approach_speed_rad_s must be > 0, got {self.auto_approach_speed_rad_s}")
        if self.auto_approach_done_tol_rad < 0.0:
            raise ValueError(f"auto_approach_done_tol_rad must be >= 0, got {self.auto_approach_done_tol_rad}")
        if self.max_joint_delta_rad <= 0.0:
            raise ValueError(f"max_joint_delta_rad must be > 0, got {self.max_joint_delta_rad}")
        if self.soft_tracking_lead_rad <= 0.0:
            raise ValueError(f"soft_tracking_lead_rad must be > 0, got {self.soft_tracking_lead_rad}")
        if self.hard_tracking_lead_rad < self.soft_tracking_lead_rad:
            raise ValueError(
                f"hard_tracking_lead_rad ({self.hard_tracking_lead_rad}) must be >= "
                f"soft_tracking_lead_rad ({self.soft_tracking_lead_rad})"
            )
        if self.max_consecutive_tracking_clamps <= 0:
            raise ValueError(
                f"max_consecutive_tracking_clamps must be > 0, got {self.max_consecutive_tracking_clamps}"
            )
        if self.max_excursion_rad < 0.0:
            raise ValueError(f"max_excursion_rad must be >= 0, got {self.max_excursion_rad}")
        if self.start_pose_arm_speed_rad_s <= 0.0 or self.start_pose_leg_speed_rad_s <= 0.0:
            raise ValueError("start_pose speeds must be > 0")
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
