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

"""Pure-NumPy geometry helpers and tiered safety guardrails for Galbot G1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config_galbot_one_golf import DEFAULT_URDF_ARM_LIMITS, GalbotOneGolfConfig

# Indices inside the 16D [left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)] vector.
ARM_INDICES_14: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
LEFT_GRIPPER_INDEX: int = 7
RIGHT_GRIPPER_INDEX: int = 15


class SafetyViolationError(RuntimeError):
    """Raised when a hard safety guardrail trips and immediate trajectory stop is required."""


def quat_xyzw_to_rotmat(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convert a scalar-last quaternion ``[qx, qy, qz, qw]`` to a ``(3, 3)`` rotation matrix.

    Matches ``scipy.spatial.transform.Rotation.from_quat([qx, qy, qz, qw]).as_matrix()``
    without introducing a SciPy dependency.
    """
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"Expected finite 4D quaternion [qx, qy, qz, qw], got {quat_xyzw!r}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError(f"Degenerate near-zero quaternion norm: {norm}")
    x, y, z, w = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def extract_arm_14(state_or_action_16d: np.ndarray) -> np.ndarray:
    """Extract the 14 dual-arm joint angles from a 16D dual-arm + gripper vector."""
    arr = np.asarray(state_or_action_16d, dtype=np.float64).reshape(16)
    return arr[list(ARM_INDICES_14)].copy()


def assemble_16d(arm_14: np.ndarray, left_gripper_m: float, right_gripper_m: float) -> np.ndarray:
    """Reassemble ``[left_q(7), left_gripper(1), right_q(7), right_gripper(1)]`` as float32."""
    arm = np.asarray(arm_14, dtype=np.float32).reshape(14)
    out = np.empty(16, dtype=np.float32)
    out[0:7] = arm[0:7]
    out[LEFT_GRIPPER_INDEX] = float(left_gripper_m)
    out[8:15] = arm[7:14]
    out[RIGHT_GRIPPER_INDEX] = float(right_gripper_m)
    return out


@dataclass(frozen=True)
class SafetyFilterResult:
    """Outcome of one safety-guardrail evaluation tick."""

    arm_cmd_14: np.ndarray  # float32[14]
    left_gripper_m: float
    right_gripper_m: float
    send_left_gripper: bool
    send_right_gripper: bool
    phase: Literal["auto_approach", "closed_loop", "dry_run"]
    max_target_gap_rad: float
    max_cmd_delta_rad: float
    max_tracking_lead_rad: float
    hit_soft_limit: bool
    hit_velocity_limit: bool
    hit_tracking_lead_clamp: bool
    consecutive_lead_clamps: int


class GalbotSafetyGuard:
    """Tiered motion safety filter for 30 Hz Galbot G1 dual-arm closed-loop control.

    Enforces:
    1. Finiteness validation on both commanded targets and measured joint positions.
    2. URDF soft joint limits (inward margin on all 14 dual-arm joints) and gripper ``[0, 0.10] m`` bounds.
    3. Non-blocking per-tick Auto-approach on the initial convergence phase (avoids stalling the
       30 Hz loop and tripping ``RemoteInferenceEngine`` observation-age deadlines).
    4. Per-tick joint velocity / step clamping (``max_joint_delta_rad``).
    5. Tiered tracking-lead protection: soft clamp at ``soft_tracking_lead_rad``; hard
       ``SafetyViolationError`` on instantaneous lag ``> hard_tracking_lead_rad``, sustained
       tracking-lead saturation (``max_consecutive_tracking_clamps``), or excursion beyond
       ``max_excursion_rad``.
    6. Independent 2 mm deadband filtering for left and right gripper commands.
    """

    def __init__(
        self,
        config: GalbotOneGolfConfig,
        urdf_arm_limits: Sequence[tuple[float, float]] = DEFAULT_URDF_ARM_LIMITS,
    ) -> None:
        if len(urdf_arm_limits) != 14:
            raise ValueError(f"Expected 14 URDF arm joint limits, got {len(urdf_arm_limits)}")
        self.config = config
        margin = float(config.soft_limit_margin_rad)
        lower = np.array([lo + margin for lo, _ in urdf_arm_limits], dtype=np.float64)
        upper = np.array([hi - margin for _, hi in urdf_arm_limits], dtype=np.float64)
        if np.any(lower >= upper):
            raise ValueError(
                f"soft_limit_margin_rad={margin} collapses one or more URDF arm joint intervals"
            )
        self.soft_lower_14 = lower
        self.soft_upper_14 = upper
        self._auto_approach_step_rad = min(
            float(config.auto_approach_speed_rad_s) / float(config.control_fps),
            float(config.max_joint_delta_rad),
        )
        self.reset()

    def reset(self) -> None:
        """Reset all stateful reference anchors, auto-approach phase, and stall counters."""
        self._last_cmd_arm: np.ndarray | None = None
        self._initial_arm: np.ndarray | None = None
        self._last_sent_left_gripper: float | None = None
        self._last_sent_right_gripper: float | None = None
        self._phase: Literal["auto_approach", "closed_loop"] = (
            "auto_approach" if self.config.auto_approach_enabled else "closed_loop"
        )
        self._consecutive_lead_clamps: int = 0

    @property
    def last_cmd_arm(self) -> np.ndarray | None:
        return None if self._last_cmd_arm is None else self._last_cmd_arm.copy()

    @property
    def phase(self) -> Literal["auto_approach", "closed_loop"]:
        return self._phase

    def hold_target(self, measured_16d: np.ndarray) -> np.ndarray:
        """Return a safe 14D arm hold target (last committed target, or clamped measured pose)."""
        if self._last_cmd_arm is not None:
            return self._last_cmd_arm.astype(np.float32, copy=True)
        meas_arm = extract_arm_14(measured_16d)
        if not np.all(np.isfinite(meas_arm)):
            raise SafetyViolationError("Cannot compute hold target from non-finite measured arm positions")
        return np.clip(meas_arm, self.soft_lower_14, self.soft_upper_14).astype(np.float32)

    def evaluate(
        self,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        *,
        dry_run: bool = False,
    ) -> SafetyFilterResult:
        """Validate and filter a 16D target against the latest 16D measured state.

        Call :meth:`commit` after hardware dispatch succeeds so internal reference anchors only
        advance on accepted commands.
        """
        tgt = np.asarray(target_16d, dtype=np.float64).reshape(16)
        meas = np.asarray(measured_16d, dtype=np.float64).reshape(16)
        if not np.all(np.isfinite(tgt)):
            raise SafetyViolationError("Non-finite value in target 16D motor command")
        if not np.all(np.isfinite(meas)):
            raise SafetyViolationError("Non-finite value in measured 16D robot state")

        raw_arm = tgt[list(ARM_INDICES_14)]
        meas_arm = meas[list(ARM_INDICES_14)]

        # 1. Soft URDF limits & gripper bounds.
        clamped_arm_target = np.clip(raw_arm, self.soft_lower_14, self.soft_upper_14)
        hit_soft_limit = bool(np.any(np.abs(clamped_arm_target - raw_arm) > 1e-7))

        left_grip = float(np.clip(tgt[LEFT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m))
        right_grip = float(
            np.clip(tgt[RIGHT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m)
        )
        max_target_gap = float(np.max(np.abs(clamped_arm_target - meas_arm)))

        if dry_run:
            step_cap = (
                self._auto_approach_step_rad
                if self.config.auto_approach_enabled and max_target_gap > self.config.auto_approach_done_tol_rad
                else float(self.config.max_joint_delta_rad)
            )
            delta = clamped_arm_target - meas_arm
            clamped_delta = np.clip(delta, -step_cap, step_cap)
            hit_vel = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
            cand_arm = np.clip(meas_arm + clamped_delta, self.soft_lower_14, self.soft_upper_14)
            send_left = abs(left_grip - float(meas[LEFT_GRIPPER_INDEX])) >= self.config.gripper_deadband_m
            send_right = abs(right_grip - float(meas[RIGHT_GRIPPER_INDEX])) >= self.config.gripper_deadband_m
            return SafetyFilterResult(
                arm_cmd_14=cand_arm.astype(np.float32),
                left_gripper_m=left_grip,
                right_gripper_m=right_grip,
                send_left_gripper=send_left,
                send_right_gripper=send_right,
                phase="dry_run",
                max_target_gap_rad=max_target_gap,
                max_cmd_delta_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                max_tracking_lead_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                hit_soft_limit=hit_soft_limit,
                hit_velocity_limit=hit_vel,
                hit_tracking_lead_clamp=False,
                consecutive_lead_clamps=0,
            )

        # 2. Instantaneous hard tracking-lead check on previously committed command.
        if self._last_cmd_arm is not None:
            prev_lead = float(np.max(np.abs(self._last_cmd_arm - meas_arm)))
            if prev_lead > self.config.hard_tracking_lead_rad:
                raise SafetyViolationError(
                    f"Hard tracking-lead limit exceeded: |last_cmd - q_meas|={prev_lead:.4f} rad "
                    f"> {self.config.hard_tracking_lead_rad:.4f} rad"
                )
            ref_arm = self._last_cmd_arm
        else:
            ref_arm = np.clip(meas_arm, self.soft_lower_14, self.soft_upper_14)

        # 3. Determine Auto-approach vs closed-loop phase and per-tick step cap.
        phase = self._phase
        if not self.config.auto_approach_enabled:
            phase = "closed_loop"
        elif phase == "auto_approach":
            tol = float(self.config.auto_approach_done_tol_rad)
            if max_target_gap <= tol and float(np.max(np.abs(clamped_arm_target - ref_arm))) <= tol:
                phase = "closed_loop"

        step_cap = self._auto_approach_step_rad if phase == "auto_approach" else float(self.config.max_joint_delta_rad)

        # 4. Per-tick velocity / step clamping.
        delta = clamped_arm_target - ref_arm
        clamped_delta = np.clip(delta, -step_cap, step_cap)
        hit_velocity_limit = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
        arm_cmd = ref_arm + clamped_delta

        # 5. Tiered tracking-lead protection on candidate command.
        raw_lead_vec = arm_cmd - meas_arm
        raw_max_lead = float(np.max(np.abs(raw_lead_vec)))
        if raw_max_lead > self.config.hard_tracking_lead_rad:
            raise SafetyViolationError(
                f"Hard tracking-lead limit exceeded: |cmd - q_meas|={raw_max_lead:.4f} rad "
                f"> {self.config.hard_tracking_lead_rad:.4f} rad"
            )

        hit_tracking_lead_clamp = raw_max_lead > self.config.soft_tracking_lead_rad + 1e-6
        if hit_tracking_lead_clamp:
            soft_lead = float(self.config.soft_tracking_lead_rad)
            arm_cmd = meas_arm + np.clip(raw_lead_vec, -soft_lead, soft_lead)
            next_consecutive = self._consecutive_lead_clamps + 1
            if next_consecutive >= self.config.max_consecutive_tracking_clamps:
                raise SafetyViolationError(
                    f"Sustained tracking-lead saturation for {next_consecutive} consecutive ticks "
                    f"(soft limit {soft_lead:.3f} rad, raw lead {raw_max_lead:.3f} rad)"
                )
        else:
            next_consecutive = 0

        # Re-clamp to URDF soft limits after tracking-lead adjustment.
        arm_cmd_final = np.clip(arm_cmd, self.soft_lower_14, self.soft_upper_14)
        if np.any(np.abs(arm_cmd_final - arm_cmd) > 1e-7):
            hit_soft_limit = True
            arm_cmd = arm_cmd_final

        # 6. Maximum excursion check relative to initial arm pose.
        initial_arm = meas_arm if self._initial_arm is None else self._initial_arm
        if self.config.max_excursion_rad > 0.0:
            excursion = float(np.max(np.abs(arm_cmd - initial_arm)))
            if excursion > self.config.max_excursion_rad:
                raise SafetyViolationError(
                    f"Joint excursion {excursion:.4f} rad exceeds max_excursion_rad "
                    f"({self.config.max_excursion_rad:.4f} rad)"
                )

        # 7. Gripper deadband (2 mm default).
        send_left = (
            self._last_sent_left_gripper is None
            or abs(left_grip - self._last_sent_left_gripper) >= self.config.gripper_deadband_m
        )
        send_right = (
            self._last_sent_right_gripper is None
            or abs(right_grip - self._last_sent_right_gripper) >= self.config.gripper_deadband_m
        )

        return SafetyFilterResult(
            arm_cmd_14=arm_cmd.astype(np.float32),
            left_gripper_m=left_grip,
            right_gripper_m=right_grip,
            send_left_gripper=send_left,
            send_right_gripper=send_right,
            phase=phase,
            max_target_gap_rad=max_target_gap,
            max_cmd_delta_rad=float(np.max(np.abs(arm_cmd - ref_arm))),
            max_tracking_lead_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
            hit_soft_limit=hit_soft_limit,
            hit_velocity_limit=hit_velocity_limit,
            hit_tracking_lead_clamp=hit_tracking_lead_clamp,
            consecutive_lead_clamps=next_consecutive,
        )

    def commit(self, result: SafetyFilterResult, measured_16d: np.ndarray) -> None:
        """Advance stateful anchors after hardware command dispatch succeeds."""
        if result.phase == "dry_run":
            return
        if self._initial_arm is None:
            self._initial_arm = extract_arm_14(measured_16d)
        self._last_cmd_arm = result.arm_cmd_14.astype(np.float64, copy=True)
        self._phase = result.phase
        self._consecutive_lead_clamps = result.consecutive_lead_clamps
        if result.send_left_gripper:
            self._last_sent_left_gripper = result.left_gripper_m
        if result.send_right_gripper:
            self._last_sent_right_gripper = result.right_gripper_m
