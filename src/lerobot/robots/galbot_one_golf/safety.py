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

"""Lean motion, gripper, raw-force, and chassis safety guardrails for Galbot G1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .config_galbot_one_golf import DEFAULT_URDF_ARM_LIMITS, GalbotOneGolfConfig

# Indices inside the 16D [left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)] / 17D (+chassis_wz).
ARM_INDICES_14: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
LEFT_GRIPPER_INDEX: int = 7
RIGHT_GRIPPER_INDEX: int = 15
CHASSIS_WZ_INDEX: int = 16


class SafetyViolationError(RuntimeError):
    """Raised when a hard safety guardrail trips and immediate trajectory/base stop is required."""


def extract_arm_14(vec_16_or_17: np.ndarray) -> np.ndarray:
    """Extract the 14 dual-arm joint angles from a 16D state or 17D action vector."""
    arr = np.asarray(vec_16_or_17, dtype=np.float64).reshape(-1)
    if arr.size < 16:
        raise ValueError(f"Expected >= 16D vector, got shape {arr.shape}")
    return arr[list(ARM_INDICES_14)].copy()


def assemble_17d(
    arm_14: np.ndarray, left_gripper_m: float, right_gripper_m: float, chassis_wz: float
) -> np.ndarray:
    """Reassemble ``[left_q(7), left_gripper(1), right_q(7), right_gripper(1), chassis_wz(1)]``."""
    arm = np.asarray(arm_14, dtype=np.float32).reshape(14)
    out = np.empty(17, dtype=np.float32)
    out[0:7] = arm[0:7]
    out[LEFT_GRIPPER_INDEX] = float(left_gripper_m)
    out[8:15] = arm[7:14]
    out[RIGHT_GRIPPER_INDEX] = float(right_gripper_m)
    out[CHASSIS_WZ_INDEX] = float(chassis_wz)
    return out


@dataclass
class _GripperSideStallState:
    active: bool = False
    hist: list[tuple[float, bool]] = field(default_factory=list)
    hold_target_m: float | None = None
    quiet_ticks: int = 0

    def copy(self) -> _GripperSideStallState:
        return _GripperSideStallState(
            active=self.active,
            hist=list(self.hist),
            hold_target_m=self.hold_target_m,
            quiet_ticks=self.quiet_ticks,
        )


@dataclass(frozen=True)
class GripperCommandPlan:
    """Planned single-gripper streaming command for one control tick."""

    width_m: float
    velocity_mps: float
    effort: float
    should_send: bool
    stall_hold_active: bool = False
    quiet_skipped: bool = False


class GripperStallHoldGuard:
    """Transactional stall-hold filter for ``set_joint_commands`` streaming gripper control.

    Engages only when pinching below ``gripper_hold_max_entry_m`` (prevents false lockup near
    full-open 98-100 mm) and caps the exit threshold below ``gripper_max_m`` so full-open always
    releases immediately.
    """

    def __init__(self, config: GalbotOneGolfConfig) -> None:
        self.config = config
        self._states: dict[str, _GripperSideStallState] = {}
        self.reset()

    def reset(self) -> None:
        self._states = {"left": _GripperSideStallState(), "right": _GripperSideStallState()}

    def evaluate_side(
        self,
        side: Literal["left", "right"],
        target_m: float,
        measured_m: float,
    ) -> tuple[GripperCommandPlan, _GripperSideStallState]:
        cfg = self.config
        st = self._states[side].copy()
        w = float(np.clip(target_m, cfg.gripper_min_m, cfg.gripper_max_m))
        phys = float(measured_m)

        if not cfg.gripper_hold_on_stall:
            return (
                GripperCommandPlan(
                    width_m=w,
                    velocity_mps=float(cfg.gripper_velocity_mps),
                    effort=float(cfg.gripper_joint_effort),
                    should_send=True,
                ),
                st,
            )

        window = max(2, int(cfg.gripper_hold_window))
        st.hist.append((phys, w <= phys - cfg.gripper_hold_gap_m))
        if len(st.hist) > window:
            del st.hist[:-window]

        plateau = (
            len(st.hist) >= window
            and (max(p for p, _ in st.hist) - min(p for p, _ in st.hist)) <= cfg.gripper_hold_plateau_m
        )
        deep_all = all(is_deep for _, is_deep in st.hist)

        if st.active:
            max_exit_m = max(cfg.gripper_min_m, cfg.gripper_max_m - min(cfg.gripper_hold_exit_m, 0.002))
            exit_thresh_m = min(max_exit_m, phys + cfg.gripper_hold_exit_m)
            if w >= exit_thresh_m:
                st.active = False
                st.hist.clear()
                st.hold_target_m = None
                st.quiet_ticks = 0
        elif plateau and deep_all and phys <= cfg.gripper_hold_max_entry_m:
            st.active = True
            st.hold_target_m = max(cfg.gripper_min_m, phys - cfg.gripper_hold_margin_m)
            st.quiet_ticks = 0

        if st.active:
            assert st.hold_target_m is not None
            eff_sent = (
                float(cfg.gripper_hold_effort)
                if cfg.gripper_hold_effort > 0.0
                else float(cfg.gripper_joint_effort)
            )
            vel_sent = (
                min(float(cfg.gripper_hold_velocity_mps), float(cfg.gripper_velocity_mps))
                if cfg.gripper_hold_velocity_mps > 0.0
                else float(cfg.gripper_velocity_mps)
            )
            quiet_skipped = False
            if cfg.gripper_hold_quiet_ticks > 0:
                if st.quiet_ticks >= cfg.gripper_hold_quiet_ticks:
                    quiet_skipped = True
                else:
                    st.quiet_ticks += 1
            return (
                GripperCommandPlan(
                    width_m=float(st.hold_target_m),
                    velocity_mps=vel_sent,
                    effort=eff_sent,
                    should_send=not quiet_skipped,
                    stall_hold_active=True,
                    quiet_skipped=quiet_skipped,
                ),
                st,
            )

        return (
            GripperCommandPlan(
                width_m=w,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort),
                should_send=True,
            ),
            st,
        )

    def commit_side(self, side: Literal["left", "right"], next_state: _GripperSideStallState) -> None:
        self._states[side] = next_state


@dataclass(frozen=True)
class SafetyFilterResult:
    """Outcome of one 30 Hz safety-guardrail evaluation tick for 17D actions."""

    arm_cmd_14: np.ndarray  # float32[14]
    left_gripper_plan: GripperCommandPlan
    right_gripper_plan: GripperCommandPlan
    chassis_wz: float
    phase: Literal["auto_approach", "closed_loop", "dry_run"]
    max_target_gap_rad: float
    max_cmd_delta_rad: float
    max_tracking_lead_rad: float
    hit_soft_limit: bool
    hit_velocity_limit: bool
    hit_tracking_lead_clamp: bool
    hit_chassis_limit: bool
    consecutive_lead_clamps: int
    raw_force_norm_lr_n: tuple[float, float] = (0.0, 0.0)
    _pending_left_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)
    _pending_right_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)

    @property
    def left_gripper_m(self) -> float:
        return self.left_gripper_plan.width_m

    @property
    def right_gripper_m(self) -> float:
        return self.right_gripper_plan.width_m


class GalbotSafetyGuard:
    """Core safety filter for 30 Hz Galbot G1 17D (dual-arm + grippers + chassis yaw) control."""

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
            raise ValueError(f"soft_limit_margin_rad={margin} collapses URDF joint limits")
        self.soft_lower_14 = lower
        self.soft_upper_14 = upper
        self._auto_approach_step_rad = min(
            float(config.auto_approach_speed_rad_s) / float(config.control_fps),
            float(config.max_joint_delta_rad),
        )
        self._gripper_stall_guard = GripperStallHoldGuard(config)
        self.reset()

    def reset(self) -> None:
        self._last_cmd_arm: np.ndarray | None = None
        self._initial_arm: np.ndarray | None = None
        self._phase: Literal["auto_approach", "closed_loop"] = (
            "auto_approach" if self.config.auto_approach_enabled else "closed_loop"
        )
        self._consecutive_lead_clamps: int = 0
        self._gripper_stall_guard.reset()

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

    def _filter_chassis_wz(self, raw_wz: float, *, freeze: bool) -> tuple[float, bool]:
        cfg = self.config
        if freeze or not cfg.enable_chassis or cfg.chassis_max_angular_vel_z <= 0.0:
            return 0.0, False
        max_wz = float(cfg.chassis_max_angular_vel_z)
        clipped = float(np.clip(raw_wz, -max_wz, max_wz))
        hit_limit = abs(clipped - raw_wz) > 1e-6
        if abs(clipped) < float(cfg.chassis_deadzone_rad_s):
            return 0.0, hit_limit
        return clipped, hit_limit

    def evaluate(
        self,
        target_17d: np.ndarray,
        measured_16d: np.ndarray,
        *,
        dry_run: bool = False,
        raw_force_norm_lr: tuple[float, float] = (0.0, 0.0),
    ) -> SafetyFilterResult:
        """Validate and filter a 17D action against the latest 16D measured state & raw wrist force."""
        tgt = np.asarray(target_17d, dtype=np.float64).reshape(17)
        meas = np.asarray(measured_16d, dtype=np.float64).reshape(16)
        if not np.all(np.isfinite(tgt)):
            raise SafetyViolationError("Non-finite value in target 17D action")
        if not np.all(np.isfinite(meas)):
            raise SafetyViolationError("Non-finite value in measured 16D robot state")

        left_f, right_f = float(raw_force_norm_lr[0]), float(raw_force_norm_lr[1])
        if not (np.isfinite(left_f) and np.isfinite(right_f)):
            raise SafetyViolationError(f"Non-finite raw wrist force magnitude: L={left_f}, R={right_f}")

        raw_arm = tgt[list(ARM_INDICES_14)]
        meas_arm = meas[list(ARM_INDICES_14)]
        raw_wz = float(tgt[CHASSIS_WZ_INDEX])

        # 1. Soft URDF arm limits & native-meter gripper bounds.
        clamped_arm_target = np.clip(raw_arm, self.soft_lower_14, self.soft_upper_14)
        hit_soft_limit = bool(np.any(np.abs(clamped_arm_target - raw_arm) > 1e-7))
        raw_left_grip = float(np.clip(tgt[LEFT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m))
        raw_right_grip = float(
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
            plan_l, _ = self._gripper_stall_guard.evaluate_side("left", raw_left_grip, float(meas[LEFT_GRIPPER_INDEX]))
            plan_r, _ = self._gripper_stall_guard.evaluate_side(
                "right", raw_right_grip, float(meas[RIGHT_GRIPPER_INDEX])
            )
            wz_cmd, hit_wz = self._filter_chassis_wz(raw_wz, freeze=False)
            return SafetyFilterResult(
                arm_cmd_14=cand_arm.astype(np.float32),
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
                chassis_wz=wz_cmd,
                phase="dry_run",
                max_target_gap_rad=max_target_gap,
                max_cmd_delta_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                max_tracking_lead_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                hit_soft_limit=hit_soft_limit,
                hit_velocity_limit=hit_vel,
                hit_tracking_lead_clamp=False,
                hit_chassis_limit=hit_wz,
                consecutive_lead_clamps=0,
                raw_force_norm_lr_n=(left_f, right_f),
            )

        # 2. Calibration-free raw wrist force hard-stop.
        if self.config.hard_raw_force_limit_n > 0.0 and max(left_f, right_f) > self.config.hard_raw_force_limit_n:
            raise SafetyViolationError(
                f"Hard raw wrist-force limit exceeded: L={left_f:.1f}N R={right_f:.1f}N "
                f"> {self.config.hard_raw_force_limit_n:.1f}N"
            )

        # 3. Hard tracking-lead check on previously committed arm command.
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

        # 4. Auto-approach vs closed-loop phase & per-tick velocity clamping.
        phase: Literal["auto_approach", "closed_loop"] = (
            self._phase if self.config.auto_approach_enabled else "closed_loop"
        )
        if phase == "auto_approach":
            tol = float(self.config.auto_approach_done_tol_rad)
            if max_target_gap <= tol and float(np.max(np.abs(clamped_arm_target - ref_arm))) <= tol:
                phase = "closed_loop"

        step_cap = (
            self._auto_approach_step_rad if phase == "auto_approach" else float(self.config.max_joint_delta_rad)
        )
        delta = clamped_arm_target - ref_arm
        clamped_delta = np.clip(delta, -step_cap, step_cap)
        hit_velocity_limit = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
        arm_cmd = ref_arm + clamped_delta

        # 5. Tiered tracking-lead clamp & excursion guard.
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

        arm_cmd_final = np.clip(arm_cmd, self.soft_lower_14, self.soft_upper_14)
        if np.any(np.abs(arm_cmd_final - arm_cmd) > 1e-7):
            hit_soft_limit = True
            arm_cmd = arm_cmd_final

        initial_arm = meas_arm if self._initial_arm is None else self._initial_arm
        if self.config.max_excursion_rad > 0.0:
            excursion = float(np.max(np.abs(arm_cmd - initial_arm)))
            if excursion > self.config.max_excursion_rad:
                raise SafetyViolationError(
                    f"Joint excursion {excursion:.4f} rad exceeds max_excursion_rad "
                    f"({self.config.max_excursion_rad:.4f} rad)"
                )

        # 6. Streaming gripper planning & chassis velocity guard (chassis frozen during auto_approach).
        plan_l, st_l = self._gripper_stall_guard.evaluate_side(
            "left", raw_left_grip, float(meas[LEFT_GRIPPER_INDEX])
        )
        plan_r, st_r = self._gripper_stall_guard.evaluate_side(
            "right", raw_right_grip, float(meas[RIGHT_GRIPPER_INDEX])
        )
        wz_cmd, hit_wz = self._filter_chassis_wz(raw_wz, freeze=(phase == "auto_approach"))

        return SafetyFilterResult(
            arm_cmd_14=arm_cmd.astype(np.float32),
            left_gripper_plan=plan_l,
            right_gripper_plan=plan_r,
            chassis_wz=wz_cmd,
            phase=phase,
            max_target_gap_rad=max_target_gap,
            max_cmd_delta_rad=float(np.max(np.abs(arm_cmd - ref_arm))),
            max_tracking_lead_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
            hit_soft_limit=hit_soft_limit,
            hit_velocity_limit=hit_velocity_limit,
            hit_tracking_lead_clamp=hit_tracking_lead_clamp,
            hit_chassis_limit=hit_wz,
            consecutive_lead_clamps=next_consecutive,
            raw_force_norm_lr_n=(left_f, right_f),
            _pending_left_stall=st_l,
            _pending_right_stall=st_r,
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
        if result._pending_left_stall is not None:
            self._gripper_stall_guard.commit_side("left", result._pending_left_stall)
        if result._pending_right_stall is not None:
            self._gripper_stall_guard.commit_side("right", result._pending_right_stall)
