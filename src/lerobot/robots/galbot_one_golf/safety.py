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
from dataclasses import dataclass, field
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


@dataclass
class _GripperSideStallState:
    """Mutable per-gripper state for stall-hold detection and quiet throttling."""

    active: bool = False
    hist: list[tuple[float, bool]] = field(default_factory=list)
    hold_target_m: float | None = None
    floor_m: float | None = None
    high_effort_ticks: int = 0
    quiet_ticks: int = 0

    def copy(self) -> _GripperSideStallState:
        return _GripperSideStallState(
            active=self.active,
            hist=list(self.hist),
            hold_target_m=self.hold_target_m,
            floor_m=self.floor_m,
            high_effort_ticks=self.high_effort_ticks,
            quiet_ticks=self.quiet_ticks,
        )


@dataclass(frozen=True)
class GripperCommandPlan:
    """Planned single-gripper command for one control tick."""

    width_m: float
    velocity_mps: float
    effort: float
    should_send: bool
    stall_hold_active: bool = False
    quiet_skipped: bool = False


class GripperStallHoldGuard:
    """Transactional stall-hold filter for ``set_joint_commands`` streaming gripper control.

    Mirrors ``deploy/local/run_g1_loop_traj.py:send_grip_joint``:
    - When a deep close target (``target <= meas - gap``) persists for ``window`` ticks while the
      measured width plateaus within ``plateau_m``, locks the target at ``meas - margin_m`` with
      reduced effort and velocity so the gripper keeps holding the parcel without overcurrenting.
    - If measured gripper effort stays above ``relax_effort`` for 6 consecutive ticks while held,
      micro-relaxes outward by ``relax_m`` per step (capped at the entry ``floor_m``).
    - After ``quiet_ticks`` hold commands, skips redundant packets until relaxation or release.
    - Immediately exits hold as soon as ``target >= meas + exit_m`` (release intent).
    """

    def __init__(self, config: GalbotOneGolfConfig) -> None:
        self.config = config
        self._states: dict[str, _GripperSideStallState] = {}
        self.reset()

    def reset(self) -> None:
        self._states = {
            "left": _GripperSideStallState(),
            "right": _GripperSideStallState(),
        }

    def evaluate_side(
        self,
        side: Literal["left", "right"],
        target_m: float,
        measured_m: float,
        effort_meas: float = 0.0,
    ) -> tuple[GripperCommandPlan, _GripperSideStallState]:
        """Compute the next gripper command and candidate state without mutating internal state."""
        cfg = self.config
        st = self._states[side].copy()
        w = float(np.clip(target_m, cfg.gripper_min_m, cfg.gripper_max_m))
        phys = float(measured_m)
        eff_val = float(effort_meas) if np.isfinite(effort_meas) else 0.0

        if not cfg.gripper_hold_on_stall:
            plan = GripperCommandPlan(
                width_m=w,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort),
                should_send=True,
                stall_hold_active=False,
                quiet_skipped=False,
            )
            return plan, st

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
                st.floor_m = None
                st.high_effort_ticks = 0
                st.quiet_ticks = 0
        elif plateau and deep_all and phys <= cfg.gripper_hold_max_entry_m:
            st.active = True
            st.hold_target_m = max(cfg.gripper_min_m, phys - cfg.gripper_hold_margin_m)
            st.floor_m = phys
            st.high_effort_ticks = 0
            st.quiet_ticks = 0

        if st.active:
            assert st.hold_target_m is not None
            if cfg.gripper_hold_relax_m > 0.0 and st.floor_m is not None:
                if eff_val >= cfg.gripper_hold_relax_effort:
                    st.high_effort_ticks += 1
                else:
                    st.high_effort_ticks = 0
                if st.high_effort_ticks >= 6 and st.hold_target_m < st.floor_m - 1e-6:
                    st.hold_target_m = min(st.floor_m, st.hold_target_m + cfg.gripper_hold_relax_m)
                    st.high_effort_ticks = 0
                    st.quiet_ticks = 0

            w_sent = float(st.hold_target_m)
            eff_sent = float(cfg.gripper_hold_effort) if cfg.gripper_hold_effort > 0.0 else float(
                cfg.gripper_joint_effort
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
            plan = GripperCommandPlan(
                width_m=w_sent,
                velocity_mps=vel_sent,
                effort=eff_sent,
                should_send=not quiet_skipped,
                stall_hold_active=True,
                quiet_skipped=quiet_skipped,
            )
            return plan, st

        plan = GripperCommandPlan(
            width_m=w,
            velocity_mps=float(cfg.gripper_velocity_mps),
            effort=float(cfg.gripper_joint_effort),
            should_send=True,
            stall_hold_active=False,
            quiet_skipped=False,
        )
        return plan, st

    def commit_side(self, side: Literal["left", "right"], next_state: _GripperSideStallState) -> None:
        self._states[side] = next_state


@dataclass(frozen=True)
class SafetyFilterResult:
    """Outcome of one safety-guardrail evaluation tick."""

    arm_cmd_14: np.ndarray  # float32[14]
    left_gripper_m: float
    right_gripper_m: float
    send_left_gripper: bool
    send_right_gripper: bool
    phase: Literal["auto_approach", "closed_loop", "anchor_hold", "dry_run"]
    max_target_gap_rad: float
    max_cmd_delta_rad: float
    max_tracking_lead_rad: float
    hit_soft_limit: bool
    hit_velocity_limit: bool
    hit_tracking_lead_clamp: bool
    consecutive_lead_clamps: int
    left_force_norm_n: float = 0.0
    right_force_norm_n: float = 0.0
    hit_soft_force_limit: bool = False
    consecutive_force_violations: int = 0
    hit_anchor_hold: bool = False
    consecutive_anchor_inactive: int = 0
    left_gripper_plan: GripperCommandPlan | None = None
    right_gripper_plan: GripperCommandPlan | None = None
    _pending_left_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)
    _pending_right_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)


class GalbotSafetyGuard:
    """Tiered motion, force, gripper, and anchor safety filter for 30 Hz Galbot G1 control.

    Enforces:
    1. Finiteness validation on both commanded targets and measured joint positions.
    2. URDF soft joint limits (inward margin on all 14 dual-arm joints) and gripper ``[0, 0.10] m`` bounds.
    3. Tiered compensated wrist-force overload protection:
       - Per-arm soft velocity dampening above ``soft_force_limit_n``;
       - Hard ``SafetyViolationError`` on sustained force above ``sustained_force_limit_n`` for
         ``max_consecutive_force_violations`` ticks, or instantaneous force above ``hard_force_limit_n``.
    4. Visual-anchor empty-table Hold gate: freezes arms after ``anchor_inactive_hold_ticks``
       consecutive inactive ticks and smoothly re-engages via auto-approach when active resumes.
    5. Non-blocking per-tick Auto-approach on the initial convergence phase.
    6. Per-tick joint velocity / step clamping (``max_joint_delta_rad``).
    7. Tiered tracking-lead protection and maximum excursion bounds.
    8. Dual-mode gripper planning: ``set_joint_commands`` streaming + stall-hold protection
       (default ``gripper_control_mode='joint'``) or legacy ``set_gripper_command`` 2 mm deadband.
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
        self._gripper_stall_guard = GripperStallHoldGuard(config)
        self.reset()

    def reset(self) -> None:
        """Reset all stateful reference anchors, phases, force/anchor counters, and stall-hold state."""
        self._last_cmd_arm: np.ndarray | None = None
        self._initial_arm: np.ndarray | None = None
        self._last_sent_left_gripper: float | None = None
        self._last_sent_right_gripper: float | None = None
        self._phase: Literal["auto_approach", "closed_loop", "anchor_hold"] = (
            "auto_approach" if self.config.auto_approach_enabled else "closed_loop"
        )
        self._consecutive_lead_clamps: int = 0
        self._consecutive_force_violations: int = 0
        self._consecutive_anchor_inactive: int = 0
        self._gripper_stall_guard.reset()

    @property
    def last_cmd_arm(self) -> np.ndarray | None:
        return None if self._last_cmd_arm is None else self._last_cmd_arm.copy()

    @property
    def phase(self) -> Literal["auto_approach", "closed_loop", "anchor_hold"]:
        return self._phase

    def hold_target(self, measured_16d: np.ndarray) -> np.ndarray:
        """Return a safe 14D arm hold target (last committed target, or clamped measured pose)."""
        if self._last_cmd_arm is not None:
            return self._last_cmd_arm.astype(np.float32, copy=True)
        meas_arm = extract_arm_14(measured_16d)
        if not np.all(np.isfinite(meas_arm)):
            raise SafetyViolationError("Cannot compute hold target from non-finite measured arm positions")
        return np.clip(meas_arm, self.soft_lower_14, self.soft_upper_14).astype(np.float32)

    def _plan_grippers(
        self,
        left_grip_m: float,
        right_grip_m: float,
        measured_16d: np.ndarray,
        gripper_efforts_lr: tuple[float, float] | None,
        *,
        dry_run: bool,
        hold_freeze: bool,
    ) -> tuple[
        float,
        float,
        bool,
        bool,
        GripperCommandPlan,
        GripperCommandPlan,
        _GripperSideStallState | None,
        _GripperSideStallState | None,
    ]:
        cfg = self.config
        eff_l, eff_r = (0.0, 0.0) if gripper_efforts_lr is None else gripper_efforts_lr

        if hold_freeze:
            hold_l = (
                float(self._last_sent_left_gripper)
                if self._last_sent_left_gripper is not None
                else float(np.clip(measured_16d[LEFT_GRIPPER_INDEX], cfg.gripper_min_m, cfg.gripper_max_m))
            )
            hold_r = (
                float(self._last_sent_right_gripper)
                if self._last_sent_right_gripper is not None
                else float(np.clip(measured_16d[RIGHT_GRIPPER_INDEX], cfg.gripper_min_m, cfg.gripper_max_m))
            )
            plan_l = GripperCommandPlan(
                width_m=hold_l,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort if cfg.gripper_control_mode == "joint" else cfg.gripper_effort_n),
                should_send=False,
            )
            plan_r = GripperCommandPlan(
                width_m=hold_r,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort if cfg.gripper_control_mode == "joint" else cfg.gripper_effort_n),
                should_send=False,
            )
            return hold_l, hold_r, False, False, plan_l, plan_r, None, None

        if cfg.gripper_control_mode == "joint":
            plan_l, st_l = self._gripper_stall_guard.evaluate_side(
                "left", left_grip_m, float(measured_16d[LEFT_GRIPPER_INDEX]), eff_l
            )
            plan_r, st_r = self._gripper_stall_guard.evaluate_side(
                "right", right_grip_m, float(measured_16d[RIGHT_GRIPPER_INDEX]), eff_r
            )
            return (
                plan_l.width_m,
                plan_r.width_m,
                plan_l.should_send,
                plan_r.should_send,
                plan_l,
                plan_r,
                st_l,
                st_r,
            )

        # Legacy "command" mode with 2 mm deadband.
        if dry_run:
            send_left = abs(left_grip_m - float(measured_16d[LEFT_GRIPPER_INDEX])) >= cfg.gripper_deadband_m
            send_right = abs(right_grip_m - float(measured_16d[RIGHT_GRIPPER_INDEX])) >= cfg.gripper_deadband_m
        else:
            send_left = (
                self._last_sent_left_gripper is None
                or abs(left_grip_m - self._last_sent_left_gripper) >= cfg.gripper_deadband_m
            )
            send_right = (
                self._last_sent_right_gripper is None
                or abs(right_grip_m - self._last_sent_right_gripper) >= cfg.gripper_deadband_m
            )
        plan_l = GripperCommandPlan(
            width_m=left_grip_m,
            velocity_mps=float(cfg.gripper_velocity_mps),
            effort=float(cfg.gripper_effort_n),
            should_send=send_left,
        )
        plan_r = GripperCommandPlan(
            width_m=right_grip_m,
            velocity_mps=float(cfg.gripper_velocity_mps),
            effort=float(cfg.gripper_effort_n),
            should_send=send_right,
        )
        return left_grip_m, right_grip_m, send_left, send_right, plan_l, plan_r, None, None

    def evaluate(
        self,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        *,
        dry_run: bool = False,
        wrist_force_norm_lr: tuple[float, float] | None = None,
        anchor_active: bool | None = None,
        gripper_efforts_lr: tuple[float, float] | None = None,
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

        left_f = 0.0
        right_f = 0.0
        if wrist_force_norm_lr is not None:
            left_f = float(wrist_force_norm_lr[0])
            right_f = float(wrist_force_norm_lr[1])
            if not (np.isfinite(left_f) and np.isfinite(right_f)):
                raise SafetyViolationError(
                    f"Non-finite compensated wrist force magnitude: left={left_f}, right={right_f}"
                )
        max_f = max(left_f, right_f)

        # 1. Soft URDF limits & gripper bounds.
        clamped_arm_target = np.clip(raw_arm, self.soft_lower_14, self.soft_upper_14)
        hit_soft_limit = bool(np.any(np.abs(clamped_arm_target - raw_arm) > 1e-7))

        raw_left_grip = float(np.clip(tgt[LEFT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m))
        raw_right_grip = float(
            np.clip(tgt[RIGHT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m)
        )
        max_target_gap = float(np.max(np.abs(clamped_arm_target - meas_arm)))

        # Per-arm soft force check (flags active in both dry-run and live mode).
        left_soft_force = self.config.soft_force_limit_n > 0.0 and left_f > self.config.soft_force_limit_n
        right_soft_force = self.config.soft_force_limit_n > 0.0 and right_f > self.config.soft_force_limit_n
        hit_soft_force_limit = bool(left_soft_force or right_soft_force)

        # Anchor-inactive counter.
        if anchor_active is False:
            next_anchor_inactive = self._consecutive_anchor_inactive + 1
        elif anchor_active is True:
            next_anchor_inactive = 0
        else:
            next_anchor_inactive = self._consecutive_anchor_inactive
        hit_anchor_hold = bool(
            self.config.anchor_inactive_hold_enabled
            and next_anchor_inactive >= self.config.anchor_inactive_hold_ticks
        )

        if dry_run:
            base_cap = (
                self._auto_approach_step_rad
                if self.config.auto_approach_enabled and max_target_gap > self.config.auto_approach_done_tol_rad
                else float(self.config.max_joint_delta_rad)
            )
            step_caps = np.full(14, base_cap, dtype=np.float64)
            if left_soft_force:
                step_caps[0:7] *= self.config.force_soft_step_scale
            if right_soft_force:
                step_caps[7:14] *= self.config.force_soft_step_scale
            delta = clamped_arm_target - meas_arm
            clamped_delta = np.clip(delta, -step_caps, step_caps)
            hit_vel = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
            cand_arm = np.clip(meas_arm + clamped_delta, self.soft_lower_14, self.soft_upper_14)
            lg, rg, send_l, send_r, plan_l, plan_r, _, _ = self._plan_grippers(
                raw_left_grip,
                raw_right_grip,
                meas,
                gripper_efforts_lr,
                dry_run=True,
                hold_freeze=False,
            )
            return SafetyFilterResult(
                arm_cmd_14=cand_arm.astype(np.float32),
                left_gripper_m=lg,
                right_gripper_m=rg,
                send_left_gripper=send_l,
                send_right_gripper=send_r,
                phase="dry_run",
                max_target_gap_rad=max_target_gap,
                max_cmd_delta_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                max_tracking_lead_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                hit_soft_limit=hit_soft_limit,
                hit_velocity_limit=hit_vel,
                hit_tracking_lead_clamp=False,
                consecutive_lead_clamps=0,
                left_force_norm_n=left_f,
                right_force_norm_n=right_f,
                hit_soft_force_limit=hit_soft_force_limit,
                consecutive_force_violations=0,
                hit_anchor_hold=hit_anchor_hold,
                consecutive_anchor_inactive=next_anchor_inactive,
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
            )

        # 2. Hard & sustained compensated wrist-force overload protection (runs even during anchor_hold).
        if self.config.hard_force_limit_n > 0.0 and max_f > self.config.hard_force_limit_n:
            raise SafetyViolationError(
                f"Hard wrist-force limit exceeded: L={left_f:.1f}N R={right_f:.1f}N "
                f"> {self.config.hard_force_limit_n:.1f}N"
            )
        if self.config.sustained_force_limit_n > 0.0 and max_f > self.config.sustained_force_limit_n:
            next_force_violations = self._consecutive_force_violations + 1
            if next_force_violations >= self.config.max_consecutive_force_violations:
                raise SafetyViolationError(
                    f"Sustained wrist-force overload for {next_force_violations} consecutive ticks: "
                    f"L={left_f:.1f}N R={right_f:.1f}N > {self.config.sustained_force_limit_n:.1f}N"
                )
        else:
            next_force_violations = 0

        # 3. Instantaneous hard tracking-lead check on previously committed command.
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

        # 4. Anchor-inactive Hold gate: freeze arms safely in place when table is empty.
        if hit_anchor_hold:
            arm_cmd = np.clip(ref_arm, self.soft_lower_14, self.soft_upper_14)
            lg, rg, send_l, send_r, plan_l, plan_r, st_l, st_r = self._plan_grippers(
                raw_left_grip,
                raw_right_grip,
                meas,
                gripper_efforts_lr,
                dry_run=False,
                hold_freeze=True,
            )
            return SafetyFilterResult(
                arm_cmd_14=arm_cmd.astype(np.float32),
                left_gripper_m=lg,
                right_gripper_m=rg,
                send_left_gripper=send_l,
                send_right_gripper=send_r,
                phase="anchor_hold",
                max_target_gap_rad=max_target_gap,
                max_cmd_delta_rad=0.0,
                max_tracking_lead_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
                hit_soft_limit=hit_soft_limit,
                hit_velocity_limit=False,
                hit_tracking_lead_clamp=False,
                consecutive_lead_clamps=0,
                left_force_norm_n=left_f,
                right_force_norm_n=right_f,
                hit_soft_force_limit=hit_soft_force_limit,
                consecutive_force_violations=next_force_violations,
                hit_anchor_hold=True,
                consecutive_anchor_inactive=next_anchor_inactive,
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
                _pending_left_stall=st_l,
                _pending_right_stall=st_r,
            )

        # 5. Determine Auto-approach vs closed-loop phase and per-arm step caps.
        phase: Literal["auto_approach", "closed_loop"]
        if not self.config.auto_approach_enabled:
            phase = "closed_loop"
        elif self._phase == "anchor_hold":
            # Smoothly re-engage through auto-approach after exiting empty-table hold.
            phase = "auto_approach"
        else:
            phase = self._phase

        if phase == "auto_approach":
            tol = float(self.config.auto_approach_done_tol_rad)
            if max_target_gap <= tol and float(np.max(np.abs(clamped_arm_target - ref_arm))) <= tol:
                phase = "closed_loop"

        base_step_cap = (
            self._auto_approach_step_rad if phase == "auto_approach" else float(self.config.max_joint_delta_rad)
        )
        step_caps = np.full(14, base_step_cap, dtype=np.float64)
        if left_soft_force:
            step_caps[0:7] *= self.config.force_soft_step_scale
        if right_soft_force:
            step_caps[7:14] *= self.config.force_soft_step_scale

        # 6. Per-tick velocity / step clamping (with per-arm force dampening).
        delta = clamped_arm_target - ref_arm
        clamped_delta = np.clip(delta, -step_caps, step_caps)
        hit_velocity_limit = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
        arm_cmd = ref_arm + clamped_delta

        # 7. Tiered tracking-lead protection on candidate command.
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

        # 8. Maximum excursion check relative to initial arm pose.
        initial_arm = meas_arm if self._initial_arm is None else self._initial_arm
        if self.config.max_excursion_rad > 0.0:
            excursion = float(np.max(np.abs(arm_cmd - initial_arm)))
            if excursion > self.config.max_excursion_rad:
                raise SafetyViolationError(
                    f"Joint excursion {excursion:.4f} rad exceeds max_excursion_rad "
                    f"({self.config.max_excursion_rad:.4f} rad)"
                )

        # 9. Gripper planning (streaming joint mode with stall-hold, or legacy command deadband).
        lg, rg, send_l, send_r, plan_l, plan_r, st_l, st_r = self._plan_grippers(
            raw_left_grip,
            raw_right_grip,
            meas,
            gripper_efforts_lr,
            dry_run=False,
            hold_freeze=False,
        )

        return SafetyFilterResult(
            arm_cmd_14=arm_cmd.astype(np.float32),
            left_gripper_m=lg,
            right_gripper_m=rg,
            send_left_gripper=send_l,
            send_right_gripper=send_r,
            phase=phase,
            max_target_gap_rad=max_target_gap,
            max_cmd_delta_rad=float(np.max(np.abs(arm_cmd - ref_arm))),
            max_tracking_lead_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
            hit_soft_limit=hit_soft_limit,
            hit_velocity_limit=hit_velocity_limit,
            hit_tracking_lead_clamp=hit_tracking_lead_clamp,
            consecutive_lead_clamps=next_consecutive,
            left_force_norm_n=left_f,
            right_force_norm_n=right_f,
            hit_soft_force_limit=hit_soft_force_limit,
            consecutive_force_violations=next_force_violations,
            hit_anchor_hold=False,
            consecutive_anchor_inactive=next_anchor_inactive,
            left_gripper_plan=plan_l,
            right_gripper_plan=plan_r,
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
        self._consecutive_force_violations = result.consecutive_force_violations
        self._consecutive_anchor_inactive = result.consecutive_anchor_inactive
        if result.send_left_gripper:
            self._last_sent_left_gripper = result.left_gripper_m
        if result.send_right_gripper:
            self._last_sent_right_gripper = result.right_gripper_m
        if result._pending_left_stall is not None:
            self._gripper_stall_guard.commit_side("left", result._pending_left_stall)
        if result._pending_right_stall is not None:
            self._gripper_stall_guard.commit_side("right", result._pending_right_stall)
