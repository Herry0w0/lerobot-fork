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
"""Lightweight physical-space offline evaluation for chunked action policies.

Runs full denoising inference (``predict_action_chunk`` -> ``postprocessor``) on a held-out
evaluation dataloader (using EMA weights when enabled) and computes human-interpretable
physical metrics in raw units (radians, millimeters, rad/s, integrated chassis yaw degrees,
and optional 7D anchor cm / accuracy), both globally and broken down per task.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from lerobot.utils.constants import ACTION, OBS_STATE

if TYPE_CHECKING:
    from accelerate import Accelerator


def _resolve_action_groups(
    action_dim: int,
    action_names: list[str] | None,
    state_names: list[str] | None,
    *,
    chassis_action_dim: int | None = None,
    anchor_dim_slice: tuple[int, int] | None = None,
    anchor_size_dim_slice: tuple[int, int] | None = None,
    anchor_active_dim: int | None = None,
) -> dict[str, Any]:
    """Resolve arm, gripper, chassis, state-alignment pairs, and optional anchor slices."""
    anchor_indices: set[int] = set()
    xyz_slice: tuple[int, int] | None = None
    size_slice: tuple[int, int] | None = None

    if anchor_dim_slice is not None and anchor_active_dim is not None:
        a_lo, a_hi = anchor_dim_slice
        if anchor_size_dim_slice is not None:
            xyz_slice = (a_lo, a_hi)
            size_slice = anchor_size_dim_slice
        elif a_hi - a_lo == 6:
            xyz_slice = (a_lo, a_lo + 3)
            size_slice = (a_lo + 3, a_hi)
        else:
            xyz_slice = (a_lo, a_hi)
        anchor_indices.update(range(a_lo, a_hi))
        if size_slice is not None:
            anchor_indices.update(range(size_slice[0], size_slice[1]))
        anchor_indices.add(anchor_active_dim)

    non_anchor_dims = [i for i in range(action_dim) if i not in anchor_indices]
    names = list(action_names[:action_dim]) if action_names is not None else []

    left_arm: list[int] = []
    right_arm: list[int] = []
    grippers: list[int] = []
    chassis_dims: list[int] = []
    other_arm: list[int] = []

    if len(names) == action_dim:
        for i in non_anchor_dims:
            lname = str(names[i]).lower()
            if (chassis_action_dim is not None and i == chassis_action_dim) or (
                "chassis" in lname or "base_vel" in lname or "base_yaw" in lname
            ):
                chassis_dims.append(i)
            elif "gripper" in lname:
                grippers.append(i)
            elif "left" in lname:
                left_arm.append(i)
            elif "right" in lname:
                right_arm.append(i)
            else:
                other_arm.append(i)
    elif chassis_action_dim is not None and 0 <= chassis_action_dim < action_dim:
        chassis_dims = [chassis_action_dim]
        other_arm = [i for i in non_anchor_dims if i != chassis_action_dim]
    else:
        other_arm = list(non_anchor_dims)

    arm_dims = left_arm + right_arm + other_arm
    manipulator_dims = sorted(arm_dims + grippers)

    # Map arm action dims to matching observation.state indices for first-action continuity jump
    arm_state_pairs: list[tuple[int, int]] = []
    if state_names is not None and len(names) == action_dim:
        state_pos = {str(n): idx for idx, n in enumerate(state_names)}
        for a_idx in arm_dims:
            s_idx = state_pos.get(str(names[a_idx]))
            if s_idx is not None:
                arm_state_pairs.append((a_idx, s_idx))
    else:
        arm_state_pairs = [(i, i) for i in arm_dims]

    return {
        "manipulator_dims": manipulator_dims,
        "left_arm": left_arm,
        "right_arm": right_arm,
        "arm_dims": arm_dims,
        "grippers": grippers,
        "chassis_dims": chassis_dims,
        "arm_state_pairs": arm_state_pairs,
        "xyz_slice": xyz_slice,
        "size_slice": size_slice,
        "active_dim": anchor_active_dim,
    }


def _reconstruct_full_physical_prediction(
    post_out: Any,
    postprocessor: Any,
    expected_action_dim: int,
) -> Tensor:
    """Recombine robot action and split anchor tensor (if a split-anchor postprocessor step ran)."""
    pred = post_out[ACTION] if isinstance(post_out, dict) else post_out
    if not isinstance(pred, Tensor):
        raise TypeError(f"Expected Tensor from postprocessor, got {type(pred)}")

    if pred.shape[-1] == expected_action_dim:
        return pred

    for step in reversed(getattr(postprocessor, "steps", ())):
        getter = getattr(step, "get_last_predicted_anchor", None)
        if callable(getter):
            anchor = getter()
            if isinstance(anchor, Tensor) and pred.shape[-1] + anchor.shape[-1] == expected_action_dim:
                return torch.cat([pred, anchor.to(device=pred.device, dtype=pred.dtype)], dim=-1)

    return pred


def _compute_subset_sums(
    pred: Tensor,
    target: Tensor,
    state_cpu: Tensor | None,
    valid_h: Tensor,
    groups: dict[str, Any],
    *,
    prefix: str,
    fps: float,
    chassis_active_threshold: float,
    include_full_diagnostics: bool,
) -> dict[str, tuple[float, int]]:
    """Compute (sum, count) pairs on a slice of samples with metric key prefix."""
    horizon = pred.shape[1]
    action_dim = pred.shape[2]
    abs_err = (pred - target).abs()
    sums: dict[str, tuple[float, int]] = {}

    def _add_dim_mae(name: str, dims: list[int], scale: float = 1.0, step_mask: Tensor | None = None) -> None:
        if not dims:
            return
        m = valid_h if step_mask is None else (valid_h & step_mask)
        vals = abs_err[:, :, dims] * scale
        exp_m = m.unsqueeze(-1).expand_as(vals)
        cnt = int(exp_m.sum().item())
        if cnt > 0:
            sums[f"{prefix}/{name}"] = (float(vals[exp_m].sum().item()), cnt)

    if include_full_diagnostics:
        _add_dim_mae("arm_left_mae_rad", groups["left_arm"])
        _add_dim_mae("arm_right_mae_rad", groups["right_arm"])
    _add_dim_mae("arm_mae_rad", groups["arm_dims"])
    _add_dim_mae("gripper_mae_mm", groups["grippers"], scale=1000.0)

    if include_full_diagnostics:
        second_half = torch.arange(horizon) >= (horizon // 2)
        _add_dim_mae(
            "robot_second_half_mae",
            groups["manipulator_dims"],
            step_mask=second_half.unsqueeze(0),
        )

    # First-step continuity jump against current arm joint state
    arm_pairs: list[tuple[int, int]] = groups["arm_state_pairs"]
    if state_cpu is not None and arm_pairs:
        valid_pairs = [(a, s) for a, s in arm_pairs if s < state_cpu.shape[-1]]
        if valid_pairs:
            a_idx = [p[0] for p in valid_pairs]
            s_idx = [p[1] for p in valid_pairs]
            first_jump = (pred[:, 0, a_idx] - state_cpu[:, s_idx]).abs()
            first_m = valid_h[:, 0].unsqueeze(-1).expand_as(first_jump)
            cnt = int(first_m.sum().item())
            if cnt > 0:
                sums[f"{prefix}/first_jump_arm_rad"] = (float(first_jump[first_m].sum().item()), cnt)

    arm_dims: list[int] = groups["arm_dims"]
    if include_full_diagnostics and horizon > 1 and arm_dims:
        step_delta = (pred[:, 1:, arm_dims] - pred[:, :-1, arm_dims]).abs()
        pair_m = (valid_h[:, 1:] & valid_h[:, :-1]).unsqueeze(-1).expand_as(step_delta)
        cnt = int(pair_m.sum().item())
        if cnt > 0:
            sums[f"{prefix}/step_delta_arm_rad"] = (float(step_delta[pair_m].sum().item()), cnt)

    # Chassis angular-velocity physical metrics + chunk yaw-angle integral error
    chassis_dims: list[int] = groups["chassis_dims"]
    if chassis_dims:
        _add_dim_mae("chassis_mae_rad_s", chassis_dims)

        ch_pred = pred[:, :, chassis_dims]
        ch_tgt = target[:, :, chassis_dims]
        ch_err = abs_err[:, :, chassis_dims]
        valid_ch = valid_h.unsqueeze(-1).expand_as(ch_tgt)

        active_ch = valid_ch & (ch_tgt.abs() > chassis_active_threshold)
        idle_ch = valid_ch & (ch_tgt.abs() <= chassis_active_threshold)

        active_cnt = int(active_ch.sum().item())
        if active_cnt > 0:
            sums[f"{prefix}/chassis_active_mae_rad_s"] = (
                float(ch_err[active_ch].sum().item()),
                active_cnt,
            )
            dir_match = ((ch_pred * ch_tgt) > 0.0).float()
            sums[f"{prefix}/chassis_dir_acc"] = (
                float(dir_match[active_ch].sum().item()),
                active_cnt,
            )

        idle_cnt = int(idle_ch.sum().item())
        if idle_cnt > 0:
            sums[f"{prefix}/chassis_idle_mae_rad_s"] = (
                float(ch_err[idle_ch].sum().item()),
                idle_cnt,
            )

        # Integrated chassis yaw angle error over the valid steps of each predicted chunk (degrees)
        dt = 1.0 / max(float(fps), 1e-6)
        valid_f = valid_h.unsqueeze(-1).float()
        has_valid_chunk = valid_h.any(dim=1)
        if bool(has_valid_chunk.any()):
            pred_yaw_rad = (ch_pred * valid_f).sum(dim=1) * dt  # (B, C_ch)
            tgt_yaw_rad = (ch_tgt * valid_f).sum(dim=1) * dt
            yaw_err_deg = (pred_yaw_rad - tgt_yaw_rad).abs() * (180.0 / math.pi)
            valid_chunk_err = yaw_err_deg[has_valid_chunk]
            sums[f"{prefix}/chassis_yaw_integral_err_deg"] = (
                float(valid_chunk_err.sum().item()),
                int(valid_chunk_err.numel()),
            )

        if include_full_diagnostics and horizon > 1:
            ch_delta = (ch_pred[:, 1:] - ch_pred[:, :-1]).abs()
            ch_pair_m = (valid_h[:, 1:] & valid_h[:, :-1]).unsqueeze(-1).expand_as(ch_delta)
            cnt = int(ch_pair_m.sum().item())
            if cnt > 0:
                sums[f"{prefix}/chassis_step_delta_rad_s"] = (float(ch_delta[ch_pair_m].sum().item()), cnt)

    # Optional 7D visual anchor metrics (retained for compatibility with anchored models)
    active_dim = groups["active_dim"]
    xyz_slice = groups["xyz_slice"]
    size_slice = groups["size_slice"]
    if include_full_diagnostics and active_dim is not None and active_dim < action_dim:
        gt_active = target[:, :, active_dim] > 0.5
        pred_active = pred[:, :, active_dim] > 0.5
        act_valid = valid_h & gt_active
        inact_valid = valid_h & (~gt_active)

        if bool(act_valid.any()):
            sums[f"{prefix}/anchor_active_acc"] = (
                float((pred_active == gt_active)[act_valid].float().sum().item()),
                int(act_valid.sum().item()),
            )
        if bool(inact_valid.any()):
            sums[f"{prefix}/anchor_inactive_acc"] = (
                float((pred_active == gt_active)[inact_valid].float().sum().item()),
                int(inact_valid.sum().item()),
            )
        if xyz_slice is not None and xyz_slice[1] <= action_dim and bool(act_valid.any()):
            lo, hi = xyz_slice
            xyz_err_cm = torch.linalg.vector_norm(pred[:, :, lo:hi] - target[:, :, lo:hi], dim=-1) * 100.0
            sums[f"{prefix}/anchor_xyz_err_cm"] = (
                float(xyz_err_cm[act_valid].sum().item()),
                int(act_valid.sum().item()),
            )
        if size_slice is not None and size_slice[1] <= action_dim and bool(act_valid.any()):
            s_lo, s_hi = size_slice
            size_err_cm = (pred[:, :, s_lo:s_hi] - target[:, :, s_lo:s_hi]).abs() * 100.0
            act_exp = act_valid.unsqueeze(-1).expand_as(size_err_cm)
            sums[f"{prefix}/anchor_size_mae_cm"] = (
                float(size_err_cm[act_exp].sum().item()),
                int(act_exp.sum().item()),
            )

    return sums


def compute_physical_batch_sums(
    pred: Tensor,
    target: Tensor,
    state: Tensor | None,
    action_is_pad: Tensor | None,
    *,
    action_names: list[str] | None = None,
    state_names: list[str] | None = None,
    chassis_action_dim: int | None = None,
    anchor_dim_slice: tuple[int, int] | None = None,
    anchor_size_dim_slice: tuple[int, int] | None = None,
    anchor_active_dim: int | None = None,
    task_indices: Tensor | None = None,
    fps: float = 30.0,
    chassis_active_threshold: float = 0.05,
) -> dict[str, tuple[float, int]]:
    """Compute raw physical-unit ``(sum, count)`` pairs for one batch shaped ``(B, H, D)``."""
    if pred.ndim != 3 or target.ndim != 3:
        raise ValueError(
            f"pred and target must be 3D (B, H, D), got {tuple(pred.shape)} and {tuple(target.shape)}"
        )

    horizon = min(pred.shape[1], target.shape[1])
    action_dim = min(pred.shape[2], target.shape[2])
    pred = pred[:, :horizon, :action_dim].detach().float().cpu()
    target = target[:, :horizon, :action_dim].detach().float().cpu()
    state_cpu = state.detach().float().cpu() if state is not None else None
    if state_cpu is not None and state_cpu.ndim == 3:
        state_cpu = state_cpu[:, -1]

    if action_is_pad is None:
        valid_h = torch.ones((pred.shape[0], horizon), dtype=torch.bool)
    else:
        valid_h = ~torch.as_tensor(action_is_pad[:, :horizon], dtype=torch.bool, device="cpu")
        if valid_h.ndim == 3:
            valid_h = valid_h.all(dim=-1)

    groups = _resolve_action_groups(
        action_dim=action_dim,
        action_names=action_names,
        state_names=state_names,
        chassis_action_dim=chassis_action_dim,
        anchor_dim_slice=anchor_dim_slice,
        anchor_size_dim_slice=anchor_size_dim_slice,
        anchor_active_dim=anchor_active_dim,
    )

    sums = _compute_subset_sums(
        pred,
        target,
        state_cpu,
        valid_h,
        groups,
        prefix="phys",
        fps=fps,
        chassis_active_threshold=chassis_active_threshold,
        include_full_diagnostics=True,
    )

    if task_indices is not None:
        t_arr = torch.as_tensor(task_indices, device="cpu").reshape(-1)
        if t_arr.shape[0] == pred.shape[0]:
            for t_val in sorted(set(int(x) for x in t_arr.tolist())):
                sel = t_arr == t_val
                sub_state = state_cpu[sel] if state_cpu is not None else None
                sub_sums = _compute_subset_sums(
                    pred[sel],
                    target[sel],
                    sub_state,
                    valid_h[sel],
                    groups,
                    prefix=f"phys_t{t_val}",
                    fps=fps,
                    chassis_active_threshold=chassis_active_threshold,
                    include_full_diagnostics=False,
                )
                sums.update(sub_sums)

    return sums


@torch.no_grad()
def run_physical_action_eval(
    *,
    policy: Any,
    eval_dataloader: Any,
    preprocessor: Any,
    postprocessor: Any,
    preprocess_batch_fn: Callable[[dict[str, Any]], dict[str, Any]],
    accelerator: "Accelerator",
    action_names: list[str] | None = None,
    state_names: list[str] | None = None,
    fps: float = 30.0,
    seed: int = 1000,
) -> dict[str, float]:
    """Run full chunk denoising + postprocessing on ``eval_dataloader`` and return rank-reduced metrics."""
    device = accelerator.device
    cfg = policy.config
    chunk_size = int(getattr(cfg, "chunk_size", 50))
    max_action_dim = int(getattr(cfg, "max_action_dim", 32))
    chassis_action_dim = getattr(cfg, "chassis_action_dim", None)
    anchor_dim_slice = getattr(cfg, "anchor_dim_slice", None)
    anchor_size_dim_slice = getattr(cfg, "anchor_size_dim_slice", None)
    anchor_active_dim = getattr(cfg, "anchor_active_dim", None)

    was_training = policy.training
    policy.eval()

    local_sums: dict[str, float] = {}
    local_counts: dict[str, int] = {}

    eval_rng_devices = [device] if device.type == "cuda" else []
    eval_seed = seed + 1_234_577 + accelerator.process_index

    accepts_noise = "noise" in inspect.signature(policy.predict_action_chunk).parameters

    with torch.random.fork_rng(devices=eval_rng_devices), accelerator.autocast():
        torch.manual_seed(eval_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(eval_seed)

        for raw_batch in eval_dataloader:
            if ACTION not in raw_batch:
                continue
            raw_target = raw_batch[ACTION].detach().clone()
            raw_state = raw_batch[OBS_STATE].detach().clone() if OBS_STATE in raw_batch else None
            action_is_pad = raw_batch.get("action_is_pad")
            if action_is_pad is not None:
                action_is_pad = action_is_pad.detach().clone()
            task_indices = raw_batch.get("task_index")
            if isinstance(task_indices, Tensor):
                task_indices = task_indices.detach().clone()

            proc_batch = preprocess_batch_fn(raw_batch)
            bsize = raw_target.shape[0]
            if accepts_noise:
                noise = torch.randn((bsize, chunk_size, max_action_dim), device=device, dtype=torch.float32)
                pred_norm = policy.predict_action_chunk(proc_batch, noise=noise)
            else:
                pred_norm = policy.predict_action_chunk(proc_batch)
            post_out = postprocessor(pred_norm)
            pred_phys = _reconstruct_full_physical_prediction(
                post_out, postprocessor, expected_action_dim=raw_target.shape[-1]
            )

            batch_sums = compute_physical_batch_sums(
                pred_phys,
                raw_target,
                raw_state,
                action_is_pad,
                action_names=action_names,
                state_names=state_names,
                chassis_action_dim=chassis_action_dim,
                anchor_dim_slice=anchor_dim_slice,
                anchor_size_dim_slice=anchor_size_dim_slice,
                anchor_active_dim=anchor_active_dim,
                task_indices=task_indices,
                fps=fps,
            )
            for k, (s_val, cnt) in batch_sums.items():
                local_sums[k] = local_sums.get(k, 0.0) + s_val
                local_counts[k] = local_counts.get(k, 0) + cnt

    if was_training:
        policy.train()

    # Synchronize the union of metric keys across all DDP ranks before collective reduce
    # (critical when per-task or active/idle subsets differ across rank shards).
    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        gathered_keys: list[list[str]] = [[] for _ in range(accelerator.num_processes)]
        dist.all_gather_object(gathered_keys, list(local_sums.keys()))
        metric_keys = sorted({k for ks in gathered_keys for k in ks})
    else:
        metric_keys = sorted(local_sums.keys())

    if not metric_keys:
        return {}

    packed = torch.tensor(
        [v for k in metric_keys for v in (local_sums.get(k, 0.0), float(local_counts.get(k, 0)))],
        dtype=torch.float64,
        device=device,
    )
    if accelerator.num_processes > 1:
        packed = accelerator.reduce(packed, reduction="sum")

    metrics: dict[str, float] = {}
    for idx, k in enumerate(metric_keys):
        total_sum = float(packed[idx * 2].item())
        total_cnt = float(packed[idx * 2 + 1].item())
        if total_cnt > 0.0:
            metrics[k] = total_sum / total_cnt
    return metrics


def append_physical_eval_record(
    output_dir: Path, step: int, metrics: dict[str, float], *, used_ema: bool
) -> None:
    """Append one physical-space evaluation snapshot to ``<output_dir>/physical_eval_metrics.jsonl``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {"step": int(step), "used_ema": bool(used_ema), "metrics": metrics}
    with (output_dir / "physical_eval_metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
