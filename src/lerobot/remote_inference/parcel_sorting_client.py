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

"""Client-side utilities for remote rtc_trained Pi0.5 parcel sorting deployment.

Provides:
- ``letterbox_resize_pad_uint8``: centered aspect-preserving letterbox to 224x224 uint8,
  matching ``resize_with_pad_torch`` used during Pi0.5 training.
- ``CausalWristForceProcessor``: pure-NumPy online stateful filter replicating the training
  pipeline's SO(3) gravity compensation, first-K-frame stationary open-gripper tare, and
  ``arcsinh(f / 5.0)`` compression for 6D dual-wrist forces.
- ``split_parcel_action`` / ``DecodedParcelAction``: splits 23D canonical actions into 16D
  robot targets and 7D predicted visual anchor metadata.
- ``ParcelSortingRemoteClient``: thin wrapper around LeRobot's ``RemoteClient`` and
  ``RemoteInferenceEngine`` (Zenoh, ``mode="rtc_trained"``) for GalbotSDK / ROS2 loops.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.inference import FeatureSpec, RemoteInferenceConfig, dispatch_tick
from lerobot.utils.action_interpolator import ActionInterpolator

from .client import RemoteClient
from .engine import RemoteInferenceEngine

DEFAULT_DEPLOYMENT = "galbot_g1_parcel_sorting_pi05"
DEFAULT_SEMANTICS = "galbot-g1-parcel-sorting-22s-23a-v1"
DEFAULT_TASK = "Sort the parcels onto the left conveyor belt"
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"

CAMERA_KEYS: tuple[str, str, str] = (
    "observation.images.base_0_rgb",
    "observation.images.left_wrist_0_rgb",
    "observation.images.right_wrist_0_rgb",
)

STATE_NAMES_22: tuple[str, ...] = (
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    "left_arm_gripper",
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
    "right_arm_gripper",
    "left_wrist_fx",
    "left_wrist_fy",
    "left_wrist_fz",
    "right_wrist_fx",
    "right_wrist_fy",
    "right_wrist_fz",
)

ACTION_NAMES_23: tuple[str, ...] = (
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    "left_arm_gripper",
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
    "right_arm_gripper",
    "anchor_x",
    "anchor_y",
    "anchor_z",
    "anchor_dx",
    "anchor_dy",
    "anchor_dz",
    "anchor_active",
)


def default_feature_contract() -> tuple[tuple[FeatureSpec, ...], FeatureSpec]:
    """Return the canonical 224x224 RGB + 22D state / 23D action feature contract."""
    features = (
        FeatureSpec(
            name="observation.images.base_0_rgb",
            shape=(224, 224, 3),
            dtype="uint8",
            kind="rgb",
            semantics="rgb-head-left-letterbox-224-v1",
        ),
        FeatureSpec(
            name="observation.images.left_wrist_0_rgb",
            shape=(224, 224, 3),
            dtype="uint8",
            kind="rgb",
            semantics="rgb-left-arm-letterbox-224-v1",
        ),
        FeatureSpec(
            name="observation.images.right_wrist_0_rgb",
            shape=(224, 224, 3),
            dtype="uint8",
            kind="rgb",
            semantics="rgb-right-arm-letterbox-224-v1",
        ),
        FeatureSpec(
            name="observation.state",
            shape=(22,),
            dtype="float32",
            names=STATE_NAMES_22,
            semantics="galbot-g1-16q-6causal-asinh-ft-v1",
        ),
    )
    action_feature = FeatureSpec(
        name="action",
        shape=(23,),
        dtype="float32",
        names=ACTION_NAMES_23,
        semantics="galbot-g1-16q-7anchor-abs-v1",
    )
    return features, action_feature


def letterbox_resize_pad_uint8(
    image_hwc: np.ndarray,
    target_height: int = 224,
    target_width: int = 224,
) -> np.ndarray:
    """Resize HWC uint8 RGB to ``(target_height, target_width, 3)`` with centered black letterbox.

    Matches ``lerobot.policies.common.vla_utils.resize_with_pad_torch`` (float32 bilinear with
    ``align_corners=False`` and centered zero padding) so client-side resizing introduces zero
    aspect-ratio distortion relative to training.
    """
    arr = np.asarray(image_hwc)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected HWC uint8 RGB image, got shape={arr.shape}, dtype={arr.dtype}.")
    cur_height, cur_width = arr.shape[:2]
    if cur_height == target_height and cur_width == target_width:
        return np.ascontiguousarray(arr)

    ratio = max(cur_width / target_width, cur_height / target_height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Run bilinear interpolation in float32 [0, 1] to match training-time resize_with_pad_torch.
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    resized = F.interpolate(
        tensor,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    ).clamp_(0.0, 1.0)
    resized_u8 = (resized * 255.0).round().clamp_(0.0, 255.0).to(torch.uint8)[0].permute(1, 2, 0).numpy()

    pad_h0, rem_h = divmod(target_height - resized_height, 2)
    pad_w0, rem_w = divmod(target_width - resized_width, 2)
    del rem_h, rem_w
    out = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    out[pad_h0 : pad_h0 + resized_height, pad_w0 : pad_w0 + resized_width] = resized_u8
    return out


class _SingleArmCausalForceFilter:
    """Per-arm strictly causal gravity compensation, initial tare, and asinh compression."""

    def __init__(
        self,
        calib: Mapping[str, Any],
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> None:
        if asinh_scale_n <= 0.0:
            raise ValueError(f"asinh_scale_n must be > 0, got {asinh_scale_n}")
        self.R_se = np.asarray(calib.get("R_sensor_eef", np.eye(3, dtype=np.float64)), dtype=np.float64).reshape(
            3, 3
        )
        self.mg = float(calib.get("mg_n", 0.0))
        self.b_global = np.asarray(calib.get("bias_xyz", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        self.calib_mode = str(calib.get("mode", "none"))
        self.asinh_scale_n = float(asinh_scale_n)
        self.causal_tare_frames = max(0, int(causal_tare_frames))
        self.reset()

    def reset(self) -> None:
        self._step_idx = 0
        self._prev_q: np.ndarray | None = None
        self._sum_s = np.zeros(3, dtype=np.float64)
        self._cnt_s = 0

    def step(
        self,
        raw_force_3d: np.ndarray,
        arm_q_7d: np.ndarray,
        gripper_m: float,
        rot_or_tf_base_eef: np.ndarray,
        *,
        valid_tf: bool = True,
    ) -> np.ndarray:
        f_raw = np.asarray(raw_force_3d, dtype=np.float64).reshape(3)
        q = np.asarray(arm_q_7d, dtype=np.float64).reshape(7)
        grip = float(gripper_m)
        tf = np.asarray(rot_or_tf_base_eef, dtype=np.float64)
        if tf.shape == (4, 4):
            R_base_eef = tf[:3, :3]
        elif tf.shape == (3, 3):
            R_base_eef = tf
        else:
            raise ValueError(f"Expected 3x3 rotation or 4x4 transform, got shape {tf.shape}.")

        frame_ok = bool(valid_tf) and bool(np.all(np.isfinite(f_raw))) and bool(np.all(np.isfinite(R_base_eef)))
        r = np.zeros(3, dtype=np.float64)
        if frame_ok:
            g_eef = -R_base_eef[2, :]
            g_sensor = self.mg * (g_eef @ self.R_se.T)
            r = f_raw - g_sensor

        if self._step_idx < self.causal_tare_frames:
            if frame_ok:
                if self._step_idx == 0:
                    motion_ok = True
                else:
                    motion_ok = (
                        self._prev_q is not None
                        and bool(np.all(np.isfinite(q)))
                        and bool(np.all(np.isfinite(self._prev_q)))
                        and float(np.max(np.abs(q - self._prev_q))) < 0.015
                    )
                gripper_ok = bool(np.isfinite(grip)) and grip > 0.085
                bias_ok = not (
                    self.calib_mode != "none" and float(np.linalg.norm(r - self.b_global)) > 10.0
                )
                if motion_ok and gripper_ok and bias_ok:
                    self._sum_s += r
                    self._cnt_s += 1

        if frame_ok:
            bias = (self._sum_s / self._cnt_s) if self._cnt_s > 0 else self.b_global
            f_net = r - bias
        else:
            f_net = np.zeros(3, dtype=np.float64)

        self._prev_q = q.copy()
        self._step_idx += 1
        return np.arcsinh(f_net / self.asinh_scale_n).astype(np.float32)


class CausalWristForceProcessor:
    """Online 6D dual-wrist causal gravity-compensated + asinh force processor.

    Matches ``mcap_processor.dataset_ops.compute_causal_wrist_force_asinh`` frame-for-frame.
    Call :meth:`reset` at the start of every rollout episode.
    """

    def __init__(
        self,
        ft_calibration: Mapping[str, Any],
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> None:
        self.left = _SingleArmCausalForceFilter(
            ft_calibration["left_arm"],
            asinh_scale_n=asinh_scale_n,
            causal_tare_frames=causal_tare_frames,
        )
        self.right = _SingleArmCausalForceFilter(
            ft_calibration["right_arm"],
            asinh_scale_n=asinh_scale_n,
            causal_tare_frames=causal_tare_frames,
        )

    @classmethod
    def from_json(
        cls,
        calib_path: str | Path,
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> CausalWristForceProcessor:
        data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        return cls(data, asinh_scale_n=asinh_scale_n, causal_tare_frames=causal_tare_frames)

    def reset(self) -> None:
        """Reset episode causal tare accumulators."""
        self.left.reset()
        self.right.reset()

    def step(
        self,
        state_16d: np.ndarray,
        raw_force_6d: np.ndarray,
        T_base_left_eef: np.ndarray,
        T_base_right_eef: np.ndarray,
        *,
        valid_tf: bool = True,
    ) -> np.ndarray:
        """Process one tick and return ``float32[6]`` as ``[left_fx,fy,fz, right_fx,fy,fz]``.

        Args:
            state_16d: ``[left_q(7), left_gripper(1), right_q(7), right_gripper(1)]``.
            raw_force_6d: Raw 3D force in Newtons for each wrist ``[left_f(3), right_f(3)]``
                (or 12D wrench ``[left_f(3), left_t(3), right_f(3), right_t(3)]``).
            T_base_left_eef: Left end-effector rotation (3x3) or pose (4x4) in base frame.
            T_base_right_eef: Right end-effector rotation (3x3) or pose (4x4) in base frame.
            valid_tf: Whether FK/TF poses are valid on this tick.
        """
        s16 = np.asarray(state_16d, dtype=np.float64).reshape(16)
        f_arr = np.asarray(raw_force_6d, dtype=np.float64).reshape(-1)
        if f_arr.size == 6:
            f_left, f_right = f_arr[0:3], f_arr[3:6]
        elif f_arr.size == 12:
            f_left, f_right = f_arr[0:3], f_arr[6:9]
        else:
            raise ValueError(f"Expected 6D force or 12D wrench, got shape {f_arr.shape}.")

        left_asinh = self.left.step(f_left, s16[0:7], float(s16[7]), T_base_left_eef, valid_tf=valid_tf)
        right_asinh = self.right.step(f_right, s16[8:15], float(s16[15]), T_base_right_eef, valid_tf=valid_tf)
        return np.concatenate([left_asinh, right_asinh], axis=0).astype(np.float32)


@dataclass(frozen=True)
class DecodedParcelAction:
    """23D canonical action split into 16D motor command and 7D visual anchor."""

    robot_action_16d: np.ndarray  # float32[16]
    anchor_xyz: np.ndarray  # float32[3] in meters (base/camera frame matching dataset)
    anchor_size: np.ndarray  # float32[3] in meters
    anchor_active_score: float  # raw continuous prediction (~0 inactive, ~1 active)
    anchor_active: bool  # anchor_active_score >= threshold


def split_parcel_action(
    action_23d: torch.Tensor | np.ndarray,
    *,
    active_threshold: float = 0.5,
) -> DecodedParcelAction:
    """Split a 23D canonical action into 16D robot targets and 7D visual anchor fields."""
    if isinstance(action_23d, torch.Tensor):
        arr = action_23d.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        arr = np.asarray(action_23d, dtype=np.float32)
    arr = arr.reshape(-1)
    if arr.shape != (23,):
        raise ValueError(f"Expected 23D canonical action, got shape {arr.shape}.")
    score = float(arr[22])
    return DecodedParcelAction(
        robot_action_16d=arr[:16].copy(),
        anchor_xyz=arr[16:19].copy(),
        anchor_size=arr[19:22].copy(),
        anchor_active_score=score,
        anchor_active=score >= active_threshold,
    )


class ParcelSortingRemoteClient:
    """High-level Zenoh ``rtc_trained`` client wrapper for Galbot G1 parcel sorting."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        deployment: str = DEFAULT_DEPLOYMENT,
        semantics: str = DEFAULT_SEMANTICS,
        mode: Literal["rtc_trained", "chunk"] = "rtc_trained",
        task: str = DEFAULT_TASK,
        # 50-step chunk @ 30 Hz: 1.34 s sits strictly between 40/30 (1.333 s) and 41/30 (1.367 s),
        # so a new async rtc_trained request triggers every 10 steps (3 Hz) while keeping 40 steps buffered.
        refill_seconds: float = 1.34,
        max_observation_age_s: float = 3.0,
        action_timeout_s: float = 5.0,
        startup_timeout_s: float = 15.0,
        action_starvation_grace_s: float = 1.0,
        encoding: Literal["jpeg", "raw"] = "jpeg",
        jpeg_quality: int = 90,
        ft_calibration_path: str | Path | None = None,
        action_fps: float = 30.0,
        interpolation_multiplier: int = 1,
    ) -> None:
        self.config = RemoteInferenceConfig(
            endpoint=endpoint,
            deployment=deployment,
            mode=mode,
            semantics=semantics,
            refill_seconds=refill_seconds,
            max_observation_age_s=max_observation_age_s,
            action_timeout_s=action_timeout_s,
            startup_timeout_s=startup_timeout_s,
            action_starvation_grace_s=action_starvation_grace_s,
            encoding=encoding,
            jpeg_quality=jpeg_quality,
        )
        self.task = task
        self.action_fps = float(action_fps)
        self.force_processor = (
            CausalWristForceProcessor.from_json(ft_calibration_path)
            if ft_calibration_path is not None
            else None
        )
        self._interpolator = ActionInterpolator(multiplier=interpolation_multiplier)
        self._client: RemoteClient | None = None
        self._engine: RemoteInferenceEngine | None = None

    @property
    def engine(self) -> RemoteInferenceEngine:
        if self._engine is None:
            raise RuntimeError("Client is not connected; call connect() first.")
        return self._engine

    @property
    def failed(self) -> bool:
        return self._engine is not None and self._engine.failed

    @property
    def failure_reason(self) -> str | None:
        return None if self._engine is None else self._engine.failure_traceback

    def connect(self) -> None:
        """Connect to the Zenoh policy server, validate the 22S/23A contract, and start the worker."""
        features, action_feature = default_feature_contract()
        client = RemoteClient.connect(self.config)
        try:
            client.admit(
                features=features,
                action_feature=action_feature,
                semantics=self.config.semantics,
                action_interval=1.0 / self.action_fps,
                mode=self.config.mode,
            )
        except Exception:
            client.close()
            raise
        self._client = client
        self._engine = RemoteInferenceEngine(client, self.config, task=self.task)
        self._engine.start()
        self._engine.resume()

    def reset_episode(self, task: str | None = None) -> None:
        """Reset episode-local wrist force tare, interpolator, and server session state."""
        if self.force_processor is not None:
            self.force_processor.reset()
        self._interpolator.reset()
        if task is not None:
            self.task = task
            if self._engine is not None:
                self._engine.set_task(task)
        if self._engine is not None:
            self._engine.reset()
            self._engine.resume()

    def submit_observation(
        self,
        *,
        head_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray,
        right_wrist_rgb: np.ndarray,
        state_22d: np.ndarray | None = None,
        state_16d: np.ndarray | None = None,
        raw_force_6d: np.ndarray | None = None,
        T_base_left_eef: np.ndarray | None = None,
        T_base_right_eef: np.ndarray | None = None,
        valid_tf: bool = True,
        capture_time: float | None = None,
    ) -> np.ndarray:
        """Letterbox images to 224x224, assemble 22D state, and publish to the async engine.

        Supply either pre-assembled ``state_22d``, or ``state_16d`` + ``raw_force_6d`` +
        ``T_base_{left,right}_eef`` (requires ``ft_calibration_path`` at init).
        Returns the submitted ``float32[22]`` state vector.
        """
        if state_22d is not None:
            s22 = np.asarray(state_22d, dtype=np.float32).reshape(22)
        else:
            if (
                state_16d is None
                or raw_force_6d is None
                or T_base_left_eef is None
                or T_base_right_eef is None
            ):
                raise ValueError(
                    "Supply either state_22d or (state_16d, raw_force_6d, T_base_left_eef, T_base_right_eef)."
                )
            if self.force_processor is None:
                raise RuntimeError("ft_calibration_path is required when computing 6D wrist force online.")
            s16 = np.asarray(state_16d, dtype=np.float32).reshape(16)
            f6 = self.force_processor.step(
                s16, raw_force_6d, T_base_left_eef, T_base_right_eef, valid_tf=valid_tf
            )
            s22 = np.concatenate([s16, f6], axis=0).astype(np.float32)

        features = {
            "observation.images.base_0_rgb": letterbox_resize_pad_uint8(head_rgb, 224, 224),
            "observation.images.left_wrist_0_rgb": letterbox_resize_pad_uint8(left_wrist_rgb, 224, 224),
            "observation.images.right_wrist_0_rgb": letterbox_resize_pad_uint8(right_wrist_rgb, 224, 224),
            "observation.state": s22,
        }
        self.engine.submit_observation(
            features,
            capture_time=time.monotonic() if capture_time is None else float(capture_time),
        )
        return s22

    def dispatch(
        self,
        *,
        send_robot_action: Callable[[DecodedParcelAction], None],
        hold: Callable[[], None],
        active_threshold: float = 0.5,
    ) -> DecodedParcelAction | None:
        """Execute one nonblocking control tick; calls ``send_robot_action`` or ``hold``."""
        decoded_holder: list[DecodedParcelAction] = []

        def _send(action_tensor: torch.Tensor) -> None:
            decoded = split_parcel_action(action_tensor, active_threshold=active_threshold)
            decoded_holder.append(decoded)
            send_robot_action(decoded)

        target = dispatch_tick(self.engine, self._interpolator, send=_send, hold=hold)
        if target is None or not decoded_holder:
            return None
        return decoded_holder[-1]

    def close(self) -> None:
        """Cleanly stop the background worker and close the exclusive Zenoh session."""
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        self._client = None

    def __enter__(self) -> ParcelSortingRemoteClient:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
