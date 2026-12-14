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

"""Asynchronous Foxglove-ready MCAP recorder for Galbot G1 real-robot rollouts.

Writes a self-contained ``.mcap`` file that can be dragged directly into Foxglove Studio
for synchronized offline debugging across Image, 3D, Plot, State Transitions, and Raw Messages
panels without blocking the 30 Hz robot control loop:

- ``/camera/{head_left,left_arm,right_arm}/compressed`` (``foxglove.CompressedImage``)
  Optional ``/camera/.../model_input/compressed`` when ``image_mode="both"``.
- ``/tf`` (``foxglove.FrameTransforms``):
  ``base_link -> {left,right}_arm_end_effector_mount_link -> {left,right}_gripper_tcp_link``.
- ``/tf/eef_pose`` (JSON): scalar EEF & TCP positions in ``base_link`` for Plot comparisons.
- ``/policy/anchor_3d`` (``foxglove.SceneUpdate``): 3D Anchor bounding box, TCP spheres, and
  3D gravity-compensated wrist-force arrows in ``base_link``.
- ``/policy/anchor`` (JSON): 7D visual anchor scalars + ``left_tcp_dz`` / ``right_tcp_dz``.
- ``/wrist_force/{left,right}`` (JSON): raw (N), gravity-compensated sensor-frame (N),
  gravity-compensated ``base_link``-frame (N), ``asinh``, TF validity, and causal tare count.
- ``/robot/state``, ``/robot/action_target``, ``/robot/action_applied`` (JSON): named 16D
  dual-arm + gripper positions (and gripper efforts on ``/robot/state``).
- ``/robot/safety`` (JSON): safety phase, clamping flags, force/lead/anchor counters, gripper
  stall-hold state, and ``safety_violation`` reason on hard-stop frames.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from lerobot.remote_inference.parcel_sorting_client import ACTION_NAMES_23, DecodedParcelAction

from .config_galbot_one_golf import CAMERA_NAMES
from .safety import SafetyFilterResult

logger = logging.getLogger(__name__)

# Exact fixed transform from {left,right}_arm_end_effector_mount_link to {left,right}_gripper_tcp_link
# extracted from galbot_one_golf.urdf:
#   gripper_mount_joint (rpy=+pi/2,0,0) + gripper_base_joint (xyz=0.0065,0,0)
#   + gripper_tcp_joint (rpy=-pi/2,0,0, xyz=0.13996,0,0) => translation=(0.14646, 0, 0), R=I.
GRIPPER_TCP_OFFSET_IN_EEF_M: tuple[float, float, float] = (0.14646, 0.0, 0.0)

_STOP_SENTINEL = object()

_CAMERA_FRAME_IDS: dict[str, str] = {
    "head_left": "head_left_camera",
    "left_arm": "left_arm_camera",
    "right_arm": "right_arm_camera",
}


def _vec3_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
        },
    }


def _vec3_norm_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
            "norm": {"type": "number"},
        },
    }


def _joint_16d_properties() -> dict[str, Any]:
    return {name: {"type": "number"} for name in ACTION_NAMES_23[:16]}


_WRIST_FORCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.WristForce",
    "properties": {
        "step": {"type": "integer"},
        "raw_n": _vec3_norm_schema(),
        "comp_sensor_n": _vec3_norm_schema(),
        "comp_base_n": _vec3_norm_schema(),
        "asinh": _vec3_schema(),
        "tf_ok": {"type": "boolean"},
        "tare_count": {"type": "integer"},
    },
}

_ROBOT_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.RobotState16D",
    "properties": {
        "step": {"type": "integer"},
        **_joint_16d_properties(),
        "left_gripper_effort": {"type": "number"},
        "right_gripper_effort": {"type": "number"},
    },
}

_ACTION_TARGET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.ActionTarget",
    "properties": {
        "step": {"type": "integer"},
        **_joint_16d_properties(),
        **{name: {"type": "number"} for name in ACTION_NAMES_23[16:]},
    },
}

_ACTION_APPLIED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.ActionApplied16D",
    "properties": {
        "step": {"type": "integer"},
        **_joint_16d_properties(),
    },
}

_ANCHOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.VisualAnchor",
    "properties": {
        "step": {"type": "integer"},
        "x": {"type": "number"},
        "y": {"type": "number"},
        "z": {"type": "number"},
        "dx": {"type": "number"},
        "dy": {"type": "number"},
        "dz": {"type": "number"},
        "active_score": {"type": "number"},
        "active": {"type": "boolean"},
        "left_tcp_dz": {"type": ["number", "null"]},
        "right_tcp_dz": {"type": ["number", "null"]},
    },
}

_EEF_POSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.EefPoseSummary",
    "properties": {
        "step": {"type": "integer"},
        "left_tf_ok": {"type": "boolean"},
        "right_tf_ok": {"type": "boolean"},
        "left_eef": _vec3_schema(),
        "right_eef": _vec3_schema(),
        "left_tcp": _vec3_schema(),
        "right_tcp": _vec3_schema(),
    },
}

_SAFETY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.SafetyDiagnostics",
    "properties": {
        "step": {"type": "integer"},
        "dry_run": {"type": "boolean"},
        "phase": {"type": "string"},
        "gripper_mode": {"type": "string"},
        "send_left_gripper": {"type": "boolean"},
        "send_right_gripper": {"type": "boolean"},
        "gripper_hold_left": {"type": "boolean"},
        "gripper_hold_right": {"type": "boolean"},
        "gripper_quiet_left": {"type": "boolean"},
        "gripper_quiet_right": {"type": "boolean"},
        "max_target_gap_rad": {"type": "number"},
        "max_cmd_delta_rad": {"type": "number"},
        "max_tracking_lead_rad": {"type": "number"},
        "hit_soft_limit": {"type": "boolean"},
        "hit_velocity_limit": {"type": "boolean"},
        "hit_tracking_lead_clamp": {"type": "boolean"},
        "consecutive_lead_clamps": {"type": "integer"},
        "hit_soft_force_limit": {"type": "boolean"},
        "consecutive_force_violations": {"type": "integer"},
        "hit_anchor_hold": {"type": "boolean"},
        "consecutive_anchor_inactive": {"type": "integer"},
        "left_force_norm_n": {"type": "number"},
        "right_force_norm_n": {"type": "number"},
        "safety_violation": {"type": "string"},
    },
}


def detect_compressed_image_format(data: bytes) -> str | None:
    """Return Foxglove ``CompressedImage.format`` ('jpeg' or 'png') from magic bytes, or None."""
    if len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF:
        return "jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def quat_from_pos_x_to_vec(vec_3d: np.ndarray) -> tuple[float, float, float, float]:
    """Return unit quaternion ``(qx, qy, qz, qw)`` rotating ``+X`` onto ``vec_3d``."""
    v = np.asarray(vec_3d, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    ux, uy, uz = (float(v[0] / norm), float(v[1] / norm), float(v[2] / norm))
    if ux >= 1.0 - 1e-6:
        return (0.0, 0.0, 0.0, 1.0)
    if ux <= -1.0 + 1e-6:
        return (0.0, 0.0, 1.0, 0.0)
    # cross([1, 0, 0], u) = [0, -uz, uy], w = 1 + dot([1, 0, 0], u) = 1 + ux
    qx, qy, qz, qw = 0.0, -uz, uy, 1.0 + ux
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm)


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def _vec3_dict(arr: np.ndarray) -> dict[str, float]:
    return {"x": _safe_float(arr[0]), "y": _safe_float(arr[1]), "z": _safe_float(arr[2])}


def _vec3_norm_dict(arr: np.ndarray) -> dict[str, float]:
    x, y, z = _safe_float(arr[0]), _safe_float(arr[1]), _safe_float(arr[2])
    return {"x": x, "y": y, "z": z, "norm": float(math.sqrt(x * x + y * y + z * z))}


@dataclass(frozen=True)
class McapTickPayload:
    """Immutable per-tick snapshot passed from the 30 Hz control thread to the MCAP writer thread."""

    ts_ns: int
    step: int
    dry_run: bool
    gripper_mode: str
    measured_16d: np.ndarray  # float64[16]
    target_16d: np.ndarray  # float64[16]
    applied_16d: np.ndarray | None  # float64[16] or None on pre-dispatch safety violation
    gripper_efforts_lr: tuple[float, float]
    raw_force_6d: np.ndarray | None  # float64[6]
    comp_sensor_force_6d: np.ndarray  # float64[6]
    comp_base_force_6d: np.ndarray  # float64[6]
    asinh_force_6d: np.ndarray  # float64[6]
    tare_counts_lr: tuple[int, int]
    left_eef_pose: tuple[np.ndarray, np.ndarray, np.ndarray] | None  # (pos3, quat4, R3x3)
    right_eef_pose: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    decoded_anchor: DecodedParcelAction | None
    safety_result: SafetyFilterResult | None
    safety_violation: str = ""
    raw_camera_bytes: dict[str, bytes] | None = None
    model_images_rgb: dict[str, np.ndarray] | None = None


class GalbotMcapRecorder:
    """Non-blocking background Foxglove MCAP writer for Galbot G1 rollouts."""

    def __init__(
        self,
        path: str | Path,
        *,
        base_frame: str = "base_link",
        left_eef_frame: str = "left_arm_end_effector_mount_link",
        right_eef_frame: str = "right_arm_end_effector_mount_link",
        image_mode: Literal["raw", "model_input", "both"] = "raw",
        jpeg_quality: int = 85,
        queue_maxsize: int = 120,
        soft_force_limit_n: float = 35.0,
        sustained_force_limit_n: float = 55.0,
    ) -> None:
        if image_mode not in {"raw", "model_input", "both"}:
            raise ValueError(f"Unsupported mcap image_mode {image_mode!r}; expected 'raw', 'model_input', or 'both'")
        if not (1 <= int(jpeg_quality) <= 100):
            raise ValueError(f"mcap jpeg_quality must be in [1, 100], got {jpeg_quality}")
        if int(queue_maxsize) <= 0:
            raise ValueError(f"mcap queue_maxsize must be > 0, got {queue_maxsize}")

        try:
            import foxglove  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "MCAP recording requires 'foxglove-sdk'. Install it with: "
                "pip install 'foxglove-sdk>=0.25.1,<0.33.0'"
            ) from exc

        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.base_frame = str(base_frame)
        self.left_eef_frame = str(left_eef_frame)
        self.right_eef_frame = str(right_eef_frame)
        self.image_mode = image_mode
        self.jpeg_quality = int(jpeg_quality)
        self.soft_force_limit_n = float(soft_force_limit_n)
        self.sustained_force_limit_n = float(sustained_force_limit_n)

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=int(queue_maxsize))
        self._closed = False
        self._lock = threading.Lock()
        self._written_frames = 0
        self._dropped_frames = 0
        self._writer_error: BaseException | None = None
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="galbot-mcap-writer",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=10.0)
        if self._init_error is not None:
            self._thread.join(timeout=2.0)
            raise RuntimeError(f"Failed to initialize MCAP recorder at {self.path}: {self._init_error}") from (
                self._init_error
            )
        if not self._ready_event.is_set():
            raise TimeoutError(f"Timed out initializing MCAP recorder at {self.path}")

    @property
    def written_frames(self) -> int:
        return self._written_frames

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def writer_error(self) -> BaseException | None:
        return self._writer_error

    def record(self, payload: McapTickPayload) -> bool:
        """Enqueue a tick snapshot without blocking the 30 Hz control loop."""
        if self._closed or self._writer_error is not None:
            return False
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 30 == 0:
                logger.warning(
                    "[GalbotMcapRecorder] Writer queue full (maxsize=%d); dropped %d frame(s) to preserve 30 Hz loop",
                    self._queue.maxsize,
                    self._dropped_frames,
                )
            return False

    def close(self, timeout_s: float = 10.0) -> None:
        """Drain queued frames, finalize MCAP summary/footer, and close the file."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        # Ensure the stop sentinel is always delivered even if the queue is currently full.
        while True:
            try:
                self._queue.put(_STOP_SENTINEL, timeout=0.5)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            logger.warning("[GalbotMcapRecorder] Background writer did not exit within %.1fs", timeout_s)
        elif self._writer_error is not None:
            logger.error("[GalbotMcapRecorder] Writer exited with error: %s", self._writer_error)
        else:
            size_mb = self.path.stat().st_size / (1024.0 * 1024.0) if self.path.exists() else 0.0
            logger.info(
                "[GalbotMcapRecorder] Closed %s (frames=%d, dropped=%d, size=%.2f MB)",
                self.path,
                self._written_frames,
                self._dropped_frames,
                size_mb,
            )

    def _encode_rgb_jpeg(self, rgb_hwc: np.ndarray) -> bytes:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb_hwc, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError("cv2.imencode('.jpg', ...) failed during MCAP recording")
        return buf.tobytes()

    def _writer_loop(self) -> None:
        import foxglove
        from foxglove.channels import (
            CompressedImageChannel,
            FrameTransformsChannel,
            SceneUpdateChannel,
        )
        from foxglove.messages import (
            ArrowPrimitive,
            Color,
            CompressedImage,
            CubePrimitive,
            Duration,
            FrameTransform,
            FrameTransforms,
            Pose,
            Quaternion,
            SceneEntity,
            SceneUpdate,
            SpherePrimitive,
            TextPrimitive,
            Timestamp,
            Vector3,
        )

        writer: Any = None
        try:
            ctx = foxglove.Context()
            writer = foxglove.open_mcap(str(self.path), allow_overwrite=True, context=ctx)

            cam_raw_channels: dict[str, Any] = {}
            cam_model_channels: dict[str, Any] = {}
            for cam_name in CAMERA_NAMES:
                if self.image_mode in {"raw", "both"}:
                    cam_raw_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/compressed", context=ctx
                    )
                if self.image_mode == "model_input":
                    cam_model_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/compressed", context=ctx
                    )
                elif self.image_mode == "both":
                    cam_model_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/model_input/compressed", context=ctx
                    )

            tf_channel = FrameTransformsChannel("/tf", context=ctx)
            scene_channel = SceneUpdateChannel("/policy/anchor_3d", context=ctx)

            eef_pose_channel = foxglove.Channel(
                "/tf/eef_pose", schema=_EEF_POSE_SCHEMA, message_encoding="json", context=ctx
            )
            anchor_channel = foxglove.Channel(
                "/policy/anchor", schema=_ANCHOR_SCHEMA, message_encoding="json", context=ctx
            )
            force_left_channel = foxglove.Channel(
                "/wrist_force/left", schema=_WRIST_FORCE_SCHEMA, message_encoding="json", context=ctx
            )
            force_right_channel = foxglove.Channel(
                "/wrist_force/right", schema=_WRIST_FORCE_SCHEMA, message_encoding="json", context=ctx
            )
            state_channel = foxglove.Channel(
                "/robot/state", schema=_ROBOT_STATE_SCHEMA, message_encoding="json", context=ctx
            )
            target_channel = foxglove.Channel(
                "/robot/action_target", schema=_ACTION_TARGET_SCHEMA, message_encoding="json", context=ctx
            )
            applied_channel = foxglove.Channel(
                "/robot/action_applied", schema=_ACTION_APPLIED_SCHEMA, message_encoding="json", context=ctx
            )
            safety_channel = foxglove.Channel(
                "/robot/safety", schema=_SAFETY_SCHEMA, message_encoding="json", context=ctx
            )
        except BaseException as exc:
            self._init_error = exc
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            self._ready_event.set()
            return

        self._ready_event.set()

        tcp_offset = np.array(GRIPPER_TCP_OFFSET_IN_EEF_M, dtype=np.float64)
        entity_lifetime = Duration(sec=0, nsec=250_000_000)

        try:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    break
                payload: McapTickPayload = item
                ts_ns = int(payload.ts_ns)
                ts_msg = Timestamp(sec=ts_ns // 1_000_000_000, nsec=ts_ns % 1_000_000_000)

                # 1. Compressed camera streams (3 views).
                if payload.raw_camera_bytes:
                    for cam_name, ch in cam_raw_channels.items():
                        raw_bytes = payload.raw_camera_bytes.get(cam_name)
                        if not raw_bytes:
                            continue
                        fmt = detect_compressed_image_format(raw_bytes)
                        if fmt is None and payload.model_images_rgb and cam_name in payload.model_images_rgb:
                            raw_bytes = self._encode_rgb_jpeg(payload.model_images_rgb[cam_name])
                            fmt = "jpeg"
                        if fmt is not None:
                            ch.log(
                                CompressedImage(
                                    timestamp=ts_msg,
                                    frame_id=_CAMERA_FRAME_IDS.get(cam_name, cam_name),
                                    data=raw_bytes,
                                    format=fmt,
                                ),
                                log_time=ts_ns,
                            )

                if payload.model_images_rgb:
                    for cam_name, ch in cam_model_channels.items():
                        rgb = payload.model_images_rgb.get(cam_name)
                        if rgb is None:
                            continue
                        jpg_bytes = self._encode_rgb_jpeg(rgb)
                        ch.log(
                            CompressedImage(
                                timestamp=ts_msg,
                                frame_id=_CAMERA_FRAME_IDS.get(cam_name, cam_name),
                                data=jpg_bytes,
                                format="jpeg",
                            ),
                            log_time=ts_ns,
                        )

                # 2. End-effector & TCP TF tree (base_link -> eef_mount -> gripper_tcp).
                transforms: list[Any] = []
                left_tcp_pos: np.ndarray | None = None
                right_tcp_pos: np.ndarray | None = None
                left_eef_pos = np.zeros(3, dtype=np.float64)
                right_eef_pos = np.zeros(3, dtype=np.float64)

                for side, pose_tuple, eef_frame, tcp_frame in (
                    ("left", payload.left_eef_pose, self.left_eef_frame, "left_gripper_tcp_link"),
                    ("right", payload.right_eef_pose, self.right_eef_frame, "right_gripper_tcp_link"),
                ):
                    if pose_tuple is None:
                        continue
                    pos, quat, rot = pose_tuple
                    tcp_pos = pos + rot @ tcp_offset
                    if side == "left":
                        left_eef_pos = pos
                        left_tcp_pos = tcp_pos
                    else:
                        right_eef_pos = pos
                        right_tcp_pos = tcp_pos
                    transforms.append(
                        FrameTransform(
                            timestamp=ts_msg,
                            parent_frame_id=self.base_frame,
                            child_frame_id=eef_frame,
                            translation=Vector3(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                            rotation=Quaternion(
                                x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])
                            ),
                        )
                    )
                    transforms.append(
                        FrameTransform(
                            timestamp=ts_msg,
                            parent_frame_id=eef_frame,
                            child_frame_id=tcp_frame,
                            translation=Vector3(
                                x=float(tcp_offset[0]), y=float(tcp_offset[1]), z=float(tcp_offset[2])
                            ),
                            rotation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                        )
                    )

                if transforms:
                    tf_channel.log(FrameTransforms(transforms=transforms), log_time=ts_ns)

                eef_pose_channel.log(
                    {
                        "step": payload.step,
                        "left_tf_ok": payload.left_eef_pose is not None,
                        "right_tf_ok": payload.right_eef_pose is not None,
                        "left_eef": _vec3_dict(left_eef_pos),
                        "right_eef": _vec3_dict(right_eef_pos),
                        "left_tcp": _vec3_dict(
                            np.zeros(3, dtype=np.float64) if left_tcp_pos is None else left_tcp_pos
                        ),
                        "right_tcp": _vec3_dict(
                            np.zeros(3, dtype=np.float64) if right_tcp_pos is None else right_tcp_pos
                        ),
                    },
                    log_time=ts_ns,
                )

                # 3. 3D Scene overlay: Anchor bbox + TCP markers + 3D compensated force arrows.
                entities: list[Any] = []
                if payload.decoded_anchor is not None:
                    anc = payload.decoded_anchor
                    ax = _safe_float(anc.anchor_xyz[0])
                    ay = _safe_float(anc.anchor_xyz[1])
                    az = _safe_float(anc.anchor_xyz[2])
                    raw_dx = _safe_float(anc.anchor_size[0])
                    raw_dy = _safe_float(anc.anchor_size[1])
                    raw_dz = _safe_float(anc.anchor_size[2])
                    active_score = _safe_float(anc.anchor_active_score)
                    dx = max(0.01, abs(raw_dx))
                    dy = max(0.01, abs(raw_dy))
                    dz = max(0.01, abs(raw_dz))
                    box_color = (
                        Color(r=0.10, g=0.90, b=0.25, a=0.42)
                        if anc.anchor_active
                        else Color(r=0.95, g=0.25, b=0.15, a=0.28)
                    )
                    label_color = (
                        Color(r=0.20, g=1.0, b=0.35, a=1.0)
                        if anc.anchor_active
                        else Color(r=1.0, g=0.40, b=0.30, a=1.0)
                    )
                    entities.append(
                        SceneEntity(
                            timestamp=ts_msg,
                            frame_id=self.base_frame,
                            id="target_parcel_anchor",
                            lifetime=entity_lifetime,
                            cubes=[
                                CubePrimitive(
                                    pose=Pose(
                                        position=Vector3(x=ax, y=ay, z=az),
                                        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                    ),
                                    size=Vector3(x=dx, y=dy, z=dz),
                                    color=box_color,
                                )
                            ],
                            texts=[
                                TextPrimitive(
                                    pose=Pose(
                                        position=Vector3(x=ax, y=ay, z=az + 0.5 * dz + 0.04),
                                        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                    ),
                                    billboard=True,
                                    font_size=14.0,
                                    scale_invariant=True,
                                    color=label_color,
                                    text=f"Anchor {'ON' if anc.anchor_active else 'OFF'} ({active_score:.2f}) z={az:.3f}m",
                                )
                            ],
                        )
                    )
                    anchor_channel.log(
                        {
                            "step": payload.step,
                            "x": ax,
                            "y": ay,
                            "z": az,
                            "dx": raw_dx,
                            "dy": raw_dy,
                            "dz": raw_dz,
                            "active_score": active_score,
                            "active": bool(anc.anchor_active),
                            "left_tcp_dz": None if left_tcp_pos is None else _safe_float(left_tcp_pos[2] - az),
                            "right_tcp_dz": None if right_tcp_pos is None else _safe_float(right_tcp_pos[2] - az),
                        },
                        log_time=ts_ns,
                    )

                for side, tcp_pos, f_base_3d, grip_m, base_color in (
                    (
                        "left",
                        left_tcp_pos,
                        payload.comp_base_force_6d[0:3],
                        float(payload.measured_16d[7]),
                        Color(r=0.10, g=0.85, b=1.0, a=0.90),
                    ),
                    (
                        "right",
                        right_tcp_pos,
                        payload.comp_base_force_6d[3:6],
                        float(payload.measured_16d[15]),
                        Color(r=0.70, g=0.45, b=1.0, a=0.90),
                    ),
                ):
                    if tcp_pos is None:
                        continue
                    f_norm = float(np.linalg.norm(f_base_3d))
                    if self.sustained_force_limit_n > 0.0 and f_norm >= self.sustained_force_limit_n:
                        marker_color = Color(r=1.0, g=0.15, b=0.15, a=1.0)
                    elif self.soft_force_limit_n > 0.0 and f_norm >= self.soft_force_limit_n:
                        marker_color = Color(r=1.0, g=0.80, b=0.05, a=0.95)
                    else:
                        marker_color = base_color

                    arrows: list[Any] = []
                    if f_norm >= 2.0:
                        qx, qy, qz, qw = quat_from_pos_x_to_vec(f_base_3d)
                        shaft_len = min(0.40, f_norm * 0.008)
                        arrows.append(
                            ArrowPrimitive(
                                pose=Pose(
                                    position=Vector3(
                                        x=float(tcp_pos[0]), y=float(tcp_pos[1]), z=float(tcp_pos[2])
                                    ),
                                    orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
                                ),
                                shaft_length=shaft_len,
                                shaft_diameter=0.010,
                                head_length=0.025,
                                head_diameter=0.022,
                                color=marker_color,
                            )
                        )
                    entities.append(
                        SceneEntity(
                            timestamp=ts_msg,
                            frame_id=self.base_frame,
                            id=f"{side}_tcp_force",
                            lifetime=entity_lifetime,
                            spheres=[
                                SpherePrimitive(
                                    pose=Pose(
                                        position=Vector3(
                                            x=float(tcp_pos[0]), y=float(tcp_pos[1]), z=float(tcp_pos[2])
                                        ),
                                        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                    ),
                                    size=Vector3(x=0.026, y=0.026, z=0.026),
                                    color=marker_color,
                                )
                            ],
                            arrows=arrows,
                            texts=[
                                TextPrimitive(
                                    pose=Pose(
                                        position=Vector3(
                                            x=float(tcp_pos[0]),
                                            y=float(tcp_pos[1]),
                                            z=float(tcp_pos[2]) + 0.035,
                                        ),
                                        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                    ),
                                    billboard=True,
                                    font_size=12.0,
                                    scale_invariant=True,
                                    color=marker_color,
                                    text=f"{side[0].upper()} g={grip_m * 1000.0:.0f}mm |F|={f_norm:.1f}N",
                                )
                            ],
                        )
                    )

                if entities:
                    scene_channel.log(SceneUpdate(entities=entities), log_time=ts_ns)

                # 4. Raw & compensated wrist force channels (N + asinh).
                raw_f6 = (
                    np.zeros(6, dtype=np.float64) if payload.raw_force_6d is None else payload.raw_force_6d
                )
                force_left_channel.log(
                    {
                        "step": payload.step,
                        "raw_n": _vec3_norm_dict(raw_f6[0:3]),
                        "comp_sensor_n": _vec3_norm_dict(payload.comp_sensor_force_6d[0:3]),
                        "comp_base_n": _vec3_norm_dict(payload.comp_base_force_6d[0:3]),
                        "asinh": _vec3_dict(payload.asinh_force_6d[0:3]),
                        "tf_ok": payload.left_eef_pose is not None,
                        "tare_count": int(payload.tare_counts_lr[0]),
                    },
                    log_time=ts_ns,
                )
                force_right_channel.log(
                    {
                        "step": payload.step,
                        "raw_n": _vec3_norm_dict(raw_f6[3:6]),
                        "comp_sensor_n": _vec3_norm_dict(payload.comp_sensor_force_6d[3:6]),
                        "comp_base_n": _vec3_norm_dict(payload.comp_base_force_6d[3:6]),
                        "asinh": _vec3_dict(payload.asinh_force_6d[3:6]),
                        "tf_ok": payload.right_eef_pose is not None,
                        "tare_count": int(payload.tare_counts_lr[1]),
                    },
                    log_time=ts_ns,
                )

                # 5. Robot state, target action, applied action, and safety telemetry.
                state_msg: dict[str, Any] = {"step": payload.step}
                for idx, name in enumerate(ACTION_NAMES_23[:16]):
                    state_msg[name] = _safe_float(payload.measured_16d[idx])
                state_msg["left_gripper_effort"] = _safe_float(payload.gripper_efforts_lr[0])
                state_msg["right_gripper_effort"] = _safe_float(payload.gripper_efforts_lr[1])
                state_channel.log(state_msg, log_time=ts_ns)

                target_msg: dict[str, Any] = {"step": payload.step}
                for idx, name in enumerate(ACTION_NAMES_23[:16]):
                    target_msg[name] = _safe_float(payload.target_16d[idx])
                if payload.decoded_anchor is not None:
                    anc = payload.decoded_anchor
                    target_msg["anchor_x"] = _safe_float(anc.anchor_xyz[0])
                    target_msg["anchor_y"] = _safe_float(anc.anchor_xyz[1])
                    target_msg["anchor_z"] = _safe_float(anc.anchor_xyz[2])
                    target_msg["anchor_dx"] = _safe_float(anc.anchor_size[0])
                    target_msg["anchor_dy"] = _safe_float(anc.anchor_size[1])
                    target_msg["anchor_dz"] = _safe_float(anc.anchor_size[2])
                    target_msg["anchor_active"] = _safe_float(anc.anchor_active_score)
                target_channel.log(target_msg, log_time=ts_ns)

                if payload.applied_16d is not None:
                    applied_msg: dict[str, Any] = {"step": payload.step}
                    for idx, name in enumerate(ACTION_NAMES_23[:16]):
                        applied_msg[name] = _safe_float(payload.applied_16d[idx])
                    applied_channel.log(applied_msg, log_time=ts_ns)

                res = payload.safety_result
                if res is not None:
                    left_hold = bool(res.left_gripper_plan and res.left_gripper_plan.stall_hold_active)
                    right_hold = bool(res.right_gripper_plan and res.right_gripper_plan.stall_hold_active)
                    left_quiet = bool(res.left_gripper_plan and res.left_gripper_plan.quiet_skipped)
                    right_quiet = bool(res.right_gripper_plan and res.right_gripper_plan.quiet_skipped)
                    safety_msg = {
                        "step": payload.step,
                        "dry_run": payload.dry_run,
                        "phase": str(res.phase),
                        "gripper_mode": payload.gripper_mode,
                        "send_left_gripper": bool(res.send_left_gripper),
                        "send_right_gripper": bool(res.send_right_gripper),
                        "gripper_hold_left": left_hold,
                        "gripper_hold_right": right_hold,
                        "gripper_quiet_left": left_quiet,
                        "gripper_quiet_right": right_quiet,
                        "max_target_gap_rad": _safe_float(res.max_target_gap_rad),
                        "max_cmd_delta_rad": _safe_float(res.max_cmd_delta_rad),
                        "max_tracking_lead_rad": _safe_float(res.max_tracking_lead_rad),
                        "hit_soft_limit": bool(res.hit_soft_limit),
                        "hit_velocity_limit": bool(res.hit_velocity_limit),
                        "hit_tracking_lead_clamp": bool(res.hit_tracking_lead_clamp),
                        "consecutive_lead_clamps": int(res.consecutive_lead_clamps),
                        "hit_soft_force_limit": bool(res.hit_soft_force_limit),
                        "consecutive_force_violations": int(res.consecutive_force_violations),
                        "hit_anchor_hold": bool(res.hit_anchor_hold),
                        "consecutive_anchor_inactive": int(res.consecutive_anchor_inactive),
                        "left_force_norm_n": _safe_float(res.left_force_norm_n),
                        "right_force_norm_n": _safe_float(res.right_force_norm_n),
                        "safety_violation": str(payload.safety_violation),
                    }
                else:
                    safety_msg = {
                        "step": payload.step,
                        "dry_run": payload.dry_run,
                        "phase": "safety_violation",
                        "gripper_mode": payload.gripper_mode,
                        "send_left_gripper": False,
                        "send_right_gripper": False,
                        "gripper_hold_left": False,
                        "gripper_hold_right": False,
                        "gripper_quiet_left": False,
                        "gripper_quiet_right": False,
                        "max_target_gap_rad": 0.0,
                        "max_cmd_delta_rad": 0.0,
                        "max_tracking_lead_rad": 0.0,
                        "hit_soft_limit": False,
                        "hit_velocity_limit": False,
                        "hit_tracking_lead_clamp": False,
                        "consecutive_lead_clamps": 0,
                        "hit_soft_force_limit": False,
                        "consecutive_force_violations": 0,
                        "hit_anchor_hold": False,
                        "consecutive_anchor_inactive": 0,
                        "left_force_norm_n": _safe_float(np.linalg.norm(payload.comp_sensor_force_6d[0:3])),
                        "right_force_norm_n": _safe_float(np.linalg.norm(payload.comp_sensor_force_6d[3:6])),
                        "safety_violation": str(payload.safety_violation),
                    }
                safety_channel.log(safety_msg, log_time=ts_ns)

                self._written_frames += 1
        except BaseException as exc:
            self._writer_error = exc
            logger.exception("[GalbotMcapRecorder] Background MCAP writer failed")
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    logger.exception("[GalbotMcapRecorder] Failed to finalize MCAP file %s", self.path)
