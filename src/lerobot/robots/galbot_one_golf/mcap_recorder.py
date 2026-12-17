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

"""Lean asynchronous Foxglove MCAP recorder for Galbot G1 28D-state / 17D-chassis rollouts.

Records only the essential debugging streams off the 30 Hz control thread:
- ``/camera/{head_left,left_arm,right_arm}/compressed`` (``foxglove.CompressedImage``)
- ``/robot/state`` (JSON: 28D named dual-arm/gripper + raw 12D wrist F/T)
- ``/robot/action_target`` (JSON: 17D named policy targets)
- ``/robot/action_applied`` (JSON: 17D named safety-filtered commands)
- ``/robot/safety`` (JSON: phase, safety flags, raw wrist-force norms, chassis wz, violation text)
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

from .config_galbot_one_golf import ACTION_NAMES_17, CAMERA_NAMES, STATE_NAMES_28
from .safety import CHASSIS_WZ_INDEX, SafetyFilterResult

logger = logging.getLogger(__name__)

_STOP_SENTINEL = object()

_STATE_28_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.State28D",
    "properties": {"step": {"type": "integer"}, **{n: {"type": "number"} for n in STATE_NAMES_28}},
}

_ACTION_17_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.Action17D",
    "properties": {"step": {"type": "integer"}, **{n: {"type": "number"} for n in ACTION_NAMES_17}},
}

_SAFETY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.SafetyDiagnostics",
    "properties": {
        "step": {"type": "integer"},
        "dry_run": {"type": "boolean"},
        "phase": {"type": "string"},
        "max_target_gap_rad": {"type": "number"},
        "max_cmd_delta_rad": {"type": "number"},
        "max_tracking_lead_rad": {"type": "number"},
        "hit_soft_limit": {"type": "boolean"},
        "hit_velocity_limit": {"type": "boolean"},
        "hit_tracking_lead_clamp": {"type": "boolean"},
        "hit_chassis_limit": {"type": "boolean"},
        "gripper_hold_left": {"type": "boolean"},
        "gripper_hold_right": {"type": "boolean"},
        "raw_force_norm_left_n": {"type": "number"},
        "raw_force_norm_right_n": {"type": "number"},
        "chassis_wz_target": {"type": "number"},
        "chassis_wz_applied": {"type": "number"},
        "safety_violation": {"type": "string"},
    },
}


def detect_compressed_image_format(data: bytes) -> str | None:
    """Detect JPEG or PNG from magic bytes."""
    if len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF:
        return "jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


@dataclass(frozen=True)
class McapTickPayload:
    """Immutable per-tick snapshot queued from the 30 Hz control loop to the MCAP writer thread."""

    ts_ns: int
    step: int
    dry_run: bool
    state_28d: np.ndarray  # float64[28]
    target_17d: np.ndarray  # float64[17]
    applied_17d: np.ndarray | None  # float64[17] or None on pre-dispatch safety violation
    raw_force_norm_lr_n: tuple[float, float]
    safety_result: SafetyFilterResult | None
    safety_violation: str = ""
    raw_camera_bytes: dict[str, bytes] | None = None
    model_images_rgb: dict[str, np.ndarray] | None = None


class GalbotMcapRecorder:
    """Non-blocking background Foxglove MCAP writer (imports ``foxglove`` lazily on init)."""

    def __init__(
        self,
        path: str | Path,
        *,
        image_mode: Literal["raw", "model_input", "both"] = "model_input",
        jpeg_quality: int = 85,
        queue_maxsize: int = 120,
    ) -> None:
        if image_mode not in {"raw", "model_input", "both"}:
            raise ValueError(f"Unsupported mcap image_mode {image_mode!r}")
        try:
            import foxglove  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "MCAP recording requires 'foxglove-sdk'. Install with: pip install 'foxglove-sdk>=0.25.1,<0.33.0'"
            ) from exc

        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.image_mode = image_mode
        self.jpeg_quality = int(jpeg_quality)

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._closed = False
        self._lock = threading.Lock()
        self._written_frames = 0
        self._dropped_frames = 0
        self._writer_error: BaseException | None = None
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._thread = threading.Thread(target=self._writer_loop, name="galbot-mcap-writer", daemon=True)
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
        """Enqueue a tick without blocking the 30 Hz control thread."""
        if self._closed or self._writer_error is not None:
            return False
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 30 == 0:
                logger.warning(
                    "[GalbotMcapRecorder] Queue full; dropped %d frame(s) to preserve 30 Hz loop",
                    self._dropped_frames,
                )
            return False

    def close(self, timeout_s: float = 10.0) -> None:
        """Drain queued frames, finalize MCAP summary/footer, and close the file."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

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
            logger.warning("[GalbotMcapRecorder] Writer thread did not exit within %.1fs", timeout_s)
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
        from foxglove.channels import CompressedImageChannel
        from foxglove.messages import CompressedImage, Timestamp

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

            state_ch = foxglove.Channel(
                "/robot/state", schema=_STATE_28_SCHEMA, message_encoding="json", context=ctx
            )
            target_ch = foxglove.Channel(
                "/robot/action_target", schema=_ACTION_17_SCHEMA, message_encoding="json", context=ctx
            )
            applied_ch = foxglove.Channel(
                "/robot/action_applied", schema=_ACTION_17_SCHEMA, message_encoding="json", context=ctx
            )
            safety_ch = foxglove.Channel(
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

        try:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    break
                payload: McapTickPayload = item
                ts_ns = int(payload.ts_ns)
                ts_msg = Timestamp(sec=ts_ns // 1_000_000_000, nsec=ts_ns % 1_000_000_000)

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
                                    timestamp=ts_msg, frame_id=f"{cam_name}_camera", data=raw_bytes, format=fmt
                                ),
                                log_time=ts_ns,
                            )

                if payload.model_images_rgb:
                    for cam_name, ch in cam_model_channels.items():
                        rgb = payload.model_images_rgb.get(cam_name)
                        if rgb is None:
                            continue
                        ch.log(
                            CompressedImage(
                                timestamp=ts_msg,
                                frame_id=f"{cam_name}_camera",
                                data=self._encode_rgb_jpeg(rgb),
                                format="jpeg",
                            ),
                            log_time=ts_ns,
                        )

                state_ch.log(
                    {
                        "step": payload.step,
                        **{n: _safe_float(payload.state_28d[i]) for i, n in enumerate(STATE_NAMES_28)},
                    },
                    log_time=ts_ns,
                )
                target_ch.log(
                    {
                        "step": payload.step,
                        **{n: _safe_float(payload.target_17d[i]) for i, n in enumerate(ACTION_NAMES_17)},
                    },
                    log_time=ts_ns,
                )
                if payload.applied_17d is not None:
                    applied_ch.log(
                        {
                            "step": payload.step,
                            **{n: _safe_float(payload.applied_17d[i]) for i, n in enumerate(ACTION_NAMES_17)},
                        },
                        log_time=ts_ns,
                    )

                res = payload.safety_result
                if res is not None:
                    safety_msg = {
                        "step": payload.step,
                        "dry_run": payload.dry_run,
                        "phase": str(res.phase),
                        "max_target_gap_rad": _safe_float(res.max_target_gap_rad),
                        "max_cmd_delta_rad": _safe_float(res.max_cmd_delta_rad),
                        "max_tracking_lead_rad": _safe_float(res.max_tracking_lead_rad),
                        "hit_soft_limit": bool(res.hit_soft_limit),
                        "hit_velocity_limit": bool(res.hit_velocity_limit),
                        "hit_tracking_lead_clamp": bool(res.hit_tracking_lead_clamp),
                        "hit_chassis_limit": bool(res.hit_chassis_limit),
                        "gripper_hold_left": bool(res.left_gripper_plan.stall_hold_active),
                        "gripper_hold_right": bool(res.right_gripper_plan.stall_hold_active),
                        "raw_force_norm_left_n": _safe_float(res.raw_force_norm_lr_n[0]),
                        "raw_force_norm_right_n": _safe_float(res.raw_force_norm_lr_n[1]),
                        "chassis_wz_target": _safe_float(payload.target_17d[CHASSIS_WZ_INDEX]),
                        "chassis_wz_applied": _safe_float(res.chassis_wz),
                        "safety_violation": str(payload.safety_violation),
                    }
                else:
                    safety_msg = {
                        "step": payload.step,
                        "dry_run": payload.dry_run,
                        "phase": "safety_violation",
                        "max_target_gap_rad": 0.0,
                        "max_cmd_delta_rad": 0.0,
                        "max_tracking_lead_rad": 0.0,
                        "hit_soft_limit": False,
                        "hit_velocity_limit": False,
                        "hit_tracking_lead_clamp": False,
                        "hit_chassis_limit": False,
                        "gripper_hold_left": False,
                        "gripper_hold_right": False,
                        "raw_force_norm_left_n": _safe_float(payload.raw_force_norm_lr_n[0]),
                        "raw_force_norm_right_n": _safe_float(payload.raw_force_norm_lr_n[1]),
                        "chassis_wz_target": _safe_float(payload.target_17d[CHASSIS_WZ_INDEX]),
                        "chassis_wz_applied": 0.0,
                        "safety_violation": str(payload.safety_violation),
                    }
                safety_ch.log(safety_msg, log_time=ts_ns)
                self._written_frames += 1
        except BaseException as exc:
            self._writer_error = exc
            logger.exception("[GalbotMcapRecorder] Background MCAP writer failed")
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    logger.exception("[GalbotMcapRecorder] Failed to close MCAP file %s", self.path)
