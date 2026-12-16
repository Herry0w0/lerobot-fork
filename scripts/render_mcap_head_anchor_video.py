#!/usr/bin/env python3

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

"""Render 2D visual-anchor verification videos on the Galbot G1 head_left camera from MCAP logs.

Projects each frame's real-time 3D policy anchor (``/policy/anchor`` in ``base_link``) and
optional dual-arm TCP positions (``/tf/eef_pose``) onto ``/camera/head_left/compressed`` using
the Galbot G1 rectified pinhole intrinsics and URDF + static head-camera extrinsics, handling
both native ``480x640`` (``raw``) and ``224x224`` letterboxed (``model_input``) MCAP streams.

Examples:
  # Convert the 5 longest MCAP recordings in logs/exp_01 to H.264 MP4 videos:
  python scripts/render_mcap_head_anchor_video.py logs/exp_01 --top-k 5

  # Convert specific MCAP file(s) to a custom output folder:
  python scripts/render_mcap_head_anchor_video.py \
    logs/exp_01/galbot_g1_parcel_sorting_pi05_rtc_trained_30hz_ema22k_live_20261214_174728.mcap \
    --output-dir logs/exp_01/anchor_videos
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Rectified 640x480 pinhole intrinsics read from Galbot G1 HEAD_LEFT_CAMERA
# (head_left_camera_color_optical_frame, do_rectify=True, D=[0, 0, 0, 0]).
DEFAULT_RAW_WIDTH = 640
DEFAULT_RAW_HEIGHT = 480
DEFAULT_K_640X480 = np.array(
    [
        [294.48769014321886, 0.0, 301.07264023948505],
        [0.0, 294.52540371806106, 213.9832814041296],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Static transform T_{head_end_effector_mount_link -> head_left_camera_color_optical_frame}
# read from GalbotSDK TF tree on Galbot G1.
DEFAULT_HEAD_MOUNT_TO_CAM_POS = np.array(
    [0.08178713851758718, -0.05024066420553008, 0.029623488289351102],
    dtype=np.float64,
)
DEFAULT_HEAD_MOUNT_TO_CAM_QUAT_XYZW = np.array(
    [-0.09612322198951169, 0.7003899229094506, 0.09644112537765896, 0.7006521186845435],
    dtype=np.float64,
)

# Parcel-sorting fixed leg & head start pose (matching config_galbot_one_golf.py).
DEFAULT_LEG_JOINTS = (0.7068, 1.9138, 1.3607, -0.0002, 0.0)
DEFAULT_HEAD_JOINTS = (-0.0006, 0.4936)

# Fallback T_{base_link -> head_left_camera_color_optical_frame} computed from galbot_one_golf.urdf
# at DEFAULT_LEG_JOINTS + DEFAULT_HEAD_JOINTS (used when URDF file is unavailable).
FALLBACK_T_BASE_CAM = np.array(
    [
        [-0.00084540, -0.79589365, 0.60543587, 0.25296902],
        [-0.99999954, 0.00094996, -0.00014756, 0.02954682],
        [-0.00045770, -0.60543571, -0.79589408, 1.48110661],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_CUBE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_REQUIRED_TOPICS = (
    "/camera/head_left/compressed",
    "/policy/anchor",
    "/tf/eef_pose",
    "/wrist_force/left",
    "/wrist_force/right",
    "/robot/state",
    "/robot/action_target",
    "/robot/action_applied",
    "/robot/safety",
)


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rpy_to_rotmat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _axis_angle_rotmat(axis: np.ndarray, theta: float) -> np.ndarray:
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis / n
    c, s = math.cos(theta), math.sin(theta)
    omc = 1.0 - c
    return np.array(
        [
            [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
            [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
            [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
        ],
        dtype=np.float64,
    )


def _make_tf(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = pos
    return tf


def compute_t_base_cam_from_urdf(
    urdf_path: Path,
    leg_joints: tuple[float, ...] = DEFAULT_LEG_JOINTS,
    head_joints: tuple[float, ...] = DEFAULT_HEAD_JOINTS,
) -> np.ndarray:
    """Compute ``T_{base_link -> head_left_camera_color_optical_frame}`` via URDF FK."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints_by_child: dict[str, tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray]] = {}
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        jtype = joint.attrib["type"]
        parent = joint.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = joint.find("child").attrib["link"]  # type: ignore[union-attr]
        orig = joint.find("origin")
        xyz = np.zeros(3, dtype=np.float64)
        rpy = np.zeros(3, dtype=np.float64)
        if orig is not None:
            if "xyz" in orig.attrib:
                xyz = np.array([float(v) for v in orig.attrib["xyz"].split()], dtype=np.float64)
            if "rpy" in orig.attrib:
                rpy = np.array([float(v) for v in orig.attrib["rpy"].split()], dtype=np.float64)
        ax_el = joint.find("axis")
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if ax_el is not None and "xyz" in ax_el.attrib:
            axis = np.array([float(v) for v in ax_el.attrib["xyz"].split()], dtype=np.float64)
        joints_by_child[child] = (name, jtype, parent, xyz, rpy, axis)

    joint_angles: dict[str, float] = {f"leg_joint{i + 1}": float(q) for i, q in enumerate(leg_joints)}
    joint_angles.update({f"head_joint{i + 1}": float(q) for i, q in enumerate(head_joints)})

    chain = []
    cur = "head_end_effector_mount_link"
    while cur != "base_link":
        info = joints_by_child[cur]
        chain.append(info)
        cur = info[2]
    chain.reverse()

    t_base_head = np.eye(4, dtype=np.float64)
    for name, jtype, _, xyz, rpy, axis in chain:
        t_base_head = t_base_head @ _make_tf(_rpy_to_rotmat(*rpy), xyz)
        if jtype in ("revolute", "continuous"):
            t_base_head = t_base_head @ _make_tf(
                _axis_angle_rotmat(axis, joint_angles.get(name, 0.0)), np.zeros(3)
            )
        elif jtype == "prismatic":
            t_base_head = t_base_head @ _make_tf(np.eye(3), axis * joint_angles.get(name, 0.0))

    t_head_cam = _make_tf(
        _quat_xyzw_to_rotmat(DEFAULT_HEAD_MOUNT_TO_CAM_QUAT_XYZW),
        DEFAULT_HEAD_MOUNT_TO_CAM_POS,
    )
    return t_base_head @ t_head_cam


def resolve_mcap_binary(user_bin: str | None = None) -> str:
    """Find the ``mcap`` CLI executable."""
    if user_bin:
        p = Path(user_bin).expanduser()
        if p.is_file():
            return str(p)
        found = shutil.which(user_bin)
        if found:
            return found
        raise FileNotFoundError(f"Specified mcap binary not found: {user_bin}")

    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root.parent / "tools" / "mcap",
        repo_root / "tools" / "mcap",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    found = shutil.which("mcap")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate the 'mcap' CLI binary. Pass --mcap-bin /path/to/mcap."
    )


def resolve_urdf_path(user_urdf: str | None = None) -> Path | None:
    if user_urdf:
        p = Path(user_urdf).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"URDF file not found: {user_urdf}")
        return p
    repo_root = Path(__file__).resolve().parents[1]
    cand = repo_root.parent / "galbot_one_golf_description" / "urdf" / "galbot_one_golf.urdf"
    return cand if cand.is_file() else None


def probe_mcap_summary(mcap_bin: str, mcap_path: Path) -> tuple[float, int]:
    """Return ``(duration_s, head_left_frames)`` via ``mcap info``."""
    out = subprocess.check_output([mcap_bin, "info", str(mcap_path)], text=True, stderr=subprocess.STDOUT)
    duration_s = 0.0
    frames = 0
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("duration:"):
            val = s.split(":", 1)[1].strip()
            if val.endswith("ms"):
                duration_s = float(val[:-2]) / 1000.0
            elif val.endswith("s"):
                duration_s = float(val[:-1])
        elif "/camera/head_left/compressed" in s:
            parts = s.split()
            for idx, tok in enumerate(parts):
                if tok == "msgs" and idx > 0:
                    frames = int(parts[idx - 1])
                    break
    return duration_s, frames


def project_base_points(
    pts_base: np.ndarray,
    t_cam_base: np.ndarray,
    k_raw: np.ndarray,
    img_h: int,
    img_w: int,
    raw_h: int = DEFAULT_RAW_HEIGHT,
    raw_w: int = DEFAULT_RAW_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points in ``base_link`` onto ``(img_h, img_w)`` pixel coords (handles letterbox)."""
    pts = np.atleast_2d(np.asarray(pts_base, dtype=np.float64))
    pts_cam = (t_cam_base[:3, :3] @ pts.T).T + t_cam_base[:3, 3]
    z = pts_cam[:, 2]
    safe_z = np.where(z > 1e-4, z, 1e-4)
    uv_raw = (k_raw @ (pts_cam / safe_z[:, None]).T).T[:, :2]

    if (img_h, img_w) == (raw_h, raw_w):
        return uv_raw, z

    # Exact inverse of lerobot.remote_inference.parcel_sorting_client.letterbox_resize_pad_uint8
    ratio = max(raw_w / img_w, raw_h / img_h)
    resized_h = int(raw_h / ratio)
    resized_w = int(raw_w / ratio)
    pad_h0 = (img_h - resized_h) // 2
    pad_w0 = (img_w - resized_w) // 2

    uv = np.empty_like(uv_raw)
    uv[:, 0] = uv_raw[:, 0] * (resized_w / raw_w) + pad_w0
    uv[:, 1] = uv_raw[:, 1] * (resized_h / raw_h) + pad_h0
    return uv, z


class _VideoSink:
    """H.264 MP4 encoder via ffmpeg stdin pipe, with OpenCV mp4v fallback."""

    def __init__(self, out_path: Path, width: int, height: int, fps: float) -> None:
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg")
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.backend = "opencv"

        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}",
                "-r", f"{fps:.3f}",
                "-i", "-",
                "-an",
                "-vcodec", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(out_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.backend = "ffmpeg(libx264)"
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame_bgr.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc} while encoding {self.out_path}")
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _draw_corner_bbox(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    tick = max(8, min(20, (x2 - x1) // 5, (y2 - y1) // 5))
    t2 = thickness + 2
    for cx, cy, dx, dy in (
        (x1, y1, tick, tick),
        (x2, y1, -tick, tick),
        (x1, y2, tick, -tick),
        (x2, y2, -tick, -tick),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx, cy), color, t2, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy), color, t2, cv2.LINE_AA)


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.52,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 6, 4
    cv2.rectangle(canvas, (x, y - th - pad_y), (x + tw + 2 * pad_x, y + baseline + pad_y), bg_color, -1)
    cv2.putText(canvas, text, (x + pad_x, y), font, font_scale, fg_color, 1, cv2.LINE_AA)
    return x + tw + 2 * pad_x


def render_frame(
    img_bgr: np.ndarray,
    tick: dict[str, Any],
    *,
    frame_idx: int,
    total_frames: int,
    rel_time_s: float,
    t_cam_base: np.ndarray,
    k_raw: np.ndarray,
    scale: int,
    draw_3d_wireframe: bool,
    draw_tcp: bool,
    anchor_trail: collections.deque[tuple[int, int, bool]],
) -> np.ndarray:
    """Render one annotated BGR video frame with 2D Anchor projection & telemetry HUD."""
    raw_h, raw_w = img_bgr.shape[:2]
    is_letterbox_sq = (raw_h == raw_w) and (img_bgr[:10].mean() < 2.0)

    if is_letterbox_sq:
        vis = cv2.resize(img_bgr, (raw_w * scale, raw_h * scale), interpolation=cv2.INTER_CUBIC)
        y_offset = 0
        # Darken top & bottom letterbox bars slightly so HUD text always has clean contrast.
        bar_h = int(round(((raw_h - int(DEFAULT_RAW_HEIGHT / max(DEFAULT_RAW_WIDTH / raw_w, DEFAULT_RAW_HEIGHT / raw_h))) // 2) * scale))
        vis[:bar_h, :] = (18, 18, 22)
        vis[vis.shape[0] - bar_h :, :] = (18, 18, 22)
    else:
        bar_h = 76
        scaled = (
            img_bgr
            if scale == 1
            else cv2.resize(img_bgr, (raw_w * scale, raw_h * scale), interpolation=cv2.INTER_CUBIC)
        )
        vis = np.full((scaled.shape[0] + 2 * bar_h, scaled.shape[1], 3), (18, 18, 22), dtype=np.uint8)
        vis[bar_h : bar_h + scaled.shape[0], :] = scaled
        y_offset = bar_h

    H, W = vis.shape[:2]

    def to_canvas_xy(uv: np.ndarray) -> tuple[int, int]:
        return (int(round(uv[0] * scale)), int(round(uv[1] * scale)) + y_offset)

    anc = tick.get("/policy/anchor")
    eef = tick.get("/tf/eef_pose")
    f_left = tick.get("/wrist_force/left")
    f_right = tick.get("/wrist_force/right")
    state = tick.get("/robot/state")
    target = tick.get("/robot/action_target")
    applied = tick.get("/robot/action_applied")
    safety = tick.get("/robot/safety")

    # 1. Draw fading anchor center trail (reveals phantom anchor teleports/oscillation at a glance).
    if len(anchor_trail) >= 2:
        pts_list = list(anchor_trail)
        for idx in range(1, len(pts_list)):
            x0, y0, _ = pts_list[idx - 1]
            x1, y1, act1 = pts_list[idx]
            alpha = idx / len(pts_list)
            c = (
                (int(30 * alpha), int(220 * alpha), int(60 * alpha))
                if act1
                else (int(40 * alpha), int(60 * alpha), int(235 * alpha))
            )
            cv2.line(vis, (x0, y0), (x1, y1), c, max(1, int(round(2 * alpha))), cv2.LINE_AA)

    # 2. Project & draw 2D Anchor bbox (+ optional 3D cube wireframe) onto head_left camera.
    if anc is not None:
        ax, ay, az = float(anc["x"]), float(anc["y"]), float(anc["z"])
        dx = max(0.01, abs(float(anc["dx"])))
        dy = max(0.01, abs(float(anc["dy"])))
        dz = max(0.01, abs(float(anc["dz"])))
        is_active = bool(anc["active"])
        score = float(anc["active_score"])

        corners = np.array(
            [
                [ax + sx * dx, ay + sy * dy, az + sz * dz]
                for sx in (-0.5, 0.5)
                for sy in (-0.5, 0.5)
                for sz in (-0.5, 0.5)
            ],
            dtype=np.float64,
        )
        uv_corners, z_corners = project_base_points(corners, t_cam_base, k_raw, raw_h, raw_w)
        uv_center, z_center = project_base_points(np.array([[ax, ay, az]]), t_cam_base, k_raw, raw_h, raw_w)

        box_col = (55, 235, 75) if is_active else (55, 70, 250)
        wire_col = (0, 225, 255) if is_active else (60, 120, 255)

        if np.all(z_corners > 0.05):
            px_corners = np.array([to_canvas_xy(pt) for pt in uv_corners], dtype=np.int32)
            u_min = int(np.clip(px_corners[:, 0].min(), 0, W - 1))
            u_max = int(np.clip(px_corners[:, 0].max(), 0, W - 1))
            v_min = int(np.clip(px_corners[:, 1].min(), y_offset, H - 1))
            v_max = int(np.clip(px_corners[:, 1].max(), y_offset, H - 1))

            if draw_3d_wireframe:
                for i, j in _CUBE_EDGES:
                    cv2.line(
                        vis,
                        (int(px_corners[i, 0]), int(px_corners[i, 1])),
                        (int(px_corners[j, 0]), int(px_corners[j, 1])),
                        wire_col,
                        1,
                        cv2.LINE_AA,
                    )

            _draw_corner_bbox(vis, u_min, v_min, u_max, v_max, box_col, thickness=2)

            cu, cv_ = to_canvas_xy(uv_center[0])
            if 0 <= cu < W and 0 <= cv_ < H:
                anchor_trail.append((cu, cv_, is_active))
                cv2.circle(vis, (cu, cv_), 5, box_col, -1, cv2.LINE_AA)
                cv2.circle(vis, (cu, cv_), 7, (0, 0, 0), 1, cv2.LINE_AA)

            tag = f"Anchor {'ON' if is_active else 'OFF'} {score:.2f} | z={az:.2f}m"
            label_y = max(bar_h + 18, v_min - 6)
            _draw_label_pill(
                vis,
                tag,
                max(2, min(u_min, W - 210)),
                label_y,
                (20, 115, 30) if is_active else (30, 35, 165),
                font_scale=0.45,
            )

    # 3. Project & draw left/right TCP markers for immediate hand-vs-anchor visual verification.
    if draw_tcp and eef is not None:
        fl_norm = float(f_left["comp_sensor_n"]["norm"]) if f_left else 0.0
        fr_norm = float(f_right["comp_sensor_n"]["norm"]) if f_right else 0.0
        for label, ok_key, tcp_key, f_norm, default_col in (
            ("L", "left_tf_ok", "left_tcp", fl_norm, (255, 220, 0)),
            ("R", "right_tf_ok", "right_tcp", fr_norm, (255, 110, 230)),
        ):
            if not eef.get(ok_key):
                continue
            p = np.array([eef[tcp_key]["x"], eef[tcp_key]["y"], eef[tcp_key]["z"]], dtype=np.float64)
            uv, z = project_base_points(p, t_cam_base, k_raw, raw_h, raw_w)
            if float(z[0]) <= 0.05:
                continue
            u, v = to_canvas_xy(uv[0])
            if not (0 <= u < W and 0 <= v < H):
                continue
            if f_norm >= 55.0:
                col = (40, 40, 255)
            elif f_norm >= 35.0:
                col = (0, 210, 255)
            else:
                col = default_col
            cv2.circle(vis, (u, v), 7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(vis, (u, v), 7, col, 2, cv2.LINE_AA)
            cv2.drawMarker(vis, (u, v), col, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"{label}_TCP",
                (min(W - 58, u + 9), max(bar_h + 14, v - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                col,
                1,
                cv2.LINE_AA,
            )

    # 4. Top HUD (placed cleanly in the upper dark band).
    step_num = int(safety["step"]) if safety else (frame_idx + 1)
    phase = str(safety["phase"]) if safety else "?"
    violation = str(safety.get("safety_violation", "")) if safety else ""
    x_cursor = 10
    x_cursor = _draw_label_pill(
        vis,
        f"step {step_num:04d}/{total_frames:04d}  t={rel_time_s:5.2f}s",
        x_cursor,
        28,
        (45, 50, 62),
        font_scale=0.50,
    ) + 8
    if anc is not None:
        is_active = bool(anc["active"])
        x_cursor = _draw_label_pill(
            vis,
            f"ANCHOR {'ON' if is_active else 'OFF'} ({anc['active_score']:.2f})",
            x_cursor,
            28,
            (25, 135, 40) if is_active else (35, 45, 185),
            font_scale=0.50,
        ) + 8
    phase_bg = (30, 35, 195) if violation else ((140, 90, 20) if phase != "closed_loop" else (50, 75, 115))
    _draw_label_pill(vis, phase.upper(), x_cursor, 28, phase_bg, font_scale=0.50)

    if anc is not None:
        anc_line = (
            f"Anchor(base): xyz=({anc['x']:+.3f}, {anc['y']:+.3f}, {anc['z']:+.3f})m  "
            f"size=({anc['dx']:.3f}, {anc['dy']:.3f}, {anc['dz']:.3f})m"
        )
    else:
        anc_line = "Anchor: unavailable"
    cv2.putText(vis, anc_line, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 232, 240), 1, cv2.LINE_AA)

    # 5. Bottom HUD (wrist force, TCP-Anchor Z delta, gripper state & safety flags).
    bot_y1 = H - bar_h + 26
    bot_y2 = H - bar_h + 56
    fl_n = float(f_left["comp_sensor_n"]["norm"]) if f_left else 0.0
    fr_n = float(f_right["comp_sensor_n"]["norm"]) if f_right else 0.0
    fl_fz = float(f_left["comp_base_n"]["z"]) if f_left else 0.0
    fr_fz = float(f_right["comp_base_n"]["z"]) if f_right else 0.0
    l_dz = anc.get("left_tcp_dz") if anc else None
    r_dz = anc.get("right_tcp_dz") if anc else None
    dz_str = (
        f"L={l_dz:+.3f}m R={r_dz:+.3f}m"
        if (l_dz is not None and r_dz is not None)
        else "n/a"
    )
    force_col = (80, 95, 255) if max(fl_n, fr_n) >= 55.0 else ((60, 215, 255) if max(fl_n, fr_n) >= 35.0 else (210, 230, 210))
    cv2.putText(
        vis,
        f"|F| L={fl_n:4.1f}N(Fz={fl_fz:+5.1f}) R={fr_n:4.1f}N(Fz={fr_fz:+5.1f}) | TCP-Anc dZ: {dz_str}",
        (12, bot_y1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        force_col,
        1,
        cv2.LINE_AA,
    )

    if state and target:
        lg_m, rg_m = float(state["left_arm_gripper"]) * 1000.0, float(state["right_arm_gripper"]) * 1000.0
        lg_t, rg_t = float(target["left_arm_gripper"]) * 1000.0, float(target["right_arm_gripper"]) * 1000.0
        lg_a = float(applied["left_arm_gripper"]) * 1000.0 if applied else float("nan")
        rg_a = float(applied["right_arm_gripper"]) * 1000.0 if applied else float("nan")
        grip_str = f"Grip L={lg_m:4.0f}->{lg_t:4.0f}({lg_a:4.0f})mm R={rg_m:4.0f}->{rg_t:4.0f}({rg_a:4.0f})mm"
    else:
        grip_str = "Grip: n/a"

    flags: list[str] = []
    if safety:
        if safety.get("hit_soft_limit"):
            flags.append("SOFT_LIM")
        if safety.get("hit_soft_force_limit"):
            flags.append("SOFT_FORCE")
        if safety.get("hit_anchor_hold"):
            flags.append("ANCHOR_HOLD")
        if safety.get("gripper_hold_left") or safety.get("gripper_hold_right"):
            flags.append(f"GHOLD(L{int(safety['gripper_hold_left'])}/R{int(safety['gripper_hold_right'])})")
        if violation:
            flags.append(f"VIOLATION:{violation[:42]}")
    flag_str = " | " + ",".join(flags) if flags else ""
    cv2.putText(
        vis,
        f"{grip_str}{flag_str}",
        (12, bot_y2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (90, 90, 255) if violation else (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return vis


def convert_mcap_to_video(
    mcap_path: Path,
    out_path: Path,
    *,
    mcap_bin: str,
    t_cam_base: np.ndarray,
    k_raw: np.ndarray = DEFAULT_K_640X480,
    fps: float = 30.0,
    scale: int | None = None,
    draw_3d_wireframe: bool = True,
    draw_tcp: bool = True,
    trail_len: int = 15,
) -> dict[str, Any]:
    """Stream one MCAP recording and render an annotated head_left 2D-anchor MP4 video."""
    duration_s, total_frames = probe_mcap_summary(mcap_bin, mcap_path)
    if total_frames == 0:
        raise ValueError(f"No /camera/head_left/compressed messages found in {mcap_path}")

    cmd = [
        mcap_bin,
        "cat",
        "--format",
        "ndjson",
        "--topics",
        ",".join(_REQUIRED_TOPICS),
        str(mcap_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None

    sink: _VideoSink | None = None
    trail: collections.deque[tuple[int, int, bool]] = collections.deque(maxlen=max(0, int(trail_len)))
    cur_log_time: str | None = None
    cur_tick: dict[str, Any] = {}
    first_ts_s: float | None = None
    written = 0
    active_frames = 0
    violation_frames = 0
    resolved_scale = scale

    def _parse_rfc3339_s(ts_str: str) -> float:
        # Format from mcap CLI: "2026-12-14T09:47:29.423805428Z"
        date_part, time_part = ts_str.rstrip("Z").split("T")
        hh, mm, ss_full = time_part.split(":")
        # Only need relative elapsed seconds within one rollout (< 1 hour).
        y, mo, d = (int(x) for x in date_part.split("-"))
        return (((y * 12 + mo) * 31 + d) * 86400.0) + int(hh) * 3600.0 + int(mm) * 60.0 + float(ss_full)

    def _flush_tick(log_time: str, tick: dict[str, Any]) -> None:
        nonlocal sink, first_ts_s, written, active_frames, violation_frames, resolved_scale
        cam_msg = tick.get("/camera/head_left/compressed")
        if not cam_msg or not cam_msg.get("data"):
            return
        jpg = base64.b64decode(cam_msg["data"])
        img_bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return
        ts_s = _parse_rfc3339_s(log_time)
        if first_ts_s is None:
            first_ts_s = ts_s
        rel_s = max(0.0, ts_s - first_ts_s)

        if resolved_scale is None:
            resolved_scale = 3 if img_bgr.shape[1] <= 256 else 1

        frame_vis = render_frame(
            img_bgr,
            tick,
            frame_idx=written,
            total_frames=total_frames,
            rel_time_s=rel_s,
            t_cam_base=t_cam_base,
            k_raw=k_raw,
            scale=resolved_scale,
            draw_3d_wireframe=draw_3d_wireframe,
            draw_tcp=draw_tcp,
            anchor_trail=trail,
        )
        if sink is None:
            sink = _VideoSink(out_path, frame_vis.shape[1], frame_vis.shape[0], fps=fps)
        sink.write(frame_vis)
        written += 1
        if tick.get("/policy/anchor", {}).get("active"):
            active_frames += 1
        if tick.get("/robot/safety", {}).get("safety_violation"):
            violation_frames += 1

    try:
        for line in proc.stdout:
            if not line.strip():
                continue
            rec = json.loads(line)
            lt = rec["log_time"]
            if cur_log_time is not None and lt != cur_log_time:
                _flush_tick(cur_log_time, cur_tick)
                cur_tick = {}
            cur_log_time = lt
            cur_tick[rec["topic"]] = rec["data"]
        if cur_log_time is not None and cur_tick:
            _flush_tick(cur_log_time, cur_tick)
    finally:
        if sink is not None:
            sink.close()
        stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"mcap cat failed (rc={rc}) on {mcap_path}: {stderr_txt.strip()}")

    return {
        "mcap": str(mcap_path),
        "video": str(out_path),
        "frames": written,
        "duration_s": duration_s,
        "active_frames": active_frames,
        "violation_frames": violation_frames,
        "size_mb": out_path.stat().st_size / (1024.0 * 1024.0) if out_path.exists() else 0.0,
        "encoder": sink.backend if sink is not None else "none",
    }


def collect_mcap_targets(
    inputs: list[str],
    *,
    mcap_bin: str,
    top_k: int | None,
    min_duration_s: float,
) -> list[tuple[Path, float, int]]:
    """Expand files/directories into ``[(path, duration_s, frames), ...]`` sorted longest-first."""
    raw_files: list[Path] = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_dir():
            raw_files.extend(sorted(p.glob("*.mcap")))
        elif p.is_file():
            raw_files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {item}")

    if not raw_files:
        raise FileNotFoundError(f"No .mcap files found in {inputs}")

    items: list[tuple[Path, float, int]] = []
    for f in raw_files:
        dur, n_frames = probe_mcap_summary(mcap_bin, f)
        if dur >= min_duration_s and n_frames > 0:
            items.append((f, dur, n_frames))

    items.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None and top_k > 0:
        items = items[:top_k]
    return items


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Galbot G1 rollout MCAP logs into 2D Anchor verification MP4 videos on head_left camera."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more .mcap files or directories containing .mcap recordings.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for output .mp4 videos (default: <input_dir>/anchor_videos).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="When scanning a directory, convert only the K longest recordings.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.0,
        help="Skip recordings shorter than this duration in seconds (default: 0).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output video FPS (default: 30.0).",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=None,
        help="Upscale factor for video readability (default: 3 for 224x224, 1 for 480x640).",
    )
    parser.add_argument(
        "--trail-len",
        type=int,
        default=15,
        help="Number of recent anchor center points to draw as a fading trail (0 disables; default: 15).",
    )
    parser.add_argument(
        "--no-3d-wireframe",
        action="store_true",
        help="Draw only the tight 2D enclosing Anchor rectangle without the 3D wireframe cube.",
    )
    parser.add_argument(
        "--no-tcp",
        action="store_true",
        help="Hide projected left/right gripper TCP markers.",
    )
    parser.add_argument(
        "--urdf",
        type=str,
        default=None,
        help="Optional path to galbot_one_golf.urdf (auto-detected if omitted).",
    )
    parser.add_argument(
        "--mcap-bin",
        type=str,
        default=None,
        help="Optional path to mcap CLI binary (auto-detected if omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mcap_bin = resolve_mcap_binary(args.mcap_bin)
    urdf_path = resolve_urdf_path(args.urdf)
    if urdf_path is not None:
        t_base_cam = compute_t_base_cam_from_urdf(urdf_path)
        print(f"[INFO] Computed head_left extrinsics from URDF: {urdf_path}")
    else:
        t_base_cam = FALLBACK_T_BASE_CAM
        print("[INFO] Using built-in Galbot G1 head_left extrinsics at default start pose.")
    t_cam_base = np.linalg.inv(t_base_cam)

    targets = collect_mcap_targets(
        args.inputs,
        mcap_bin=mcap_bin,
        top_k=args.top_k,
        min_duration_s=args.min_duration,
    )
    if not targets:
        print("[WARN] No matching MCAP files found.", file=sys.stderr)
        return 1

    print(f"[INFO] Rendering {len(targets)} recording(s) via {mcap_bin}:")
    for idx, (mcap_path, dur_s, n_frames) in enumerate(targets, start=1):
        if args.output_dir:
            out_dir = Path(args.output_dir).expanduser()
        else:
            out_dir = mcap_path.parent / "anchor_videos"
        out_path = out_dir / f"{mcap_path.stem}_head_anchor_2d.mp4"
        print(f"  [{idx}/{len(targets)}] {mcap_path.name} ({dur_s:.2f}s, {n_frames} frames) -> {out_path}")
        stats = convert_mcap_to_video(
            mcap_path,
            out_path,
            mcap_bin=mcap_bin,
            t_cam_base=t_cam_base,
            fps=args.fps,
            scale=args.scale,
            draw_3d_wireframe=not args.no_3d_wireframe,
            draw_tcp=not args.no_tcp,
            trail_len=args.trail_len,
        )
        print(
            f"         done: {stats['frames']} frames, active={stats['active_frames']}/{stats['frames']}, "
            f"violations={stats['violation_frames']}, size={stats['size_mb']:.2f} MB [{stats['encoder']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
