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

"""Reference Python client & offline dataset replay benchmark for Pi0.5 rtc_trained serving.

1. Start the server on the GPU host (localhost-only Zenoh):
   CUDA_VISIBLE_DEVICES=1 bash scripts/launch_pi05_parcel_sorting_server.sh

2. On an external robot host, open an SSH tunnel:
   ssh -N -L 7447:127.0.0.1:7447 <user>@<gpu-host>

3. Run offline dataset replay benchmark (connects over Zenoh 127.0.0.1:7447 at 30 Hz):
   python -B examples/remote_inference/parcel_sorting_client_example.py \
     --replay-dataset /mnt/data3/jiangxirui/datasets/views/parcel_sorting_left_conveyor_v1_view_22s_23a_rgbd \
     --episode 23 --max-steps 180
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.remote_inference.parcel_sorting_client import (
    DEFAULT_DEPLOYMENT,
    DEFAULT_ENDPOINT,
    DEFAULT_SEMANTICS,
    DEFAULT_TASK,
    DecodedParcelAction,
    ParcelSortingRemoteClient,
)


def _tensor_to_hwc_uint8(img) -> np.ndarray:
    arr = img.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def run_dataset_replay(args: argparse.Namespace) -> None:
    ds_root = Path(args.replay_dataset).resolve()
    ds = LeRobotDataset(
        repo_id=f"local/{ds_root.name}",
        root=str(ds_root),
        episodes=[args.episode],
    )
    n_frames = min(len(ds), int(args.max_steps))
    print(f"Loaded episode {args.episode} ({len(ds)} frames); replaying {n_frames} ticks @ {args.fps:.1f} Hz")

    period_s = 1.0 / args.fps
    arm_errs: list[float] = []
    grip_errs: list[float] = []
    anchor_errs_cm: list[float] = []
    active_hits = 0
    active_total = 0
    holds = 0
    dispatched = 0

    with ParcelSortingRemoteClient(
        endpoint=args.endpoint,
        deployment=args.deployment,
        semantics=args.semantics,
        mode=args.mode,
        task=args.task,
        refill_seconds=args.refill_seconds,
        max_observation_age_s=args.max_observation_age_s,
        encoding=args.encoding,
        jpeg_quality=args.jpeg_quality,
        action_fps=args.fps,
    ) as client:
        for idx in range(n_frames):
            t_tick = time.monotonic()
            sample = ds[idx]
            head_rgb = _tensor_to_hwc_uint8(sample["observation.images.head_left"])
            left_rgb = _tensor_to_hwc_uint8(sample["observation.images.left_arm"])
            right_rgb = _tensor_to_hwc_uint8(sample["observation.images.right_arm"])
            state_22d = sample["observation.state"].detach().cpu().numpy().astype(np.float32)
            gt_action = sample["action"].detach().cpu().numpy().astype(np.float32)

            client.submit_observation(
                head_rgb=head_rgb,
                left_wrist_rgb=left_rgb,
                right_wrist_rgb=right_rgb,
                state_22d=state_22d,
                capture_time=t_tick,
            )

            def _on_send(act: DecodedParcelAction) -> None:
                nonlocal dispatched, active_hits, active_total
                dispatched += 1
                arm_idx = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
                arm_errs.append(float(np.mean(np.abs(act.robot_action_16d[arm_idx] - gt_action[arm_idx]))))
                grip_errs.append(float(np.mean(np.abs(act.robot_action_16d[[7, 15]] - gt_action[[7, 15]])) * 1000.0))
                gt_active = bool(gt_action[22] >= 0.5)
                active_total += 1
                if act.anchor_active == gt_active:
                    active_hits += 1
                if gt_active:
                    anchor_errs_cm.append(float(np.linalg.norm(act.anchor_xyz - gt_action[16:19]) * 100.0))

            def _on_hold() -> None:
                nonlocal holds
                holds += 1

            # Wait briefly on startup until the first async chunk arrives.
            if dispatched == 0:
                wait_deadline = time.monotonic() + args.startup_wait_s
                while time.monotonic() < wait_deadline and not client.failed:
                    if client.dispatch(send_robot_action=_on_send, hold=_on_hold) is not None:
                        break
                    time.sleep(0.01)
            else:
                client.dispatch(send_robot_action=_on_send, hold=_on_hold)

            if client.failed:
                raise RuntimeError(f"Remote engine faulted: {client.failure_reason}")

            sleep_s = period_s - (time.monotonic() - t_tick)
            if sleep_s > 0:
                time.sleep(sleep_s)

        turnarounds = list(client.engine.runtime.turnarounds)
        if not turnarounds and client.engine.runtime._initial_turnaround > 0:
            turnarounds = [client.engine.runtime._initial_turnaround]
        print("\n=== Remote rtc_trained Replay Summary ===")
        print(f"Ticks={n_frames} | Dispatched={dispatched} | Holds={holds} | Completed RPCs={client.engine.runtime._completed}")
        if turnarounds:
            arr = np.array(turnarounds, dtype=np.float64) * 1000.0
            print(
                f"End-to-end RTT (ms): p50={np.percentile(arr, 50):.1f}  p95={np.percentile(arr, 95):.1f}  "
                f"max={arr.max():.1f}  mean={arr.mean():.1f}"
            )
        if arm_errs:
            print(
                f"Open-loop replay MAE: arm={np.mean(arm_errs):.4f} rad | "
                f"gripper={np.mean(grip_errs):.2f} mm | "
                f"anchor_xyz={np.mean(anchor_errs_cm) if anchor_errs_cm else float('nan'):.2f} cm | "
                f"anchor_active_acc={active_hits}/{active_total} ({100.0 * active_hits / max(1, active_total):.1f}%)"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Pi0.5 parcel sorting Zenoh rtc_trained client / replay tool")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p.add_argument("--deployment", default=DEFAULT_DEPLOYMENT)
    p.add_argument("--semantics", default=DEFAULT_SEMANTICS)
    p.add_argument("--mode", choices=["rtc_trained", "chunk"], default="rtc_trained")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument(
        "--refill-seconds",
        type=float,
        default=1.34,
        help="Trigger next async RPC when queued playback <= refill_seconds (1.34s = 40/50 steps -> 10 steps/chunk @ 30 Hz)",
    )
    p.add_argument("--max-observation-age-s", type=float, default=3.0)
    p.add_argument("--startup-wait-s", type=float, default=15.0)
    p.add_argument("--encoding", choices=["jpeg", "raw"], default="jpeg")
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--replay-dataset", type=str, required=True, help="Local LeRobot dataset view root")
    p.add_argument("--episode", type=int, default=23)
    p.add_argument("--max-steps", type=int, default=180)
    args = p.parse_args()
    run_dataset_replay(args)


if __name__ == "__main__":
    main()
