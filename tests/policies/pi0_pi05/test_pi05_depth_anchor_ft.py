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

"""Black-box acceptance & regression tests for PI0.5 block-12 metric depth supervision,
23D joint flow-matching visual anchor prediction, and 22D causal wrist-force state
(SPEC §3, §4, §6.1(3)).

STRICT GPU RULE: Run with CUDA_VISIBLE_DEVICES=7.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.policies.common.vla_utils import resize_with_pad_torch  # noqa: E402
from lerobot.policies.factory import (  # noqa: E402
    make_policy,
    make_pre_post_processors,
    validate_visual_features_consistency,
)
from lerobot.policies.pi05 import (  # noqa: E402
    PI05Config,
    PI05Policy,
    make_pi05_pre_post_processors,
)
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    PI05Pytorch,
    SpatialMetricDepthHead,
    _prepare_trained_rtc_prefix,
)
from lerobot.policies.pi05.processor_pi05 import (  # noqa: E402
    Pi05PrepareStateTokenizerProcessorStep,
    SplitAnchorActionPostprocessorStep,
    make_pi05_pre_post_processors_from_pretrained,
    processor_eval_mode,
    set_processor_training,
    validate_no_geometric_augmentations_for_spatial_supervision,
)
from lerobot.processor.pipeline import PolicyProcessorPipeline  # noqa: E402
from lerobot.processor.relative_action_processor import (  # noqa: E402
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    to_absolute_actions,
    to_relative_actions,
)
from lerobot.transforms.transforms import ImageTransformConfig, ImageTransformsConfig  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.utils.feature_utils import dataset_to_policy_features  # noqa: E402
from tests.policies.pi0_pi05.utils.torch_compile import (  # noqa: E402
    assert_cache_stability,
    assert_explain_has_no_graph_breaks,
    reset_compile_state,
)
from tests.utils import require_cuda  # noqa: E402

PI05_BASE_DIR = Path("/mnt/data3/jiangxirui/models/pretrained/pi05_base")
LOCAL_PALIGEMMA_TOKENIZER = Path("/mnt/data1/zhangyuqi/models/google/paligemma-3b-pt-224")
TOKENIZER_PATH = str(LOCAL_PALIGEMMA_TOKENIZER) if LOCAL_PALIGEMMA_TOKENIZER.is_dir() else "google/paligemma-3b-pt-224"

STATE_NAMES_22 = [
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
]

ACTION_NAMES_23 = [
    *STATE_NAMES_22[:16],
    "anchor_x",
    "anchor_y",
    "anchor_z",
    "anchor_dx",
    "anchor_dy",
    "anchor_dz",
    "anchor_active",
]


def _make_stats_22_23(depth_unit: str = "m", *, include_depth: bool = True) -> dict[str, dict[str, torch.Tensor]]:
    state_q01 = torch.full((22,), -1.0)
    state_q99 = torch.full((22,), 1.0)
    action_q01 = torch.full((23,), -1.0)
    action_q99 = torch.full((23,), 1.0)
    # anchor_active [0.0, 1.0] -> QUANTILES maps 0.0 -> -1.0, 1.0 -> +1.0
    action_q01[22] = 0.0
    action_q99[22] = 1.0
    # anchor_xyz & anchor_size positive bounds
    action_q01[16:19] = torch.tensor([0.2, -0.4, 0.5])
    action_q99[16:19] = torch.tensor([0.8, 0.4, 1.2])
    action_q01[19:22] = torch.tensor([0.05, 0.05, 0.03])
    action_q99[19:22] = torch.tensor([0.35, 0.35, 0.25])

    stats: dict[str, dict[str, torch.Tensor]] = {
        OBS_STATE: {
            "min": state_q01.clone(),
            "max": state_q99.clone(),
            "mean": torch.zeros(22),
            "std": torch.ones(22),
            "q01": state_q01,
            "q99": state_q99,
        },
        ACTION: {
            "min": action_q01.clone(),
            "max": action_q99.clone(),
            "mean": torch.zeros(23),
            "std": torch.ones(23),
            "q01": action_q01,
            "q99": action_q99,
        },
    }
    for cam in (
        "observation.images.head_left",
        "observation.images.left_arm",
        "observation.images.right_arm",
        "observation.images.base_0_rgb",
        "observation.images.left_wrist_0_rgb",
        "observation.images.right_wrist_0_rgb",
    ):
        stats[cam] = {
            "min": torch.zeros(3, 1, 1),
            "max": torch.ones(3, 1, 1),
            "mean": torch.full((3, 1, 1), 0.5),
            "std": torch.full((3, 1, 1), 0.2),
            "q01": torch.zeros(3, 1, 1),
            "q99": torch.ones(3, 1, 1),
        }
    if include_depth:
        max_d = 2500.0 if depth_unit == "mm" else 3.5
        q99_d = 1800.0 if depth_unit == "mm" else 2.2
        stats["observation.depths.head_left"] = {
            "min": torch.full((1, 1, 1), 0.01),
            "max": torch.full((1, 1, 1), max_d),
            "mean": torch.full((1, 1, 1), 0.9 if depth_unit == "m" else 900.0),
            "std": torch.full((1, 1, 1), 0.3 if depth_unit == "m" else 300.0),
            "q01": torch.full((1, 1, 1), 0.2 if depth_unit == "m" else 200.0),
            "q99": torch.full((1, 1, 1), q99_d),
        }
    return stats


def _make_ds_meta(depth_unit: str = "m", *, use_galbot_cam_names: bool = True) -> SimpleNamespace:
    cam_keys = (
        ("observation.images.head_left", "observation.images.left_arm", "observation.images.right_arm")
        if use_galbot_cam_names
        else ("observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_0_rgb")
    )
    features: dict[str, dict] = {
        OBS_STATE: {"dtype": "float32", "shape": [22], "names": list(STATE_NAMES_22)},
        ACTION: {"dtype": "float32", "shape": [23], "names": list(ACTION_NAMES_23)},
        "observation.depths.head_left": {
            "dtype": "video",
            "shape": [480, 640, 1],
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": True, "depth_unit": depth_unit},
        },
    }
    for cam in cam_keys:
        features[cam] = {
            "dtype": "video",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": False},
        }
    return SimpleNamespace(features=features, stats=_make_stats_22_23(depth_unit=depth_unit))


# ============================================================================
# 1. resize_with_pad_torch & PI05Config contracts
# ============================================================================


def test_resize_with_pad_torch_preserves_metric_depth_and_letterbox_mask():
    depth = torch.full((2, 1, 480, 640), 3.25, dtype=torch.float32)
    depth[0, 0, :100, :] = 1.40
    depth[1, 0, 200:300, :] = 4.75

    # Default behavior stays backward compatible
    clamped = resize_with_pad_torch(depth, 224, 224, mode="nearest")
    assert clamped.shape == (2, 1, 224, 224)
    assert float(clamped.max()) <= 1.0

    # clamp=False, return_valid_mask=True preserves > 1.0 m and returns exact 28-px letterbox mask
    out, valid_mask = resize_with_pad_torch(
        depth, 224, 224, mode="nearest", clamp=False, return_valid_mask=True
    )
    assert out.shape == (2, 1, 224, 224)
    assert valid_mask.shape == (2, 224, 224) and valid_mask.dtype == torch.bool
    assert not valid_mask[:, :28, :].any()
    assert not valid_mask[:, 196:, :].any()
    assert valid_mask[:, 28:196, :].all()
    assert float(out[0, 0, 28:196].max()) == pytest.approx(3.25, abs=1e-4)
    assert float(out[1, 0, 28:196].max()) == pytest.approx(4.75, abs=1e-4)
    assert float(out[0, 0, :28].abs().max()) == 0.0


def test_pi05_config_depth_exclusion_metadata_sync_and_validation():
    ds_meta = _make_ds_meta(use_galbot_cam_names=True)
    p_feats = dataset_to_policy_features(ds_meta.features)
    assert "observation.depths.head_left" in p_feats
    assert p_feats["observation.depths.head_left"].type == FeatureType.VISUAL
    assert p_feats["observation.depths.head_left"].shape == (1, 480, 640)

    cfg = PI05Config(
        spatial_supervision_mode="metric_depth",
        anchor_dim_slice=(16, 22),
        anchor_active_dim=22,
        input_features={k: v for k, v in p_feats.items() if k != ACTION},
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg.set_dataset_feature_metadata(ds_meta.features)

    # Depth stays in input_features for validator consistency, but is excluded from image_features (SigLIP)
    assert "observation.depths.head_left" in cfg.input_features
    assert "observation.depths.head_left" not in cfg.image_features
    assert set(cfg.image_features.keys()) == {
        "observation.images.head_left",
        "observation.images.left_arm",
        "observation.images.right_arm",
    }
    assert "anchor" in [j.lower() for j in cfg.relative_exclude_joints]
    validate_visual_features_consistency(cfg, p_feats)

    # State shape sync when starting from pi05_base's 32D input_features
    cfg_32 = PI05Config(
        spatial_supervision_mode="metric_depth",
        anchor_dim_slice=(16, 22),
        anchor_active_dim=22,
        input_features={
            "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,)),
        },
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg_32.set_dataset_feature_metadata(ds_meta.features)
    assert cfg_32.input_features[OBS_STATE].shape == (22,)

    # Invalid config fail-fast checks
    with pytest.raises(ValueError):
        PI05Config(spatial_supervision_mode="metric_depth", train_expert_only=True)
    with pytest.raises(ValueError):
        PI05Config(spatial_supervision_mode="invalid_mode")
    with pytest.raises(ValueError):
        PI05Config(spatial_capture_layer=18)
    with pytest.raises(ValueError):
        PI05Config(depth_valid_min_m=5.0, depth_valid_max_m=5.0)
    with pytest.raises(ValueError):
        PI05Config(anchor_dim_slice=(16, 22), anchor_active_dim=18)
    with pytest.raises(ValueError):
        PI05Config(state_dropout_prob=1.5)


# ============================================================================
# 2. Processor contracts (clamp, state_dropout, SplitAnchor, relative actions, aug)
# ============================================================================


def test_processor_clamp_state_dropout_and_split_anchor():
    # 1. Default runtime mode is eval (_training=False): even WITH ground-truth ACTION present
    # (held-out eval_dataloader or offline replay), dropout and noise MUST NOT trigger!
    step_hier = Pi05PrepareStateTokenizerProcessorStep(
        max_state_dim=32,
        include_state_in_prompt=True,
        state_dropout_prob=0.0,
        state_joint_dropout_prob=1.0,
        state_dropout_preserve_from_dim=16,
        state_joint_noise_std=0.25,
    )
    assert step_hier.training is False

    state_in = torch.zeros(1, 22)
    state_in[0, :16] = 0.85
    state_in[0, 16] = -5.0  # < q01 OOD spike! Must clamp to -1.0 -> bin 0 (never -1!)
    state_in[0, 17] = 5.0   # > q99 OOD spike! Must clamp to +1.0 -> bin 255
    state_in[0, 18:22] = torch.tensor([-0.5, 0.0, 0.5, 0.9])

    tr_with_action = {
        TransitionKey.OBSERVATION: {OBS_STATE: state_in.clone()},
        TransitionKey.ACTION: torch.zeros(1, 50, 23),
        TransitionKey.COMPLEMENTARY_DATA: {"task": ["sort parcel"]},
    }
    out_eval_with_action = step_hier(tr_with_action)
    prompt_eval = out_eval_with_action[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
    assert "State:" in prompt_eval and "Force:" not in prompt_eval
    bins_eval = [int(x) for x in prompt_eval.split("State: ")[1].split(";")[0].split()]
    assert len(bins_eval) == 22
    assert all(b > 200 for b in bins_eval[:16])
    assert bins_eval[16] == 0   # clamped to 0, NOT -1
    assert bins_eval[17] == 255 # clamped to 255

    # 2. Training mode + joint-only dropout: omits 16D joints cleanly via dedicated Force: clause
    # (NO fake bin-127/128 median-pose corruption!), preserves trailing 6D F/T bins.
    step_hier.set_training(True)
    out_force = step_hier(tr_with_action)
    prompt_force = out_force[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
    assert "State:" not in prompt_force
    assert "Force: " in prompt_force
    force_bins = [int(x) for x in prompt_force.split("Force: ")[1].split(";")[0].split()]
    assert len(force_bins) == 6
    assert force_bins[0] == 0
    assert force_bins[1] == 255
    assert all(0 <= b <= 255 for b in force_bins)

    # 3. Training mode + full SLA dropout (state_dropout_prob=1.0): omits State: and Force: completely
    step_full_drop = Pi05PrepareStateTokenizerProcessorStep(
        state_dropout_prob=1.0, state_dropout_preserve_from_dim=16
    )
    step_full_drop.set_training(True)
    out_drop_all = step_full_drop(tr_with_action)
    prompt_drop = out_drop_all[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
    assert prompt_drop == "Task: sort parcel;\nAction: "

    # 4. Training mode + joint noise only perturbs [:16], preserving trailing F/T [16:22] exactly
    np.random.seed(123)
    step_noise = Pi05PrepareStateTokenizerProcessorStep(
        state_dropout_prob=0.0,
        state_joint_dropout_prob=0.0,
        state_dropout_preserve_from_dim=16,
        state_joint_noise_std=0.20,
    )
    step_noise.set_training(True)
    out_noisy = step_noise(tr_with_action)
    bins_noisy = [
        int(x) for x in out_noisy[TransitionKey.COMPLEMENTARY_DATA]["task"][0].split("State: ")[1].split(";")[0].split()
    ]
    assert bins_noisy[16:] == bins_eval[16:]
    assert bins_noisy[:16] != bins_eval[:16]

    # 5. processor_eval_mode context manager disables training state temporarily and restores it
    fake_pipeline = SimpleNamespace(steps=[step_hier])
    assert step_hier.training is True
    with processor_eval_mode(fake_pipeline):
        assert step_hier.training is False
        p_in_ctx = step_hier(tr_with_action)[TransitionKey.COMPLEMENTARY_DATA]["task"][0]
        assert "State:" in p_in_ctx and "Force:" not in p_in_ctx
    assert step_hier.training is True

    # 6. SplitAnchorActionPostprocessorStep splits [:16] vs [16:]
    splitter = SplitAnchorActionPostprocessorStep(enabled=True, robot_action_dim=16)
    raw_action = torch.arange(23 * 4, dtype=torch.float32).reshape(1, 4, 23)
    tr_post = {
        TransitionKey.ACTION: raw_action,
        TransitionKey.COMPLEMENTARY_DATA: {"existing": 123},
    }
    out_post = splitter(tr_post)
    assert out_post[TransitionKey.ACTION].shape == (1, 4, 16)
    torch.testing.assert_close(out_post[TransitionKey.ACTION], raw_action[..., :16])
    assert out_post[TransitionKey.COMPLEMENTARY_DATA]["existing"] == 123
    torch.testing.assert_close(out_post[TransitionKey.COMPLEMENTARY_DATA]["predicted_anchor"], raw_action[..., 16:])
    torch.testing.assert_close(splitter.get_last_predicted_anchor(), raw_action[..., 16:])
    splitter.reset()
    assert splitter.get_last_predicted_anchor() is None


def test_pi05_upgraded_config_validations_and_rtc_prefix_partial_dims():
    # Invalid new config fields fail fast
    with pytest.raises(ValueError, match="vlm_lr_multiplier"):
        PI05Config(vlm_lr_multiplier=0.0)
    with pytest.raises(ValueError, match="anchor_size_dim_slice"):
        PI05Config(anchor_size_dim_slice=(19, 22))
    with pytest.raises(ValueError, match="overlaps"):
        PI05Config(anchor_dim_slice=(16, 20), anchor_size_dim_slice=(19, 22), anchor_active_dim=22)
    with pytest.raises(ValueError, match="state_dropout_prob \\+ state_joint_dropout_prob"):
        PI05Config(state_dropout_prob=0.6, state_joint_dropout_prob=0.5, state_dropout_preserve_from_dim=16)
    with pytest.raises(ValueError, match="state_dropout_preserve_from_dim"):
        PI05Config(state_joint_dropout_prob=0.25, state_dropout_preserve_from_dim=None)
    with pytest.raises(ValueError, match="state_joint_noise_std"):
        PI05Config(state_joint_noise_std=-0.01)
    with pytest.raises(ValueError, match="wrist_camera_dropout_prob"):
        PI05Config(wrist_camera_dropout_prob=1.5)

    # _prepare_trained_rtc_prefix: full 23D clamps all 32 dims; partial 16D leaves anchor [16:23] free!
    x_t = torch.zeros(2, 50, 32)
    prev_23 = torch.ones(2, 10, 23)
    _, mask_23 = _prepare_trained_rtc_prefix(x_t, prev_23, inference_delay=4, training_max_delay=8, original_action_dim=23)
    assert mask_23[:, :4, :].all()
    assert not mask_23[:, 4:, :].any()

    prev_16 = torch.ones(2, 10, 16)
    padded_16, mask_16 = _prepare_trained_rtc_prefix(
        x_t, prev_16, inference_delay=4, training_max_delay=8, original_action_dim=23
    )
    assert padded_16[:, :4, :16].eq(1.0).all()
    assert mask_16[:, :4, :16].all()
    assert not mask_16[:, :4, 16:23].any()  # anchor dims remain free to denoise!
    assert mask_16[:, :4, 23:].all()        # padded tail remains clamped to 0.0
    assert not mask_16[:, 4:, :].any()


def test_stratified_eval_split_and_uniform_max_eval_samples(tmp_path: Path):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_train import _select_stratified_eval_indices

    # 1. _select_stratified_eval_indices spans all episodes proportionally from start to finish
    ep_lengths = {12: 213, 23: 656, 45: 846, 66: 1014, 86: 1504, 109: 563}
    ep_arr = np.concatenate([np.full(n, ep, dtype=np.int64) for ep, n in ep_lengths.items()])
    task_arr = np.zeros_like(ep_arr)
    selected = _select_stratified_eval_indices(task_arr, ep_arr, max_eval_samples=512)
    assert len(selected) == 512
    sel_eps = ep_arr[selected]
    for ep, n in ep_lengths.items():
        ep_positions = np.flatnonzero(ep_arr == ep)
        chosen_in_ep = np.intersect1d(selected, ep_positions)
        assert len(chosen_in_ep) >= 15, f"Episode {ep} under-represented: {len(chosen_in_ep)}"
        # Must cover both start and end of every episode (not [:per_task]!)
        assert chosen_in_ep[0] == ep_positions[0]
        assert chosen_in_ep[-1] == ep_positions[-1]

    # 2. Explicit eval_episodes & eval_split_strategy="uniform" on a real tiny dataset
    ds_root = tmp_path / "split_ds"
    ds = LeRobotDataset.create(
        repo_id="local/dummy_split",
        fps=30,
        features={
            "observation.state": {"dtype": "float32", "shape": (22,), "names": list(STATE_NAMES_22)},
            "action": {"dtype": "float32", "shape": (23,), "names": list(ACTION_NAMES_23)},
            "observation.images.base_0_rgb": {
                "dtype": "image",
                "shape": (32, 32, 3),
                "names": ["height", "width", "channel"],
            },
        },
        root=ds_root,
    )
    for _ in range(10):
        for _ in range(3):
            ds.add_frame(
                {
                    "observation.state": np.zeros(22, dtype=np.float32),
                    "action": np.zeros(23, dtype=np.float32),
                    "observation.images.base_0_rgb": np.zeros((32, 32, 3), dtype=np.uint8),
                    "task": "sort parcel",
                }
            )
        ds.save_episode()
    ds.finalize()

    p_cfg = PI05Config(device="cpu", push_to_hub=False)
    t_explicit = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/dummy_split", root=str(ds_root), eval_episodes=[0, 5, 9]),
        policy=p_cfg,
        output_dir=tmp_path / "out_exp",
        eval_steps=10,
    )
    t_explicit.validate()
    tr_ds, ev_ds = make_train_eval_datasets(t_explicit)
    assert tr_ds.episodes == [1, 2, 3, 4, 6, 7, 8]
    assert ev_ds is not None and ev_ds.episodes == [0, 5, 9]

    t_unif = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/dummy_split", root=str(ds_root), eval_split=0.3, eval_split_strategy="uniform"
        ),
        policy=p_cfg,
        output_dir=tmp_path / "out_unif",
        eval_steps=10,
    )
    t_unif.validate()
    tr_u, ev_u = make_train_eval_datasets(t_unif)
    assert ev_u is not None and len(ev_u.episodes) == 3
    assert ev_u.episodes[0] == 0 and ev_u.episodes[-1] == 9
    assert len(tr_u.episodes) == 7


def test_relative_action_processor_22d_state_vs_23d_action():
    state = torch.arange(22, dtype=torch.float32).unsqueeze(0) + 1.0
    action = torch.arange(23, dtype=torch.float32).unsqueeze(0).unsqueeze(0).expand(1, 3, 23).clone() + 10.0

    # Mask: left/right arm joints True, grippers (7, 15) False, anchor (16..22) False
    mask = [True] * 7 + [False] + [True] * 7 + [False] + [False] * 7
    rel = to_relative_actions(action, state, mask)
    torch.testing.assert_close(rel[..., :7], action[..., :7] - state[:, None, :7])
    torch.testing.assert_close(rel[..., 7], action[..., 7])
    torch.testing.assert_close(rel[..., 8:15], action[..., 8:15] - state[:, None, 8:15])
    torch.testing.assert_close(rel[..., 15:], action[..., 15:])

    rec = to_absolute_actions(rel, state, mask)
    torch.testing.assert_close(rec, action)

    # RelativeActionsProcessorStep with anchor excluded works on 22D state + 23D action
    rel_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper", "anchor"],
        action_names=ACTION_NAMES_23,
    )
    abs_step = AbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)
    tr = {
        TransitionKey.OBSERVATION: {OBS_STATE: state.clone()},
        TransitionKey.ACTION: action.clone(),
    }
    tr_rel = rel_step(tr)
    torch.testing.assert_close(tr_rel[TransitionKey.ACTION][..., 16:], action[..., 16:])
    tr_abs = abs_step({TransitionKey.ACTION: tr_rel[TransitionKey.ACTION].clone()})
    torch.testing.assert_close(tr_abs[TransitionKey.ACTION], action)

    # Attempting to apply relative offset to dim >= state_dim (22) MUST fail fast!
    bad_mask = [True] * 23
    with pytest.raises(ValueError, match="state_dim"):
        to_relative_actions(action, state, bad_mask)


def test_validate_no_geometric_augmentations_for_spatial_supervision():
    cfg_depth = PI05Config(spatial_supervision_mode="metric_depth")

    # Default ImageTransformsConfig has RandomAffine -> must raise!
    with pytest.raises(ValueError):
        validate_no_geometric_augmentations_for_spatial_supervision(
            cfg_depth, ImageTransformsConfig(enable=True)
        )

    for geo in (
        "RandomCrop",
        "RandomResizedCrop",
        "RandomRotation",
        "RandomAffine",
        "RandomPerspective",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
    ):
        with pytest.raises(ValueError):
            validate_no_geometric_augmentations_for_spatial_supervision(
                cfg_depth,
                ImageTransformsConfig(
                    enable=True,
                    tfs={"geo": ImageTransformConfig(weight=1.0, type=geo)},
                ),
            )

    # Photometric transforms are allowed
    validate_no_geometric_augmentations_for_spatial_supervision(
        cfg_depth,
        ImageTransformsConfig(
            enable=True,
            tfs={
                "brightness": ImageTransformConfig(weight=1.0, type="ColorJitter"),
                "sharpness": ImageTransformConfig(weight=1.0, type="SharpnessJitter"),
            },
        ),
    )

    # Disabled transforms or spatial_supervision_mode="none" are allowed
    validate_no_geometric_augmentations_for_spatial_supervision(
        cfg_depth, ImageTransformsConfig(enable=False)
    )
    validate_no_geometric_augmentations_for_spatial_supervision(
        PI05Config(spatial_supervision_mode="none"), ImageTransformsConfig(enable=True)
    )


def _load_pi05_base_cfg(**overrides) -> PI05Config:
    cfg = PI05Config.from_pretrained(
        PI05_BASE_DIR,
        cli_overrides=["--device=cpu", "--push_to_hub=false"],
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.__post_init__()
    return cfg


@require_cuda
def test_lerobot_train_startup_guards_depth_unit_mm_and_geometric_aug(tmp_path: Path):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_train import train

    ds_root = tmp_path / "tiny_ds"
    ds = LeRobotDataset.create(
        repo_id="local/dummy_spatial_guard",
        fps=30,
        features={
            "observation.state": {"dtype": "float32", "shape": (22,), "names": list(STATE_NAMES_22)},
            "action": {"dtype": "float32", "shape": (23,), "names": list(ACTION_NAMES_23)},
            "observation.images.base_0_rgb": {
                "dtype": "image",
                "shape": (64, 64, 3),
                "names": ["height", "width", "channel"],
            },
        },
        root=ds_root,
    )
    for _ in range(2):
        ds.add_frame(
            {
                "observation.state": np.zeros(22, dtype=np.float32),
                "action": np.zeros(23, dtype=np.float32),
                "observation.images.base_0_rgb": np.zeros((64, 64, 3), dtype=np.uint8),
                "task": "sort parcel",
            }
        )
    ds.save_episode()
    ds.finalize()

    def _make_train_cfg(out_name: str, *, depth_unit: str, img_tf: ImageTransformsConfig) -> TrainPipelineConfig:
        p_cfg = PI05Config(
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            spatial_supervision_mode="metric_depth",
            anchor_dim_slice=(16, 22),
            anchor_active_dim=22,
            text_tokenizer_name=TOKENIZER_PATH,
            device="cuda",
            dtype=torch.bfloat16,
            push_to_hub=False,
        )
        t_cfg = TrainPipelineConfig(
            dataset=DatasetConfig(
                repo_id="local/dummy_spatial_guard",
                root=str(ds_root),
                depth_output_unit=depth_unit,
                image_transforms=img_tf,
            ),
            policy=p_cfg,
            output_dir=tmp_path / out_name,
            steps=1,
            num_workers=0,
        )
        t_cfg.optimizer = p_cfg.get_optimizer_preset()
        t_cfg.scheduler = p_cfg.get_scheduler_preset()
        return t_cfg

    try:
        with pytest.raises(ValueError, match="depth_output_unit|mm"):
            train(_make_train_cfg("out_mm", depth_unit="mm", img_tf=ImageTransformsConfig(enable=False)))
        with pytest.raises(ValueError, match="geometric|RandomAffine"):
            train(_make_train_cfg("out_geo", depth_unit="m", img_tf=ImageTransformsConfig(enable=True)))
    finally:
        torch.cuda.empty_cache()


def test_make_pi05_pre_post_processors_from_pretrained_configures_steps():
    if not PI05_BASE_DIR.is_dir():
        pytest.skip(f"Pretrained checkpoint missing at {PI05_BASE_DIR}")
    ds_meta = _make_ds_meta(use_galbot_cam_names=False)
    cfg = _load_pi05_base_cfg(
        device="cpu",
        push_to_hub=False,
        spatial_supervision_mode="metric_depth",
        anchor_dim_slice=(16, 22),
        anchor_active_dim=22,
        use_relative_actions=True,
        tokenizer_max_length=256,
        state_dropout_prob=0.2,
        state_dropout_preserve_from_dim=16,
    )
    cfg.set_dataset_feature_metadata(ds_meta.features)
    cfg.action_feature_names = list(ACTION_NAMES_23)

    pre, post = make_pi05_pre_post_processors_from_pretrained(
        config=cfg,
        pretrained_path=PI05_BASE_DIR,
        dataset_stats=ds_meta.stats,
        dataset_meta=ds_meta,
    )

    state_steps = [s for s in pre.steps if isinstance(s, Pi05PrepareStateTokenizerProcessorStep)]
    assert len(state_steps) == 1
    assert state_steps[0].state_dropout_prob == pytest.approx(0.2)
    assert state_steps[0].state_dropout_preserve_from_dim == 16

    rel_steps = [s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep)]
    assert len(rel_steps) == 1
    assert rel_steps[0].enabled is True
    assert "anchor" in [j.lower() for j in rel_steps[0].exclude_joints]

    split_steps = [s for s in post.steps if isinstance(s, SplitAnchorActionPostprocessorStep)]
    assert len(split_steps) == 1
    assert split_steps[0].enabled is True
    assert split_steps[0].robot_action_dim == 16

    # Reloading from a saved fine-tuned pipeline updates SplitAnchorActionPostprocessorStep in-place (no duplicate!)
    # and keeps state dropout disabled (_training=False) by default on load!
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        set_processor_training(pre, True)
        pre.save_pretrained(td)
        post.save_pretrained(td)
        pre2, post2 = make_pi05_pre_post_processors_from_pretrained(
            config=cfg,
            pretrained_path=td,
            dataset_stats=ds_meta.stats,
            dataset_meta=ds_meta,
        )
        split_steps2 = [s for s in post2.steps if isinstance(s, SplitAnchorActionPostprocessorStep)]
        assert len(split_steps2) == 1
        state_steps2 = [s for s in pre2.steps if isinstance(s, Pi05PrepareStateTokenizerProcessorStep)]
        assert len(state_steps2) == 1 and state_steps2[0].training is False


# ============================================================================
# 3. 1-GPU Real-Tensor Tests: Depth Head, 23D Masking, Gradients, Compile, pi05_base
# ============================================================================


def _make_small_gpu_policy(
    *,
    spatial_supervision_mode: str = "metric_depth",
    anchor_dim_slice: tuple[int, int] | None = (16, 22),
    anchor_active_dim: int | None = 22,
    dtype: torch.dtype = torch.float32,
    gradient_checkpointing: bool = False,
) -> PI05Policy:
    ds_meta = _make_ds_meta(use_galbot_cam_names=True)
    p_feats = dataset_to_policy_features(ds_meta.features)
    cfg = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype=dtype,
        device="cuda",
        push_to_hub=False,
        chunk_size=8,
        n_action_steps=8,
        spatial_supervision_mode=spatial_supervision_mode,
        spatial_capture_layer=12,
        spatial_loss_weight=0.25,
        depth_key="observation.depths.head_left",
        anchor_dim_slice=anchor_dim_slice,
        anchor_active_dim=anchor_active_dim,
        gradient_checkpointing=gradient_checkpointing,
        text_tokenizer_name=TOKENIZER_PATH,
        input_features={k: v for k, v in p_feats.items() if k != ACTION},
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg.set_dataset_feature_metadata(ds_meta.features)
    with torch.device("cuda"):
        policy = PI05Policy(cfg, dataset_meta=ds_meta)
    return policy


def _make_gpu_batch(
    *,
    bsize: int = 2,
    chunk_size: int = 8,
    device: str = "cuda",
    depth_shape: tuple[int, ...] | None = None,
    inactive_mask: torch.Tensor | None = None,
    action_is_pad: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if depth_shape is None:
        depth_shape = (bsize, 1, 480, 640)
    depth = torch.full(depth_shape, 1.85, dtype=torch.float32, device=device)
    # Add realistic spatial variation (> 1.0 m) + invalid q12=0 -> 0.01 m patch
    if depth.ndim == 4:
        depth[:, :, 100:350, 150:450] = 2.65
        depth[:, :, :40, :40] = 0.01  # invalid q12=0 clamped pixel
        depth[:, :, 420:, 500:] = 6.50  # > depth_valid_max_m (5.0 m)
    elif depth.ndim == 3:
        depth[:, 100:350, 150:450] = 2.65
        depth[:, :40, :40] = 0.01

    actions = torch.zeros(bsize, chunk_size, 23, dtype=torch.float32, device=device)
    actions[..., :16] = torch.randn(bsize, chunk_size, 16, device=device) * 0.3
    actions[..., 16:22] = torch.rand(bsize, chunk_size, 6, device=device) * 0.5 + 0.1
    actions[..., 22] = 1.0  # normalized active > 0
    if inactive_mask is not None:
        actions[..., 22] = torch.where(inactive_mask, -1.0, 1.0)

    batch: dict[str, torch.Tensor] = {
        "observation.images.head_left": torch.rand(bsize, 3, 480, 640, device=device),
        "observation.images.left_arm": torch.rand(bsize, 3, 480, 640, device=device),
        "observation.images.right_arm": torch.rand(bsize, 3, 480, 640, device=device),
        "observation.depths.head_left": depth,
        OBS_STATE: torch.randn(bsize, 22, device=device) * 0.2,
        OBS_LANGUAGE_TOKENS: torch.randint(1, 500, (bsize, 16), dtype=torch.long, device=device),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(bsize, 16, dtype=torch.bool, device=device),
        ACTION: actions,
    }
    if action_is_pad is not None:
        batch["action_is_pad"] = action_is_pad.to(device)
    return batch


@require_cuda
def test_gpu_depth_head_gradients_masking_and_unbatched_3d():
    torch.manual_seed(0)
    policy = _make_small_gpu_policy(dtype=torch.bfloat16, gradient_checkpointing=True)
    policy.train()

    # SpatialMetricDepthHead must stay float32 even when config.dtype is bfloat16
    assert isinstance(policy.model.spatial_depth_head, SpatialMetricDepthHead)
    assert next(policy.model.spatial_depth_head.parameters()).dtype == torch.float32

    # 1. Unbatched 3D (1, H, W) depth tensor with bsize=1 works cleanly
    batch_1 = _make_gpu_batch(bsize=1, chunk_size=8, depth_shape=(1, 480, 640))
    policy.zero_grad(set_to_none=True)
    loss_1, ldict_1 = policy.forward(batch_1)
    assert torch.isfinite(loss_1)
    assert math.isfinite(ldict_1["loss_depth"])
    loss_1.backward()

    # Verify non-zero gradients on SpatialMetricDepthHead, PaliGemma blocks 0..12, SigLIP, and Action Expert
    assert all(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in policy.model.spatial_depth_head.parameters()
        if p.requires_grad
    )
    paligemma_layers = policy.model.paligemma_with_expert.paligemma.model.language_model.layers
    for layer_idx in range(13):
        layer_grad = sum(
            p.grad.abs().sum().item() for p in paligemma_layers[layer_idx].parameters() if p.grad is not None
        )
        assert layer_grad > 0.0, f"PaliGemma layer {layer_idx} received zero gradient!"

    vision_grad = sum(
        p.grad.abs().sum().item()
        for p in policy.model.paligemma_with_expert.paligemma.model.vision_tower.parameters()
        if p.grad is not None
    )
    assert vision_grad > 0.0, "SigLIP vision tower received zero gradient!"

    expert_grad = sum(
        p.grad.abs().sum().item()
        for p in policy.model.paligemma_with_expert.gemma_expert.parameters()
        if p.grad is not None
    )
    assert expert_grad > 0.0, "Action Expert received zero gradient!"

    # 1b. Isolated depth-head gradient flow check: backward strictly from SpatialMetricDepthHead output
    # must flow through PaliGemma blocks 0..12 and SigLIP, and NOT blocks 13..17 or Action Expert.
    policy.zero_grad(set_to_none=True)
    imgs, img_masks = policy._preprocess_images(batch_1)
    actions_pad = policy.prepare_action(batch_1)
    _, tapped_prefix = policy.model.forward(
        imgs,
        img_masks,
        batch_1[OBS_LANGUAGE_TOKENS],
        batch_1[OBS_LANGUAGE_ATTENTION_MASK],
        actions_pad,
        torch.zeros_like(actions_pad),
        torch.full((1,), 0.5, device="cuda"),
        return_tapped_prefix=True,
    )
    pred_log_z = policy.model.spatial_depth_head(tapped_prefix[:, :256, :].float())
    pred_log_z.mean().backward()
    for layer_idx in range(13):
        g = sum(p.grad.abs().sum().item() for p in paligemma_layers[layer_idx].parameters() if p.grad is not None)
        assert g > 0.0, f"Depth-head-only gradient missing on PaliGemma layer {layer_idx}"
    for layer_idx in range(13, len(paligemma_layers)):
        g = sum(p.grad.abs().sum().item() for p in paligemma_layers[layer_idx].parameters() if p.grad is not None)
        assert g == 0.0, f"Depth-head-only gradient unexpectedly reached PaliGemma layer {layer_idx}"
    assert (
        sum(
            p.grad.abs().sum().item()
            for p in policy.model.paligemma_with_expert.paligemma.model.vision_tower.parameters()
            if p.grad is not None
        )
        > 0.0
    )

    # 1c. PaliGemmaWithExpertModel.forward capture_prefix_layer signature contract
    with torch.no_grad():
        lm_dtype = policy.model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        exp_dtype = policy.model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        dummy_prefix = torch.randn(
            1, 4, policy.model.paligemma_with_expert.paligemma.config.text_config.hidden_size, device="cuda", dtype=lm_dtype
        )
        dummy_suffix = torch.randn(
            1, 2, policy.model.paligemma_with_expert.gemma_expert.config.hidden_size, device="cuda", dtype=exp_dtype
        )
        att4d = torch.zeros(1, 1, 6, 6, device="cuda", dtype=lm_dtype)
        pos = torch.arange(6, device="cuda").unsqueeze(0)
        adarms_dtype = policy.model.paligemma_with_expert.gemma_expert.model.layers[0].input_layernorm.dense.weight.dtype
        adarms_zero = torch.zeros(
            1, policy.model.paligemma_with_expert.gemma_expert.config.hidden_size, device="cuda", dtype=adarms_dtype
        )
        out2 = policy.model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[dummy_prefix, dummy_suffix],
            use_cache=False,
            adarms_cond=[None, adarms_zero],
        )
        assert len(out2) == 2
        out3 = policy.model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[dummy_prefix, dummy_suffix],
            use_cache=False,
            adarms_cond=[None, adarms_zero],
            capture_prefix_layer=12,
        )
        assert len(out3) == 3 and out3[2].shape == dummy_prefix.shape
        with pytest.raises(ValueError):
            policy.model.paligemma_with_expert.forward(
                attention_mask=torch.zeros(1, 1, 2, 2, device="cuda", dtype=exp_dtype),
                position_ids=torch.arange(2, device="cuda").unsqueeze(0),
                past_key_values=None,
                inputs_embeds=[None, dummy_suffix],
                use_cache=False,
                adarms_cond=[None, adarms_zero],
                capture_prefix_layer=12,
            )

    # 2. Invalid depth pixels (q12=0 -> 0.01 m, > 5.0 m, and letterbox) yield ZERO gradient & zero loss_depth!
    batch_inv = _make_gpu_batch(bsize=1, chunk_size=8, depth_shape=(1, 1, 480, 640))
    batch_inv["observation.depths.head_left"].fill_(0.01)  # all invalid (q12=0)
    policy.zero_grad(set_to_none=True)
    _, ldict_inv = policy.forward(batch_inv)
    assert ldict_inv["loss_depth"] == 0.0

    # Also test perturbing invalid pixels (top 28px letterbox + q12=0 patch + >5.0m patch) leaves loss_depth invariant
    batch_a = _make_gpu_batch(bsize=2, chunk_size=8)
    batch_b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch_a.items()}
    batch_b["observation.depths.head_left"][:, :, :40, :40] = 0.04  # still <= depth_valid_min_m (0.05)
    batch_b["observation.depths.head_left"][:, :, 420:, 500:] = 9.50  # still >= depth_valid_max_m (5.0)
    torch.manual_seed(123)
    _, ld_a = policy.forward(batch_a)
    torch.manual_seed(123)
    _, ld_b = policy.forward(batch_b)
    assert ld_a["loss_depth"] == pytest.approx(ld_b["loss_depth"], abs=1e-7)

    # 3. reduction="none" works cleanly with spatial supervision
    per_sample, _ = policy.forward(batch_a, reduction="none")
    assert per_sample.shape == (2,)
    assert torch.all(torch.isfinite(per_sample))

    # 4. Runtime millimeter guard (depth > 50.0 m) raises ValueError
    batch_mm = _make_gpu_batch(bsize=1, chunk_size=8)
    batch_mm["observation.depths.head_left"].fill_(1200.0)
    with pytest.raises(ValueError):
        policy.forward(batch_mm)


@require_cuda
def test_gpu_23d_masked_flow_matching_inactive_zero_grad_and_decomposed_losses():
    torch.manual_seed(7)
    policy = _make_small_gpu_policy(spatial_supervision_mode="none", anchor_dim_slice=(16, 22), anchor_active_dim=22)
    policy.train()

    # Sample 0: all INACTIVE frames; Sample 1: first 4 ACTIVE, last 4 INACTIVE (with 2 padded tail frames)
    inactive = torch.zeros(2, 8, dtype=torch.bool, device="cuda")
    inactive[0, :] = True
    inactive[1, 4:] = True
    action_is_pad = torch.zeros(2, 8, dtype=torch.bool, device="cuda")
    action_is_pad[1, 6:] = True

    batch_a = _make_gpu_batch(bsize=2, chunk_size=8, inactive_mask=inactive, action_is_pad=action_is_pad)
    batch_b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch_a.items()}
    # Inject extreme garbage into INACTIVE anchor_xyz / anchor_size -> pre-x_t zeroing MUST make outputs identical!
    batch_b["action"][inactive, 16:22] = 999.0

    torch.manual_seed(42)
    loss_a, ldict_a = policy.forward(batch_a)
    torch.manual_seed(42)
    loss_b, ldict_b = policy.forward(batch_b)

    torch.testing.assert_close(loss_a, loss_b)
    for k in ("loss", "loss_robot", "loss_anchor_xyz", "loss_anchor_active", "loss_fm"):
        assert k in ldict_a and math.isfinite(ldict_a[k])
        assert ldict_a[k] == pytest.approx(ldict_b[k], abs=1e-6)

    # Also verify elementwise gradient rule on PI05Policy.forward when sample 0 is 100% INACTIVE:
    # action_out_proj output bias/weights still get grad from robot [0:16] & anchor_active [22],
    # while on a pure-INACTIVE batch anchor_xyz [16:22] contributes ZERO loss and ZERO grad!
    batch_all_inactive = _make_gpu_batch(
        bsize=1, chunk_size=8, inactive_mask=torch.ones(1, 8, dtype=torch.bool, device="cuda")
    )
    policy.zero_grad(set_to_none=True)
    loss_inact, ldict_inact = policy.forward(batch_all_inactive)
    assert ldict_inact["loss_anchor_xyz"] == 0.0
    assert ldict_inact["loss_anchor_active"] > 0.0
    assert ldict_inact["loss_robot"] > 0.0
    loss_inact.backward()
    # Direct check on action_out_proj.bias[16:22]: since anchor_xyz weight is 0 on all INACTIVE frames,
    # action_out_proj.bias[16:22] receives ZERO gradient from MSE loss!
    bias_grad = policy.model.action_out_proj.bias.grad
    assert bias_grad is not None
    assert float(bias_grad[16:22].abs().max().item()) == 0.0
    assert float(bias_grad[:16].abs().sum().item()) > 0.0
    assert float(bias_grad[22].abs().item()) > 0.0


@require_cuda
def test_gpu_sample_actions_zero_depth_head_calls_and_postprocessor_split():
    policy = _make_small_gpu_policy(spatial_supervision_mode="metric_depth")
    policy.eval()

    depth_calls = 0

    def _count_hook(_mod, _inp, _out):
        nonlocal depth_calls
        depth_calls += 1

    handle = policy.model.spatial_depth_head.register_forward_hook(_count_hook)
    try:
        ds_meta = _make_ds_meta(use_galbot_cam_names=True)
        _, post = make_pi05_pre_post_processors(config=policy.config, dataset_stats=ds_meta.stats)
        split_step = next(s for s in post.steps if isinstance(s, SplitAnchorActionPostprocessorStep))
        batch = _make_gpu_batch(bsize=1, chunk_size=8)

        with torch.no_grad():
            chunk = policy.predict_action_chunk(batch)
            assert chunk.shape == (1, 8, 23)
            robot_chunk = post(chunk)
            assert robot_chunk.shape == (1, 8, 16)
            assert split_step.get_last_predicted_anchor().shape == (1, 8, 7)

            policy.reset()
            single = policy.select_action(batch)
            assert single.shape == (1, 23)
            robot_single = post(single)
            assert robot_single.shape == (1, 16)
            assert split_step.get_last_predicted_anchor().shape == (1, 7)

        assert depth_calls == 0, f"spatial_depth_head was called {depth_calls} times during inference!"
    finally:
        handle.remove()


@require_cuda
def test_gpu_torch_compile_zero_graph_breaks_with_spatial_tap():
    if not hasattr(torch, "compile") or not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile / dynamo unavailable")

    torch.manual_seed(0)
    policy = _make_small_gpu_policy(spatial_supervision_mode="metric_depth", dtype=torch.float32)
    model = policy.model.eval()
    device = torch.device("cuda")
    common = {
        "images": [torch.randn(1, 3, 224, 224, device=device) for _ in range(3)],
        "img_masks": [torch.ones(1, dtype=torch.bool, device=device) for _ in range(3)],
        "tokens": torch.randint(0, 500, (1, 8), dtype=torch.long, device=device),
        "masks": torch.ones(1, 8, dtype=torch.bool, device=device),
    }
    forward_kwargs = {
        **common,
        "actions": torch.randn(1, model.config.chunk_size, model.config.max_action_dim, device=device),
        "noise": torch.randn(1, model.config.chunk_size, model.config.max_action_dim, device=device),
        "time": torch.rand(1, device=device),
        "return_tapped_prefix": True,
    }
    sample_kwargs = {
        **common,
        "noise": torch.randn(1, model.config.chunk_size, model.config.max_action_dim, device=device),
        "num_steps": 2,
    }

    try:
        assert_explain_has_no_graph_breaks(model.forward, forward_kwargs, "pi05_depth.forward")
        assert_explain_has_no_graph_breaks(model.sample_actions, sample_kwargs, "pi05_depth.sample_actions")

        compiled_fwd = torch.compile(model.forward, mode="reduce-overhead")
        compiled_samp = torch.compile(model.sample_actions, mode="reduce-overhead")
        assert_cache_stability(compiled_fwd, forward_kwargs, "pi05_depth.forward")
        assert_cache_stability(compiled_samp, sample_kwargs, "pi05_depth.sample_actions")
    finally:
        reset_compile_state()
        del policy, model
        torch.cuda.empty_cache()


@require_cuda
def test_gpu_pi05_base_strict_weight_load_make_policy_and_end_to_end_step(tmp_path: Path):
    if not PI05_BASE_DIR.is_dir():
        pytest.fail(f"Required pretrained pi05_base checkpoint missing at {PI05_BASE_DIR}")

    # 1. make_policy + make_pre_post_processors from /mnt/data3/jiangxirui/models/pretrained/pi05_base (strict=True)
    ds_meta = _make_ds_meta(depth_unit="m", use_galbot_cam_names=False)
    cfg = _load_pi05_base_cfg(
        device="cuda",
        push_to_hub=False,
        dtype=torch.bfloat16,
        spatial_supervision_mode="metric_depth",
        spatial_capture_layer=12,
        spatial_loss_weight=0.25,
        depth_key="observation.depths.head_left",
        anchor_dim_slice=(16, 22),
        anchor_active_dim=22,
        use_relative_actions=True,
        tokenizer_max_length=256,
        gradient_checkpointing=True,
    )
    policy = make_policy(cfg, ds_meta=ds_meta, pretrained_path=PI05_BASE_DIR)
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(PI05_BASE_DIR),
        dataset_stats=ds_meta.stats,
        dataset_meta=ds_meta,
    )

    assert tuple(cfg.input_features[OBS_STATE].shape) == (22,)
    assert tuple(cfg.output_features[ACTION].shape) == (23,)
    assert "observation.depths.head_left" not in cfg.image_features
    assert isinstance(policy.model.spatial_depth_head, SpatialMetricDepthHead)
    assert next(policy.model.spatial_depth_head.parameters()).dtype == torch.float32

    # 2. Real forward + backward on GPU 7 with mixed ACTIVE/INACTIVE frames and metric depth
    policy.train()
    raw_batch = {
        "observation.images.base_0_rgb": torch.rand(1, 3, 480, 640),
        "observation.images.left_wrist_0_rgb": torch.rand(1, 3, 480, 640),
        "observation.images.right_wrist_0_rgb": torch.rand(1, 3, 480, 640),
        "observation.depths.head_left": torch.full((1, 480, 640), 1.75, dtype=torch.float32),
        OBS_STATE: torch.randn(1, 22, dtype=torch.float32) * 0.2,
        ACTION: torch.zeros(1, 50, 23, dtype=torch.float32),
        "task": ["sort left parcel"],
    }
    raw_batch[ACTION][:, :25, 16:19] = torch.tensor([0.45, -0.1, 0.85])
    raw_batch[ACTION][:, :25, 19:22] = torch.tensor([0.15, 0.12, 0.08])
    raw_batch[ACTION][:, :25, 22] = 1.0
    raw_batch["observation.depths.head_left"][:, :30, :30] = 0.01

    proc_batch = pre(raw_batch)
    policy.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, ldict = policy.forward(proc_batch)
    assert torch.isfinite(loss)
    for k in ("loss", "loss_fm", "loss_robot", "loss_anchor_xyz", "loss_anchor_active", "loss_depth"):
        assert math.isfinite(ldict[k]), f"{k} is not finite: {ldict[k]}"
    loss.backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.model.spatial_depth_head.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in policy.model.paligemma_with_expert.paligemma.model.language_model.layers[12].parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in policy.model.paligemma_with_expert.paligemma.model.vision_tower.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in policy.model.paligemma_with_expert.gemma_expert.parameters()
    )

    # 3. Inference chunk & single-step + postprocessor split
    policy.eval()
    split_step = next(s for s in post.steps if isinstance(s, SplitAnchorActionPostprocessorStep))
    infer_obs = {k: v for k, v in raw_batch.items() if k != ACTION}
    proc_obs = pre(infer_obs)
    with torch.no_grad():
        chunk_out = post(policy.predict_action_chunk(proc_obs))
        assert chunk_out.shape == (1, 50, 16)
        assert split_step.get_last_predicted_anchor().shape == (1, 50, 7)

        policy.reset()
        step_out = post(policy.select_action(proc_obs))
        assert step_out.shape == (1, 16)
        assert split_step.get_last_predicted_anchor().shape == (1, 7)

    # 4. Save checkpoint with spatial_depth_head & reload with spatial_supervision_mode="none" (strict=True strips head)
    ckpt_dir = tmp_path / "ft_ckpt"
    policy.save_pretrained(ckpt_dir)
    del policy
    torch.cuda.empty_cache()

    infer_cfg = PI05Config.from_pretrained(
        ckpt_dir,
        cli_overrides=["--device=cuda", "--push_to_hub=false", "--spatial_supervision_mode=none"],
    )
    infer_cfg.dtype = torch.bfloat16
    infer_cfg.__post_init__()
    infer_policy = PI05Policy.from_pretrained(ckpt_dir, config=infer_cfg, strict=True)
    assert infer_policy.model.spatial_depth_head is None
    del infer_policy
    torch.cuda.empty_cache()

    # 5. strict=True mismatch MUST raise RuntimeError (never silently swallowed!)
    bad_dir = tmp_path / "bad_ckpt"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "config.json").write_text((PI05_BASE_DIR / "config.json").read_text(), encoding="utf-8")
    from safetensors.torch import save_file

    save_file({"model.bogus_unexpected_key": torch.zeros(1)}, str(bad_dir / "model.safetensors"))
    bad_cfg = PI05Config.from_pretrained(bad_dir, cli_overrides=["--device=cuda", "--push_to_hub=false"])
    bad_cfg.dtype = torch.bfloat16
    bad_cfg.__post_init__()
    with pytest.raises(RuntimeError):
        PI05Policy.from_pretrained(bad_dir, config=bad_cfg, strict=True)

    # 6. dataset_meta millimeter guard in PI05Policy.__init__
    ds_meta_mm = _make_ds_meta(depth_unit="mm", use_galbot_cam_names=False)
    with pytest.raises(ValueError):
        PI05Policy(
            PI05Config(
                paligemma_variant="gemma_300m",
                action_expert_variant="gemma_300m",
                spatial_supervision_mode="metric_depth",
                device="cpu",
                push_to_hub=False,
            ),
            dataset_meta=ds_meta_mm,
        )


@require_cuda
def test_pi05_depth_stats_uint16_sentinel_vs_millimeter_guard():
    # Rescaled uint16 sentinel (65535 mm -> 65.535 m) with metric q99=4.092 <= 20.0 MUST pass
    ds_meta_sentinel = _make_ds_meta(depth_unit="m", use_galbot_cam_names=True)
    ds_meta_sentinel.stats["observation.depths.head_left"]["max"] = torch.full((1, 1, 1), 65.535)
    ds_meta_sentinel.stats["observation.depths.head_left"]["q99"] = torch.full((1, 1, 1), 4.092)
    p_feats = dataset_to_policy_features(ds_meta_sentinel.features)
    cfg_ok = PI05Config(
        paligemma_variant="gemma_300m",
        action_expert_variant="gemma_300m",
        spatial_supervision_mode="metric_depth",
        device="cuda",
        push_to_hub=False,
        input_features={k: v for k, v in p_feats.items() if k != ACTION},
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg_ok.set_dataset_feature_metadata(ds_meta_sentinel.features)
    with torch.device("cuda"):
        pol = PI05Policy(cfg_ok, dataset_meta=ds_meta_sentinel)
    del pol
    torch.cuda.empty_cache()

    # Unscaled millimeter stats (max=65535.0, q99=4092.0) MUST fail fast with ValueError
    ds_meta_mm = _make_ds_meta(depth_unit="mm", use_galbot_cam_names=True)
    ds_meta_mm.stats["observation.depths.head_left"]["max"] = torch.full((1, 1, 1), 65535.0)
    ds_meta_mm.stats["observation.depths.head_left"]["q99"] = torch.full((1, 1, 1), 4092.0)
    with pytest.raises(ValueError, match="millimeter"):
        PI05Policy(cfg_ok, dataset_meta=ds_meta_mm)


@require_cuda
def test_gpu_split_anchor_weights_differential_lr_depth_rgb_key_and_wrist_dropout():
    # Put left_arm BEFORE head_left to prove depth_rgb_key slices non-zero camera index cleanly!
    ds_meta = _make_ds_meta(use_galbot_cam_names=True)
    p_feats = dataset_to_policy_features(ds_meta.features)
    ordered_inputs = {
        "observation.images.left_arm": p_feats["observation.images.left_arm"],
        "observation.images.head_left": p_feats["observation.images.head_left"],
        "observation.images.right_arm": p_feats["observation.images.right_arm"],
        "observation.depths.head_left": p_feats["observation.depths.head_left"],
        OBS_STATE: p_feats[OBS_STATE],
    }
    cfg = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype=torch.bfloat16,
        device="cuda",
        push_to_hub=False,
        chunk_size=8,
        n_action_steps=8,
        spatial_supervision_mode="metric_depth",
        spatial_capture_layer=12,
        spatial_loss_weight=0.25,
        depth_key="observation.depths.head_left",
        depth_rgb_key="observation.images.head_left",
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
        anchor_xyz_loss_weight=0.5,
        anchor_size_loss_weight=0.25,
        anchor_active_loss_weight=1.0,
        vlm_lr_multiplier=0.2,
        optimizer_lr=5e-5,
        scheduler_decay_lr=5e-6,
        wrist_camera_dropout_prob=1.0,
        rtc_training_max_delay=4,
        text_tokenizer_name=TOKENIZER_PATH,
        input_features=ordered_inputs,
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg.set_dataset_feature_metadata(ds_meta.features)
    with torch.device("cuda"):
        policy = PI05Policy(cfg, dataset_meta=ds_meta)

    try:
        # 1. Differential LR param groups cover 100% of trainable params with exact 0.2x VLM ratio
        param_groups = policy.get_optim_params()
        assert isinstance(param_groups, list) and len(param_groups) == 2
        assert param_groups[0]["lr"] == pytest.approx(5e-5)
        assert param_groups[1]["lr"] == pytest.approx(1e-5)
        grouped_ids = {id(p) for g in param_groups for p in g["params"]}
        trainable_ids = {id(p) for p in policy.parameters() if p.requires_grad}
        assert grouped_ids == trainable_ids
        opt = cfg.get_optimizer_preset().build(param_groups)
        sched = cfg.get_scheduler_preset().build(opt, num_training_steps=100)
        for _ in range(50):
            opt.step()
            sched.step()
        assert opt.param_groups[1]["lr"] == pytest.approx(opt.param_groups[0]["lr"] * 0.2, rel=1e-5)

        # 2. depth_rgb_key resolves index 1 (NOT 0!) and wrist dropout masks indices 0 & 2 in train(), never in eval()
        batch = _make_gpu_batch(bsize=2, chunk_size=8)
        present = [k for k in cfg.image_features if k in batch]
        assert policy._resolve_depth_rgb_camera(present) == (1, "observation.images.head_left")
        assert policy._resolve_wrist_camera_indices(present) == [0, 2]

        policy.train()
        imgs_tr, masks_tr = policy._preprocess_images(batch)
        assert not masks_tr[0].any() and not masks_tr[2].any()
        assert masks_tr[1].all()  # head_left NEVER dropped!
        assert imgs_tr[0].eq(-1.0).all() and imgs_tr[2].eq(-1.0).all()

        policy.eval()
        _, masks_ev = policy._preprocess_images(batch)
        assert all(m.all() for m in masks_ev)

        # 3. Split anchor_xyz + anchor_size + anchor_active loss + depth at non-zero head index + RTC
        policy.train()
        policy.zero_grad(set_to_none=True)
        loss, ldict = policy.forward(batch)
        assert torch.isfinite(loss)
        for k in (
            "loss",
            "loss_fm",
            "loss_robot",
            "loss_anchor_xyz",
            "loss_anchor_size",
            "loss_anchor_active",
            "loss_depth",
        ):
            assert k in ldict and math.isfinite(ldict[k]), f"Missing or non-finite {k}"
        loss.backward()

        # Pure inactive batch gives zero grad to BOTH anchor_xyz [16:19] and anchor_size [19:22]
        batch_inact = _make_gpu_batch(
            bsize=1, chunk_size=8, inactive_mask=torch.ones(1, 8, dtype=torch.bool, device="cuda")
        )
        policy.zero_grad(set_to_none=True)
        loss_i, ldict_i = policy.forward(batch_inact)
        assert ldict_i["loss_anchor_xyz"] == 0.0
        assert ldict_i["loss_anchor_size"] == 0.0
        loss_i.backward()
        assert float(policy.model.action_out_proj.bias.grad[16:22].abs().max().item()) == 0.0
    finally:
        del policy
        torch.cuda.empty_cache()


def test_physical_eval_23d_exact_metrics_postprocessor_recombine_and_ema(tmp_path: Path):
    from contextlib import nullcontext

    from lerobot.common.physical_eval import (
        append_physical_eval_record,
        compute_physical_batch_sums,
        run_physical_action_eval,
    )
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.optim.ema import EMA, ConstantEMAConfig

    # 1. Exact numeric checks on synthetic (B=2, H=6, D=23) with active, inactive, and padded frames
    state = torch.zeros(2, 22)
    state[:, :7] = 1.0  # left arm initial pose
    state[:, 8:15] = -0.5  # right arm initial pose

    target = torch.zeros(2, 6, 23)
    target[:, :, :7] = 1.0
    target[:, :, 7] = 0.08
    target[:, :, 8:15] = -0.5
    target[:, :, 15] = 0.02
    # Sample 0: active frames (0..3 valid, 4..5 padded with garbage)
    target[0, :4, 16:19] = torch.tensor([0.50, 0.10, 0.90])
    target[0, :4, 19:22] = torch.tensor([0.20, 0.15, 0.10])
    target[0, :4, 22] = 1.0
    target[0, 4:, :] = 999.0  # padded tail garbage -> MUST be excluded!
    # Sample 1: empty-table inactive episode (all 6 frames valid, gt_active=0)
    target[1, :, 16:22] = 999.0  # inactive anchor garbage -> MUST be excluded from xyz/size cm!
    target[1, :, 22] = 0.0

    pred = target.clone()
    pred[0, 4:, :] = -999.0
    pred[1, :, 16:22] = -999.0
    # Inject exact known errors:
    pred[:, :, :7] = target[:, :, :7] + 0.10   # left arm MAE = 0.10 rad, first_jump = 0.10
    pred[:, :, 8:15] = target[:, :, 8:15] - 0.20  # right arm MAE = 0.20 rad, first_jump = 0.20
    pred[:, :, 7] = target[:, :, 7] + 0.004    # gripper MAE = 4 mm
    pred[:, :, 15] = target[:, :, 15] - 0.006  # gripper MAE = 6 mm -> mean = 5 mm
    # Anchor 3D Euclidean error = sqrt(0.03^2 + 0.04^2 + 0^2) = 0.05 m = 5.0 cm
    pred[0, :4, 16] = target[0, :4, 16] + 0.03
    pred[0, :4, 17] = target[0, :4, 17] + 0.04
    # Anchor size MAE = mean(0.01, 0.02, 0.03) = 0.02 m = 2.0 cm
    pred[0, :4, 19] = target[0, :4, 19] + 0.01
    pred[0, :4, 20] = target[0, :4, 20] + 0.02
    pred[0, :4, 21] = target[0, :4, 21] + 0.03
    # Active acc: 4/4 active right, 5/6 inactive right (1 false positive on empty table)
    pred[0, :4, 22] = 0.9
    pred[1, :5, 22] = 0.1
    pred[1, 5, 22] = 0.8

    is_pad = torch.zeros(2, 6, dtype=torch.bool)
    is_pad[0, 4:] = True

    sums = compute_physical_batch_sums(
        pred,
        target,
        state,
        is_pad,
        action_names=ACTION_NAMES_23,
        state_names=STATE_NAMES_22,
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
    )
    res = {k: s / c for k, (s, c) in sums.items()}
    assert res["phys/arm_left_mae_rad"] == pytest.approx(0.10, abs=1e-5)
    assert res["phys/arm_right_mae_rad"] == pytest.approx(0.20, abs=1e-5)
    assert res["phys/arm_mae_rad"] == pytest.approx(0.15, abs=1e-5)
    assert res["phys/gripper_mae_mm"] == pytest.approx(5.0, abs=1e-4)
    assert res["phys/first_jump_arm_rad"] == pytest.approx(0.15, abs=1e-5)
    assert res["phys/step_delta_arm_rad"] == pytest.approx(0.0, abs=1e-5)
    assert res["phys/anchor_xyz_err_cm"] == pytest.approx(5.0, abs=1e-4)
    assert res["phys/anchor_size_mae_cm"] == pytest.approx(2.0, abs=1e-4)
    assert res["phys/anchor_active_acc"] == pytest.approx(9.0 / 10.0, abs=1e-6)
    assert res["phys/anchor_inactive_acc"] == pytest.approx(5.0 / 6.0, abs=1e-6)

    # 2. End-to-end run_physical_action_eval with Relative/Absolute + SplitAnchor postprocessor + EMA swap
    ds_meta = _make_ds_meta(use_galbot_cam_names=True)
    p_feats = dataset_to_policy_features(ds_meta.features)
    cfg = PI05Config(
        device="cpu",
        push_to_hub=False,
        chunk_size=4,
        n_action_steps=4,
        use_relative_actions=True,
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
        text_tokenizer_name=TOKENIZER_PATH,
        input_features={k: v for k, v in p_feats.items() if k != ACTION},
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg.action_feature_names = list(ACTION_NAMES_23)
    cfg.set_dataset_feature_metadata(ds_meta.features)
    pre, post = make_pi05_pre_post_processors(config=cfg, dataset_stats=ds_meta.stats)

    class _DummyPolicy(torch.nn.Module):
        def __init__(self, config: PI05Config):
            super().__init__()
            self.config = config
            self.offset = torch.nn.Parameter(torch.zeros(1))

        def predict_action_chunk(self, batch, *, noise=None):
            # Return normalized ground-truth action + self.offset so EMA vs live weights differ measurably
            return batch[ACTION] + self.offset

    dummy = _DummyPolicy(cfg)
    ema = EMA(dummy, ConstantEMAConfig(decay=0.999))
    # Live weight jumps to +10.0, while EMA stays near 0.0 -> EMA eval MUST yield ~0 error!
    with torch.no_grad():
        dummy.offset.fill_(10.0)

    raw_state = torch.zeros(2, 22)
    raw_state[:, :7] = 0.4
    raw_target = torch.zeros(2, 4, 23)
    raw_target[:, :, :7] = 0.5
    raw_target[:, :, 16:19] = torch.tensor([0.5, 0.0, 0.9])
    raw_target[:, :, 19:22] = torch.tensor([0.2, 0.2, 0.1])
    raw_target[:, :, 22] = 1.0
    fake_batch = {
        OBS_STATE: raw_state,
        ACTION: raw_target,
        "task": ["sort parcel", "sort parcel"],
    }
    fake_acc = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        num_processes=1,
        autocast=lambda: nullcontext(),
    )

    with ema.average_parameters(dummy):
        ema_metrics = run_physical_action_eval(
            policy=dummy,
            eval_dataloader=[fake_batch],
            preprocessor=pre,
            postprocessor=post,
            preprocess_batch_fn=pre,
            accelerator=fake_acc,
            action_names=ACTION_NAMES_23,
            state_names=STATE_NAMES_22,
            seed=42,
        )
    # Live parameter MUST be restored to 10.0 after EMA eval!
    assert float(dummy.offset.item()) == pytest.approx(10.0)
    assert ema_metrics["phys/arm_mae_rad"] == pytest.approx(0.0, abs=1e-4)
    assert ema_metrics["phys/anchor_xyz_err_cm"] == pytest.approx(0.0, abs=1e-3)
    assert ema_metrics["phys/anchor_active_acc"] == pytest.approx(1.0)

    append_physical_eval_record(tmp_path, step=500, metrics=ema_metrics, used_ema=True)
    lines = (tmp_path / "physical_eval_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["used_ema"] is True

    # 3. Config validation: offline_physical_eval_freq > 0 requires eval_split or eval_episodes
    with pytest.raises(ValueError, match="offline_physical_eval_freq"):
        TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="local/dummy"),
            policy=PI05Config(device="cpu", push_to_hub=False),
            output_dir=tmp_path / "bad_eval",
            offline_physical_eval_freq=500,
        ).validate()


@require_cuda
def test_gpu_vision_bf16_autocast_training_and_fused_adamw():
    """Verify opt-in vision_bf16_autocast_training runs SigLIP autocast in train(), keeps FP32 weights,
    and steps cleanly with 2-group differential-LR fused AdamW."""
    ds_meta = _make_ds_meta(use_galbot_cam_names=True)
    p_feats = dataset_to_policy_features(ds_meta.features)

    # Default stock behavior: _vision_autocast is False during train(), True during eval()
    pol_default = _make_small_gpu_policy(
        spatial_supervision_mode="none",
        dtype=torch.bfloat16,
        gradient_checkpointing=True,
    )
    img_cuda = torch.zeros(1, 3, 224, 224, device="cuda", dtype=torch.float32)
    pol_default.train()
    assert pol_default.model.paligemma_with_expert._vision_autocast(img_cuda) is False
    pol_default.eval()
    assert pol_default.model.paligemma_with_expert._vision_autocast(img_cuda) is True
    del pol_default
    torch.cuda.empty_cache()

    # Opt-in vision_bf16_autocast_training=True + vlm_lr_multiplier=0.2 + optimizer_fused=True
    cfg = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype=torch.bfloat16,
        device="cuda",
        push_to_hub=False,
        chunk_size=8,
        n_action_steps=8,
        spatial_supervision_mode="metric_depth",
        spatial_capture_layer=12,
        spatial_loss_weight=0.25,
        depth_key="observation.depths.head_left",
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
        gradient_checkpointing=True,
        vision_bf16_autocast_training=True,
        vlm_lr_multiplier=0.2,
        optimizer_lr=5.0e-5,
        optimizer_fused=True,
        text_tokenizer_name=TOKENIZER_PATH,
        input_features={k: v for k, v in p_feats.items() if k != ACTION},
        output_features={ACTION: p_feats[ACTION]},
    )
    cfg.set_dataset_feature_metadata(ds_meta.features)
    with torch.device("cuda"):
        policy = PI05Policy(cfg, dataset_meta=ds_meta)
    policy.train()

    # _vision_autocast enabled in train(), while stored vision weights stay float32
    assert policy.model.paligemma_with_expert._vision_autocast(img_cuda) is True
    assert next(policy.model.paligemma_with_expert.paligemma.model.vision_tower.parameters()).dtype == torch.float32
    assert next(policy.model.spatial_depth_head.parameters()).dtype == torch.float32

    opt_cfg = cfg.get_optimizer_preset()
    assert opt_cfg.fused is True
    optim = opt_cfg.build(policy.get_optim_params())
    assert len(optim.param_groups) == 2

    batch = _make_gpu_batch(bsize=2, chunk_size=8)
    optim.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, ldict = policy.forward(batch)
    assert torch.isfinite(loss)
    assert math.isfinite(ldict["loss_depth"])
    loss.backward()
    optim.step()

    # Weights remain finite and vision_tower stays float32 after fused AdamW step
    vision_p = next(policy.model.paligemma_with_expert.paligemma.model.vision_tower.parameters())
    assert vision_p.dtype == torch.float32
    assert torch.all(torch.isfinite(vision_p))
    del optim, policy
    torch.cuda.empty_cache()
