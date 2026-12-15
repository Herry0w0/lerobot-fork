#!/usr/bin/env python
"""Unit tests for Pi0.5 28D state (16D joints + 12D wrist F/T) and 17D action (16D + 1D chassis)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import (
    Pi05PrepareStateTokenizerProcessorStep,
    make_pi05_pre_post_processors,
    make_pi05_pre_post_processors_from_pretrained,
    processor_eval_mode,
    set_processor_training,
)
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

ARM_NAMES_16 = [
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
]
WRIST_FT_12 = [
    "left_wrist_fx",
    "left_wrist_fy",
    "left_wrist_fz",
    "left_wrist_tx",
    "left_wrist_ty",
    "left_wrist_tz",
    "right_wrist_fx",
    "right_wrist_fy",
    "right_wrist_fz",
    "right_wrist_tx",
    "right_wrist_ty",
    "right_wrist_tz",
]
STATE_NAMES_28 = ARM_NAMES_16 + WRIST_FT_12
ACTION_NAMES_17 = ARM_NAMES_16 + ["chassis_angular_vel_z"]


def _make_28s_17a_config(**overrides) -> PI05Config:
    cfg = PI05Config(
        device="cpu",
        chunk_size=10,
        n_action_steps=10,
        use_relative_actions=True,
        relative_exclude_joints=["gripper", "chassis"],
        action_feature_names=list(ACTION_NAMES_17),
        state_feature_names=list(STATE_NAMES_28),
        **overrides,
    )
    cfg.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(28,)),
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.images.left_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.images.right_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    cfg.output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(17,)),
    }
    return cfg


def test_config_syncs_28d_state_from_dataset_and_auto_excludes_chassis():
    # Simulate loading pi05_base where input_features[OBS_STATE] starts as (32,)
    cfg = PI05Config(
        device="cpu",
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],  # intentionally omit chassis to test auto-exclusion
        action_feature_names=list(ACTION_NAMES_17),
    )
    cfg.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,)),
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(17,))}

    cfg.set_dataset_feature_metadata(
        {
            OBS_STATE: {"dtype": "float32", "shape": [28], "names": list(STATE_NAMES_28)},
            ACTION: {"dtype": "float32", "shape": [17], "names": list(ACTION_NAMES_17)},
        }
    )
    cfg.validate_features()

    assert cfg.input_features[OBS_STATE].shape == (28,)
    assert cfg.state_feature_names == STATE_NAMES_28
    assert "chassis" in cfg.relative_exclude_joints


def test_relative_action_processor_28s_17a_roundtrip_and_mismatch_guard():
    rel_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper", "chassis"],
        action_names=list(ACTION_NAMES_17),
        state_names=list(STATE_NAMES_28),
    )
    abs_step = AbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)

    state = torch.zeros((2, 28), dtype=torch.float32)
    state[:, :7] = 1.2
    state[:, 7] = 0.08
    state[:, 8:15] = -0.7
    state[:, 15] = 0.03
    state[:, 16:28] = 85.0  # Heavy box clamping wrist F/T (must NEVER leak into action[:, 16]!)

    action = torch.zeros((2, 10, 17), dtype=torch.float32)
    action[:, :, :7] = 1.35
    action[:, :, 7] = 0.02
    action[:, :, 8:15] = -0.55
    action[:, :, 15] = 0.10
    action[:, :, 16] = 0.50  # chassis_angular_vel_z

    transition = {TransitionKey.OBSERVATION: {OBS_STATE: state}, TransitionKey.ACTION: action}
    rel_out = rel_step(transition)
    rel_act = rel_out[TransitionKey.ACTION]

    # Arm joints are relative deltas; grippers & chassis stay strictly absolute!
    torch.testing.assert_close(rel_act[:, :, :7], torch.full((2, 10, 7), 0.15))
    torch.testing.assert_close(rel_act[:, :, 7], torch.full((2, 10), 0.02))
    torch.testing.assert_close(rel_act[:, :, 8:15], torch.full((2, 10, 7), 0.15))
    torch.testing.assert_close(rel_act[:, :, 15], torch.full((2, 10), 0.10))
    torch.testing.assert_close(rel_act[:, :, 16], torch.full((2, 10), 0.50))

    # Postprocessor recovers exact original absolute 17D action
    rec_out = abs_step({TransitionKey.ACTION: rel_act})
    torch.testing.assert_close(rec_out[TransitionKey.ACTION], action)

    # Guard: forgetting "chassis" in exclude_joints must FAIL FAST instead of subtracting left_wrist_fx!
    bad_rel = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper"],
        action_names=list(ACTION_NAMES_17),
        state_names=list(STATE_NAMES_28),
    )
    with pytest.raises(ValueError, match="chassis_angular_vel_z.*left_wrist_fx"):
        bad_rel(transition)


def test_state_tokenizer_clips_ft_outliers_and_supports_3mode_dropout():
    step = Pi05PrepareStateTokenizerProcessorStep(
        max_state_dim=32,
        include_state_in_prompt=True,
        state_dropout_prob=0.0,
        state_joint_dropout_prob=1.0,
        state_dropout_preserve_from_dim=16,
        state_joint_noise_std=0.0,
    )

    # Include extreme normalized F/T spikes (< -1.0 and > +1.0) that previously emitted `-1` tokens!
    state = torch.zeros((2, 28), dtype=torch.float32)
    state[:, 16] = -2.8
    state[:, 17] = 3.5
    state[:, 18:] = 0.0

    transition = {
        TransitionKey.OBSERVATION: {OBS_STATE: state},
        TransitionKey.COMPLEMENTARY_DATA: {
            "task": [
                "Use both arms to lift the cardboard box, rotate left, and place it onto the left conveyor belt",
                "Use the right arm to pick up the soft parcel, rotate left, and place it onto the left conveyor belt",
            ]
        },
    }

    # Default eval mode (_training=False): emits full 28D State: with clipped [0..255] bins, NO dropout
    out_eval = step(transition)
    prompts_eval = out_eval[TransitionKey.COMPLEMENTARY_DATA]["task"]
    for p in prompts_eval:
        assert ", State: " in p and ";\nAction: " in p
        bins = [int(tok) for tok in p.split(", State: ")[1].split(";\nAction: ")[0].split()]
        assert len(bins) == 28
        assert all(0 <= b <= 255 for b in bins)
        assert bins[16] == 0
        assert bins[17] == 255

    # Training mode with state_joint_dropout_prob=1.0: drops [0:16] and emits 12D Force:
    step.set_training(True)
    out_force = step(transition)
    for p in out_force[TransitionKey.COMPLEMENTARY_DATA]["task"]:
        assert ", Force: " in p and ", State: " not in p
        bins = [int(tok) for tok in p.split(", Force: ")[1].split(";\nAction: ")[0].split()]
        assert len(bins) == 12
        assert bins[0] == 0 and bins[1] == 255

    # Full state dropout (state_dropout_prob=1.0)
    step_full_drop = Pi05PrepareStateTokenizerProcessorStep(
        max_state_dim=32, state_dropout_prob=1.0, state_joint_dropout_prob=0.0
    )
    step_full_drop.set_training(True)
    out_drop = step_full_drop(transition)
    for p in out_drop[TransitionKey.COMPLEMENTARY_DATA]["task"]:
        assert ", State: " not in p and ", Force: " not in p
        assert p.endswith(";\nAction: ")

    # processor_eval_mode temporarily disables training mode and restores it afterwards
    pipe = SimpleNamespace(steps=[step])
    set_processor_training(pipe, True)
    assert step.training is True
    with processor_eval_mode(pipe):
        assert step.training is False
    assert step.training is True


def test_pretrained_processor_override_aligns_32d_checkpoint_to_28s_17a(tmp_path: Path):
    # Save a mock stock 32D/32D pretrained processor (mimicking lerobot/pi05_base)
    stats_32 = {
        OBS_STATE: {"q01": torch.full((32,), -1.0), "q99": torch.full((32,), 1.0)},
        ACTION: {"q01": torch.full((32,), -1.0), "q99": torch.full((32,), 1.0)},
    }
    feats_32_in = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,))}
    feats_32_out = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(32,))}
    norm_map = {FeatureType.STATE: NormalizationMode.QUANTILES, FeatureType.ACTION: NormalizationMode.QUANTILES}

    rel_base = RelativeActionsProcessorStep(enabled=False)
    pre_base = PolicyProcessorPipeline(
        steps=[
            rel_base,
            NormalizerProcessorStep(features={**feats_32_in, **feats_32_out}, norm_map=norm_map, stats=stats_32),
            Pi05PrepareStateTokenizerProcessorStep(max_state_dim=32),
            DeviceProcessorStep(device="cpu"),
        ],
        name="policy_preprocessor",
    )
    post_base = PolicyProcessorPipeline(
        steps=[
            UnnormalizerProcessorStep(features=feats_32_out, norm_map=norm_map, stats=stats_32),
            AbsoluteActionsProcessorStep(enabled=False, relative_step=rel_base),
        ],
        name="policy_postprocessor",
    )
    pre_base.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    post_base.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")

    # Now reload for our 28D state + 17D action config!
    cfg = _make_28s_17a_config(
        state_dropout_prob=0.20,
        state_joint_dropout_prob=0.25,
        state_dropout_preserve_from_dim=16,
        state_joint_noise_std=0.02,
    )
    stats_28_17 = {
        OBS_STATE: {"q01": torch.full((28,), -2.0), "q99": torch.full((28,), 2.0)},
        ACTION: {"q01": torch.full((17,), -0.5), "q99": torch.full((17,), 0.5)},
    }
    pre, post = make_pi05_pre_post_processors_from_pretrained(
        config=cfg,
        pretrained_path=tmp_path,
        dataset_stats=stats_28_17,
    )

    rel_loaded = next(s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep))
    state_loaded = next(s for s in pre.steps if isinstance(s, Pi05PrepareStateTokenizerProcessorStep))
    norm_loaded = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    abs_loaded = next(s for s in post.steps if isinstance(s, AbsoluteActionsProcessorStep))

    assert rel_loaded.enabled is True
    assert "chassis" in rel_loaded.exclude_joints
    assert rel_loaded.action_names == ACTION_NAMES_17
    assert rel_loaded.state_names == STATE_NAMES_28
    assert norm_loaded.features[OBS_STATE].shape == (28,)
    assert norm_loaded.features[ACTION].shape == (17,)
    assert state_loaded.state_dropout_prob == pytest.approx(0.20)
    assert state_loaded.state_joint_dropout_prob == pytest.approx(0.25)
    assert state_loaded.state_dropout_preserve_from_dim == 16
    assert abs_loaded.enabled is True


class _StubModel(nn.Module):
    def __init__(self, per_dim_loss: torch.Tensor):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.per_dim_loss = per_dim_loss

    def sample_noise(self, shape, device):
        return torch.zeros(shape, device=device)

    def sample_time(self, batch_size, device):
        return torch.full((batch_size,), 0.5, device=device)

    def forward(self, images, img_masks, tokens, masks, actions, noise, time, **kwargs):
        b, t, d = actions.shape
        out = torch.zeros((b, t, d), device=actions.device, dtype=torch.float32)
        out[:, :, : len(self.per_dim_loss)] = self.per_dim_loss.to(actions.device)
        return out


class _StubPolicy(PI05Policy):
    def __init__(self, config: PI05Config, per_dim_loss: torch.Tensor):
        nn.Module.__init__(self)
        self.config = config
        self.model = _StubModel(per_dim_loss)


def test_pi05_forward_17d_chassis_loss_weighting_and_group_logging():
    # Dims 0..15 have loss 1.0; dim 16 (chassis) has loss 5.0
    per_dim = torch.ones(17, dtype=torch.float32)
    per_dim[16] = 5.0

    cfg_w1 = _make_28s_17a_config(chassis_loss_weight=1.0)
    cfg_w3 = _make_28s_17a_config(chassis_loss_weight=3.0)
    p1 = _StubPolicy(cfg_w1, per_dim)
    p3 = _StubPolicy(cfg_w3, per_dim)

    batch = {
        "observation.images.base_0_rgb": torch.rand(2, 3, 224, 224),
        "observation.images.left_wrist_0_rgb": torch.rand(2, 3, 224, 224),
        "observation.images.right_wrist_0_rgb": torch.rand(2, 3, 224, 224),
        OBS_STATE: torch.zeros(2, 28),
        ACTION: torch.zeros(2, 10, 17),
        OBS_LANGUAGE_TOKENS: torch.ones(2, 8, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(2, 8, dtype=torch.bool),
    }

    loss1, d1 = p1.forward(batch)
    loss3, d3 = p3.forward(batch)

    # Unweighted: (16 * 1.0 + 1 * 5.0) / 17 = 21 / 17
    assert loss1.item() == pytest.approx(21.0 / 17.0, rel=1e-5)
    # Weighted (chassis_loss_weight=3.0): (16 * 1.0 + 3 * 5.0) / 19 = 31 / 19
    assert loss3.item() == pytest.approx(31.0 / 19.0, rel=1e-5)

    assert d3["loss_arm"] == pytest.approx(1.0, rel=1e-5)
    assert d3["loss_gripper"] == pytest.approx(1.0, rel=1e-5)
    assert d3["loss_chassis"] == pytest.approx(5.0, rel=1e-5)
    assert len(d3["loss_per_dim"]) == 17

    # Also verify reduction="none" (for RA-BC sample weighting compatibility)
    per_sample, _ = p3.forward(batch, reduction="none")
    assert per_sample.shape == (2,)
    torch.testing.assert_close(per_sample, torch.full((2,), 31.0 / 19.0))


def test_vlm_lr_multiplier_splits_param_groups():
    class _MiniParamsPolicy(PI05Policy):
        def __init__(self, config: PI05Config):
            nn.Module.__init__(self)
            self.config = config
            self.model = nn.Module()
            self.model.paligemma_with_expert = nn.Module()
            self.model.paligemma_with_expert.paligemma = nn.Linear(4, 4)
            self.model.paligemma_with_expert.gemma_expert = nn.Linear(4, 4)
            self.model.action_out_proj = nn.Linear(4, 32)

    cfg = _make_28s_17a_config(optimizer_lr=5e-5, vlm_lr_multiplier=0.2)
    pol = _MiniParamsPolicy(cfg)
    groups = pol.get_optim_params()
    assert isinstance(groups, list) and len(groups) == 2
    lrs = sorted(g["lr"] for g in groups)
    assert lrs[0] == pytest.approx(1e-5)
    assert lrs[1] == pytest.approx(5e-5)
