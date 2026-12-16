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
    defaults: dict = {
        "device": "cpu",
        "chunk_size": 10,
        "n_action_steps": 10,
        "use_relative_actions": True,
        "relative_exclude_joints": ["gripper", "chassis"],
        "action_feature_names": list(ACTION_NAMES_17),
        "state_feature_names": list(STATE_NAMES_28),
    }
    defaults.update(overrides)
    cfg = PI05Config(**defaults)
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


def test_stock_pi05_base_without_relative_steps_auto_injects_and_roundtrips(tmp_path: Path):
    """Stock HF lerobot/pi05_base JSONs omit relative/absolute steps; loading with overrides must not KeyError."""
    stats_32 = {
        OBS_STATE: {"q01": torch.full((32,), -1.0), "q99": torch.full((32,), 1.0)},
        ACTION: {"q01": torch.full((32,), -1.0), "q99": torch.full((32,), 1.0)},
    }
    feats_32_in = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,))}
    feats_32_out = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(32,))}
    norm_map = {FeatureType.STATE: NormalizationMode.QUANTILES, FeatureType.ACTION: NormalizationMode.QUANTILES}

    # Intentionally omit RelativeActionsProcessorStep and AbsoluteActionsProcessorStep
    pre_stock = PolicyProcessorPipeline(
        steps=[
            NormalizerProcessorStep(features={**feats_32_in, **feats_32_out}, norm_map=norm_map, stats=stats_32),
            Pi05PrepareStateTokenizerProcessorStep(max_state_dim=32),
            DeviceProcessorStep(device="cpu"),
        ],
        name="policy_preprocessor",
    )
    post_stock = PolicyProcessorPipeline(
        steps=[
            UnnormalizerProcessorStep(features=feats_32_out, norm_map=norm_map, stats=stats_32),
            DeviceProcessorStep(device="cpu"),
        ],
        name="policy_postprocessor",
    )
    pre_stock.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    post_stock.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")

    cfg = _make_28s_17a_config()
    stats_28_17 = {
        OBS_STATE: {"q01": torch.full((28,), -2.0), "q99": torch.full((28,), 2.0)},
        ACTION: {"q01": torch.full((17,), -1.0), "q99": torch.full((17,), 1.0)},
    }
    pre, post = make_pi05_pre_post_processors_from_pretrained(
        config=cfg,
        pretrained_path=tmp_path,
        dataset_stats=stats_28_17,
        preprocessor_overrides={
            "relative_actions_processor": {
                "enabled": True,
                "exclude_joints": ["gripper"],  # chassis still auto-appended
                "action_names": list(ACTION_NAMES_17),
                "state_names": list(STATE_NAMES_28),
            }
        },
        postprocessor_overrides={"absolute_actions_processor": {"enabled": True}},
    )

    step_types_pre = [type(s) for s in pre.steps]
    step_types_post = [type(s) for s in post.steps]
    assert step_types_pre.index(RelativeActionsProcessorStep) < step_types_pre.index(NormalizerProcessorStep)
    assert step_types_post.index(AbsoluteActionsProcessorStep) > step_types_post.index(UnnormalizerProcessorStep)

    rel_step = next(s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep))
    abs_step = next(s for s in post.steps if isinstance(s, AbsoluteActionsProcessorStep))
    assert abs_step.relative_step is rel_step
    assert "chassis" in rel_step.exclude_joints

    # End-to-end roundtrip through pre -> post recovers exact absolute 17D action
    state = torch.linspace(-0.5, 0.5, 28, dtype=torch.float32).unsqueeze(0)
    action = torch.linspace(-0.3, 0.3, 17, dtype=torch.float32).view(1, 1, 17).expand(1, 4, 17).clone()
    out_pre = pre({OBS_STATE: state, ACTION: action, "task": "pick up parcel"})
    out_post = post(out_pre[ACTION])
    torch.testing.assert_close(out_post, action, atol=1e-5, rtol=1e-5)


def test_state_tokenizer_rejects_non_finite_and_supports_rank_seeded_rng():
    step = Pi05PrepareStateTokenizerProcessorStep(
        max_state_dim=32,
        state_dropout_prob=0.3,
        state_joint_dropout_prob=0.3,
        state_dropout_preserve_from_dim=16,
        state_joint_noise_std=0.05,
    )
    bad_state = torch.zeros((1, 28), dtype=torch.float32)
    bad_state[0, 16] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        step(
            {
                TransitionKey.OBSERVATION: {OBS_STATE: bad_state},
                TransitionKey.COMPLEMENTARY_DATA: {"task": ["task"]},
            }
        )

    good_state = torch.zeros((8, 28), dtype=torch.float32)
    trans = {
        TransitionKey.OBSERVATION: {OBS_STATE: good_state},
        TransitionKey.COMPLEMENTARY_DATA: {"task": ["task"] * 8},
    }
    step.set_training(True, seed=1000)
    out_r0_a = step(trans)[TransitionKey.COMPLEMENTARY_DATA]["task"]
    step.set_training(True, seed=1000)
    out_r0_b = step(trans)[TransitionKey.COMPLEMENTARY_DATA]["task"]
    step.set_training(True, seed=11007)
    out_r1 = step(trans)[TransitionKey.COMPLEMENTARY_DATA]["task"]

    assert out_r0_a == out_r0_b
    assert out_r0_a != out_r1


def test_relative_action_processor_3d_state_anchor_index_minus_one():
    """History-ordered 3D state (Pi0.5 MEM) must anchor on index -1 when state_anchor_index=-1."""
    rel_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper", "chassis"],
        action_names=list(ACTION_NAMES_17),
        state_names=list(STATE_NAMES_28),
        state_anchor_index=-1,
    )
    abs_step = AbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)

    state_hist = torch.zeros((2, 4, 28), dtype=torch.float32)
    state_hist[:, 0, :7] = 10.0  # stale t-3 frame
    state_hist[:, -1, :7] = 1.0  # current t=0 frame
    action = torch.zeros((2, 5, 17), dtype=torch.float32)
    action[:, :, :7] = 1.25
    action[:, :, 16] = 0.4

    out_rel = rel_step({TransitionKey.OBSERVATION: {OBS_STATE: state_hist}, TransitionKey.ACTION: action})
    torch.testing.assert_close(out_rel[TransitionKey.ACTION][:, :, :7], torch.full((2, 5, 7), 0.25))
    torch.testing.assert_close(out_rel[TransitionKey.ACTION][:, :, 16], torch.full((2, 5), 0.4))
    assert rel_step.get_config()["state_anchor_index"] == -1

    out_abs = abs_step({TransitionKey.ACTION: out_rel[TransitionKey.ACTION]})
    torch.testing.assert_close(out_abs[TransitionKey.ACTION], action)


def test_fix_pytorch_state_dict_keys_preserves_existing_embed_tokens():
    embed_key_full = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    embed_key_short = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    lm_key = "paligemma_with_expert.paligemma.lm_head.weight"
    embed_w = torch.full((4, 4), 7.0)
    lm_w = torch.full((4, 4), 2.0)

    # Case 1: both keys present, lm_head comes AFTER embed_tokens -> must NOT overwrite embed_tokens
    sd_both = {embed_key_full: embed_w.clone(), lm_key: lm_w.clone()}
    fixed_both = PI05Policy._fix_pytorch_state_dict_keys(SimpleNamespace(), sd_both, {})
    torch.testing.assert_close(fixed_both[embed_key_full], embed_w)
    torch.testing.assert_close(fixed_both[lm_key], lm_w)

    sd_both_short = {embed_key_short: embed_w.clone(), lm_key: lm_w.clone()}
    fixed_both_short = PI05Policy._fix_pytorch_state_dict_keys(SimpleNamespace(), sd_both_short, {})
    torch.testing.assert_close(fixed_both_short[embed_key_short], embed_w)
    assert embed_key_full not in fixed_both_short

    # Case 2: only lm_head present -> populates embed_tokens from lm_head
    sd_lm_only = {lm_key: lm_w.clone()}
    fixed_lm = PI05Policy._fix_pytorch_state_dict_keys(SimpleNamespace(), sd_lm_only, {})
    torch.testing.assert_close(fixed_lm[embed_key_full], lm_w)


def test_pi05_forward_warns_when_chassis_weight_set_without_resolved_chassis_dim(caplog):
    cfg = _make_28s_17a_config(chassis_loss_weight=3.0)
    cfg.action_feature_names = None
    cfg.chassis_action_dim = None
    pol = _StubPolicy(cfg, torch.ones(17))
    batch = {
        "observation.images.base_0_rgb": torch.rand(1, 3, 224, 224),
        OBS_STATE: torch.zeros(1, 28),
        ACTION: torch.zeros(1, 10, 17),
        OBS_LANGUAGE_TOKENS: torch.ones(1, 8, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 8, dtype=torch.bool),
    }
    with caplog.at_level("WARNING"):
        pol.forward(batch)
    assert any("chassis_loss_weight" in r.message for r in caplog.records)


def test_physical_eval_17d_chassis_yaw_integral_and_per_task_breakdown(tmp_path: Path):
    import json
    import math

    from lerobot.common.physical_eval import (
        _resolve_action_groups,
        append_physical_eval_record,
        compute_physical_batch_sums,
    )
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts.lerobot_train import _select_stratified_eval_indices

    groups = _resolve_action_groups(17, ACTION_NAMES_17, STATE_NAMES_28)
    assert groups["chassis_dims"] == [16]
    assert 16 not in groups["arm_dims"]
    assert 16 not in groups["manipulator_dims"]
    assert groups["grippers"] == [7, 15]
    assert len(groups["left_arm"]) == 7 and len(groups["right_arm"]) == 7

    # Batch of 3 samples (one per task: task 0 rotating +0.5, task 1 rotating -0.4, task 2 static 0.0)
    B, H, D = 3, 30, 17
    target = torch.zeros((B, H, D), dtype=torch.float32)
    pred = torch.zeros((B, H, D), dtype=torch.float32)
    state = torch.zeros((B, 28), dtype=torch.float32)

    # Arm error: left arm +0.1 rad, right arm +0.2 rad -> overall arm MAE = 0.15 rad
    pred[:, :, 0:7] = 0.1
    pred[:, :, 8:15] = 0.2
    # Gripper error: 0.005 m = 5.0 mm
    pred[:, :, 7] = 0.005
    pred[:, :, 15] = 0.005
    # Chassis angular velocity (rad/s) @ 30 Hz (H=30 -> 1.0 s chunk)
    target[0, :, 16] = 0.5
    pred[0, :, 16] = 0.6  # err=0.1 rad/s, same sign (+), yaw integral err = 0.1 rad = 5.729578 deg
    target[1, :, 16] = -0.4
    pred[1, :, 16] = 0.1  # err=0.5 rad/s, wrong sign, yaw integral err = 0.5 rad = 28.64789 deg
    target[2, :, 16] = 0.0
    pred[2, :, 16] = 0.02  # idle err=0.02 rad/s, yaw integral err = 0.02 rad = 1.145916 deg

    task_indices = torch.tensor([0, 1, 2], dtype=torch.long)
    sums = compute_physical_batch_sums(
        pred,
        target,
        state,
        action_is_pad=None,
        action_names=ACTION_NAMES_17,
        state_names=STATE_NAMES_28,
        task_indices=task_indices,
        fps=30.0,
    )
    metrics = {k: s / c for k, (s, c) in sums.items()}

    assert metrics["phys/arm_left_mae_rad"] == pytest.approx(0.1, abs=1e-5)
    assert metrics["phys/arm_right_mae_rad"] == pytest.approx(0.2, abs=1e-5)
    assert metrics["phys/arm_mae_rad"] == pytest.approx(0.15, abs=1e-5)
    assert metrics["phys/gripper_mae_mm"] == pytest.approx(5.0, abs=1e-4)
    assert metrics["phys/chassis_active_mae_rad_s"] == pytest.approx(0.3, abs=1e-5)
    assert metrics["phys/chassis_idle_mae_rad_s"] == pytest.approx(0.02, abs=1e-5)
    assert metrics["phys/chassis_dir_acc"] == pytest.approx(0.5, abs=1e-5)
    assert metrics["phys_t0/chassis_dir_acc"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["phys_t1/chassis_dir_acc"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["phys_t0/chassis_yaw_integral_err_deg"] == pytest.approx(0.1 * 180.0 / math.pi, abs=1e-4)
    assert "phys_t2/chassis_active_mae_rad_s" not in metrics
    assert metrics["phys_t2/chassis_idle_mae_rad_s"] == pytest.approx(0.02, abs=1e-5)

    # JSONL record append
    append_physical_eval_record(tmp_path, 3120, metrics, used_ema=True)
    lines = (tmp_path / "physical_eval_metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["step"] == 3120 and rec["used_ema"] is True
    assert rec["metrics"]["phys/arm_mae_rad"] == pytest.approx(0.15, abs=1e-5)

    # Stratified eval index selection across 3 tasks & 8 episodes -> exact 512 (171/171/170)
    ep_lengths = [(0, 7, 425), (0, 24, 400), (0, 42, 493), (1, 57, 604), (1, 74, 548), (1, 92, 565), (2, 122, 367), (2, 150, 353)]
    t_arr = np.concatenate([np.full(n, t, dtype=np.int64) for t, _, n in ep_lengths])
    e_arr = np.concatenate([np.full(n, e, dtype=np.int64) for _, e, n in ep_lengths])
    sel = _select_stratified_eval_indices(t_arr, e_arr, 512)
    assert len(sel) == 512
    assert int((t_arr[sel] == 0).sum()) == 171
    assert int((t_arr[sel] == 1).sum()) == 171
    assert int((t_arr[sel] == 2).sum()) == 170
    assert set(e_arr[sel].tolist()) == {7, 24, 42, 57, 74, 92, 122, 150}

    # Config validation: offline_physical_eval_freq > 0 requires eval_split > 0 or eval_episodes
    cfg_bad = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/dummy", eval_split=0.0, eval_episodes=None),
        policy=_make_28s_17a_config(push_to_hub=False),
        output_dir=tmp_path / "out_bad",
        offline_physical_eval_freq=100,
    )
    with pytest.raises(ValueError, match="offline_physical_eval_freq"):
        cfg_bad.validate()

    cfg_ok = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/dummy", eval_split=0.0, eval_episodes=[7, 24]),
        policy=_make_28s_17a_config(push_to_hub=False),
        output_dir=tmp_path / "out_ok",
        offline_physical_eval_freq=100,
    )
    cfg_ok.validate()


def test_policy_runner_enforces_28d_state_feature_names_and_server_yaml_parses():
    import draccus

    from lerobot.inference import ExecutionMode, FeatureSpec, PolicyRunner
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.remote_inference import ServerConfig

    # Verify the production 28D/17D server YAML parses cleanly via draccus.
    yaml_path = (
        Path(__file__).resolve().parents[3] / "configs" / "remote_server_pi05_galbot_g1_ft12d_chassis.yaml"
    )
    with draccus.config_type("yaml"):
        server_cfg = draccus.parse(ServerConfig, config_path=str(yaml_path), args=[])
    assert server_cfg.deployment == "galbot_g1_ft12d_chassis_pi05"
    assert server_cfg.model.compile_model is False
    assert server_cfg.execution.supported_modes == ["rtc_trained", "chunk"]
    assert server_cfg.execution.rtc.enabled is True
    assert server_cfg.execution.rtc.mode == "trained"
    assert server_cfg.execution.rtc.execution_horizon == 20
    assert server_cfg.action_feature is not None
    assert server_cfg.action_feature.shape == (17,)
    assert server_cfg.action_feature.names == tuple(ACTION_NAMES_17)
    state_spec = next(f for f in server_cfg.features if f.name == OBS_STATE)
    assert state_spec.shape == (28,)
    assert state_spec.names == tuple(STATE_NAMES_28)

    # Build a lightweight stub policy to exercise PolicyRunner's state_feature_names contract.
    cfg = _make_28s_17a_config(
        rtc_training_max_delay=15,
        chunk_size=50,
        n_action_steps=50,
    )
    cfg.rtc_config = RTCConfig(enabled=True, mode="trained", execution_horizon=20)
    pol = _StubPolicy(cfg, torch.ones(17))
    rel = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper", "chassis"],
        action_names=list(ACTION_NAMES_17),
        state_names=list(STATE_NAMES_28),
    )
    pre = PolicyProcessorPipeline(steps=[rel], name="pre")
    post = PolicyProcessorPipeline(
        steps=[AbsoluteActionsProcessorStep(enabled=True, relative_step=rel)],
        name="post",
    )

    # Matching 28D state names + 17D action names -> accepted.
    runner = PolicyRunner(
        pol,
        pre,
        post,
        action_interval=1.0 / 30.0,
        features=tuple(server_cfg.features),
        action_feature=server_cfg.action_feature,
        modes=(ExecutionMode.RTC_TRAINED, ExecutionMode.CHUNK),
        robot_type="galbot_one_golf",
        language_enabled=False,
    )
    assert runner.capabilities.training_max_delay == 15

    # Swapping left/right wrist F/T channels in observation.state.names -> rejected at startup!
    swapped_state_names = tuple(STATE_NAMES_28[:16] + STATE_NAMES_28[22:28] + STATE_NAMES_28[16:22])
    bad_features = tuple(
        FeatureSpec(
            name=f.name,
            shape=f.shape,
            dtype=f.dtype,
            kind=f.kind,
            names=swapped_state_names if f.name == OBS_STATE else f.names,
            semantics=f.semantics,
        )
        for f in server_cfg.features
    )
    with pytest.raises(ValueError, match="state_feature_names"):
        PolicyRunner(
            pol,
            pre,
            post,
            action_interval=1.0 / 30.0,
            features=bad_features,
            action_feature=server_cfg.action_feature,
            modes=(ExecutionMode.RTC_TRAINED, ExecutionMode.CHUNK),
            robot_type="galbot_one_golf",
            language_enabled=False,
        )

    # Omitting observation.state.names -> also rejected when checkpoint declares state_feature_names.
    unnamed_features = tuple(
        FeatureSpec(
            name=f.name,
            shape=f.shape,
            dtype=f.dtype,
            kind=f.kind,
            names=() if f.name == OBS_STATE else f.names,
            semantics=f.semantics,
        )
        for f in server_cfg.features
    )
    with pytest.raises(ValueError, match="state_feature_names"):
        PolicyRunner(
            pol,
            pre,
            post,
            action_interval=1.0 / 30.0,
            features=unnamed_features,
            action_feature=server_cfg.action_feature,
            modes=(ExecutionMode.RTC_TRAINED, ExecutionMode.CHUNK),
            robot_type="galbot_one_golf",
            language_enabled=False,
        )


def test_load_deployment_compile_model_override(tmp_path: Path, monkeypatch):
    from lerobot.inference import FeatureSpec
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.remote_inference import ExecutionConfig, ModelConfig, ServerConfig
    from lerobot.remote_inference import deployment as serving
    from lerobot.transport import ZenohConfig
    from tests.inference.policy_helpers import processors, tiny_config

    # Checkpoint without compile_model field (ACT) must reject compile_model override cleanly.
    ckpt = tmp_path / "act_ckpt"
    act_cfg = tiny_config()
    ACTPolicy(act_cfg).save_pretrained(ckpt)
    pre, post = processors(act_cfg)
    pre.save_pretrained(ckpt)
    post.save_pretrained(ckpt)

    cfg = ServerConfig(
        deployment="act_test",
        model=ModelConfig(repo_or_path=str(ckpt), device="cpu", tf32=None, compile_model=True),
        execution=ExecutionConfig(warmup_calls=1),
        zenoh=ZenohConfig(listen_endpoints=["tcp/127.0.0.1:7447"]),
        semantics="radians",
        features=[FeatureSpec(key, (3,), "float32", semantics="radians") for key in act_cfg.input_features],
        action_feature=FeatureSpec("action", (3,), "float32", semantics="radians"),
    )
    with pytest.raises(ValueError, match="compile_model"):
        serving.load_deployment(cfg)

    # Checkpoint with compile_model field receives the override before from_pretrained is called.
    seen: list[bool] = []
    pi05_cfg = _make_28s_17a_config(compile_model=False, push_to_hub=False)

    monkeypatch.setattr(
        serving.PreTrainedConfig, "from_pretrained", classmethod(lambda cls, *a, **k: pi05_cfg)
    )

    def _capture_from_pretrained(path, config):
        seen.append(config.compile_model)
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(
        serving, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=_capture_from_pretrained)
    )
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        serving.load_deployment(cfg)
    assert seen == [True]
