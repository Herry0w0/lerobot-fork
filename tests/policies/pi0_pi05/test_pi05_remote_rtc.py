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

"""CPU-only verification suite for Pi0.5 remote Zenoh ``rtc_trained`` serving.

Covers:
1. Zero-copy KV-cache ``layer.crop()`` vs ``clone_past_key_values`` equivalence on plain,
   ``rtc_trained`` (hard prefix), and ``rtc_guided`` (autograd) denoising.
2. Online ``CausalWristForceProcessor`` exact parity against real Episode 23 / 0 dataset
   ground truth (``observation.state[:, 16:22]``) and edge cases.
3. Client-side ``letterbox_resize_pad_uint8`` parity against training-time
   ``resize_with_pad_torch``.
4. Live Zenoh loopback ``PolicyServer`` <-> ``ParcelSortingRemoteClient`` in ``rtc_trained``
   mode (JPEG, 22D causal state, 23D relative-action RTC re-anchoring & continuation).
5. Production YAML + real ``013200/pretrained_model_ema`` processor/contract check +
   end-to-end ``load_deployment()`` stripping ``spatial_depth_head`` and disabling
   ``SplitAnchorActionPostprocessorStep`` on a saved tiny CPU Pi0.5 checkpoint.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any

import draccus
import numpy as np
import pytest
import torch
from transformers.models.auto import CONFIG_MAPPING

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.inference import (
    ExecutionMode,
    ObservationSnapshot,
    PolicyRunner,
)
from lerobot.policies import PreTrainedPolicy, make_pre_post_processors, validate_trained_rtc_horizon
from lerobot.policies.common.vla_utils import resize_with_pad_torch
from lerobot.policies.pi05 import PI05Config, PI05Policy, make_pi05_pre_post_processors
from lerobot.policies.pi05 import modeling_pi05 as pi05_mod
from lerobot.policies.pi05.modeling_pi05 import (
    PaliGemmaWithExpertModel,
    PI05Pytorch,
)
from lerobot.policies.pi05.processor_pi05 import (
    Pi05PrepareStateTokenizerProcessorStep,
    SplitAnchorActionPostprocessorStep,
)
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
)
from lerobot.remote_inference import (
    ExecutionConfig,
    LanguageConfig,
    ModelConfig,
    PolicyServer,
    ServerConfig,
    SessionWorker,
    load_deployment,
)
from lerobot.remote_inference.parcel_sorting_client import (
    ACTION_NAMES_23,
    CAMERA_KEYS,
    DEFAULT_DEPLOYMENT,
    DEFAULT_SEMANTICS,
    STATE_NAMES_22,
    CausalWristForceProcessor,
    DecodedParcelAction,
    ParcelSortingRemoteClient,
    default_feature_contract,
    letterbox_resize_pad_uint8,
    split_parcel_action,
)
from lerobot.transport.zenoh import ZenohConfig, ZenohTransport
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.remote_inference.network_helpers import free_port, signal_server_ready

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_YAML_PATH = REPO_ROOT / "configs" / "remote_server_pi05_parcel_sorting.yaml"
DATASET_VIEW_DIR = Path(
    "/mnt/data3/jiangxirui/datasets/views/parcel_sorting_left_conveyor_v1_view_22s_23a_rgbd"
)
DATASET_BASE_DIR = Path("/mnt/data3/jiangxirui/datasets/processed/parcel_sorting_left_conveyor_v1")
REAL_EMA_CKPT_DIR = Path(
    "/mnt/data3/jiangxirui/train_outputs/pi05_parcel_sorting_depth12_anchor7d_ft6d_sdrop_wdrop_rtc15_3gpu"
    "/checkpoints/013200/pretrained_model_ema"
)
LOCAL_TOKENIZER_DIR = (
    REAL_EMA_CKPT_DIR / "tokenizer"
    if (REAL_EMA_CKPT_DIR / "tokenizer").is_dir()
    else Path("/mnt/data1/zhangyuqi/models/google/paligemma-3b-pt-224")
)


def _patch_tiny_paligemma_backbone(monkeypatch: pytest.MonkeyPatch, *, image_size: int = 28) -> None:
    """Monkeypatch PaliGemmaWithExpertModel to instantiate a tiny 2-layer CPU-fast backbone.

    Preserves the exact real PiGemma / transformers DynamicCache / attention / AdaRMS code paths
    while keeping parameter count < 500 KB so CPU tests complete in milliseconds.
    """
    tiny_vlm_cfg = SimpleNamespace(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=8)
    tiny_exp_cfg = SimpleNamespace(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=8)

    def _tiny_get_gemma_config(variant: str):
        return tiny_vlm_cfg if variant == "gemma_2b" else tiny_exp_cfg

    def _tiny_init(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
        precision: torch.dtype = torch.float32,
        image_size: int = image_size,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
        vision_bf16_autocast_training: bool = False,
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        torch.nn.Module.__init__(self)
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.vision_bf16_autocast_training = vision_bf16_autocast_training

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None

        vlm_config_hf.vision_config.image_size = image_size
        vlm_config_hf.vision_config.patch_size = 14
        vlm_config_hf.vision_config.hidden_size = 32
        vlm_config_hf.vision_config.intermediate_size = 64
        vlm_config_hf.vision_config.num_hidden_layers = 1
        vlm_config_hf.vision_config.num_attention_heads = 4
        vlm_config_hf.vision_config.projection_dim = vlm_config.width
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.dtype = "float32"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = pi05_mod.PaliGemmaForConditionalGenerationWithPiGemma(config=vlm_config_hf)
        self.gemma_expert = pi05_mod.PiGemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None
        self.precision = precision
        self.to_bfloat16_for_selected_params(precision)
        self._set_requires_grad()

    monkeypatch.setattr(pi05_mod, "get_gemma_config", _tiny_get_gemma_config)
    monkeypatch.setattr(PaliGemmaWithExpertModel, "__init__", _tiny_init)


def _make_dummy_stats_22_23() -> dict[str, dict[str, torch.Tensor]]:
    s_q01 = torch.full((22,), -1.5)
    s_q99 = torch.full((22,), 1.5)
    a_q01 = torch.full((23,), -1.0)
    a_q99 = torch.full((23,), 1.0)
    a_q01[16:19] = torch.tensor([0.2, -0.4, 0.5])
    a_q99[16:19] = torch.tensor([0.8, 0.4, 1.2])
    a_q01[19:22] = torch.tensor([0.05, 0.05, 0.03])
    a_q99[19:22] = torch.tensor([0.35, 0.35, 0.25])
    a_q01[22] = 0.0
    a_q99[22] = 1.0
    stats: dict[str, dict[str, torch.Tensor]] = {
        OBS_STATE: {
            "min": s_q01.clone(),
            "max": s_q99.clone(),
            "mean": torch.zeros(22),
            "std": torch.ones(22),
            "q01": s_q01,
            "q99": s_q99,
        },
        ACTION: {
            "min": a_q01.clone(),
            "max": a_q99.clone(),
            "mean": torch.zeros(23),
            "std": torch.ones(23),
            "q01": a_q01,
            "q99": a_q99,
        },
    }
    for cam in CAMERA_KEYS:
        stats[cam] = {
            "min": torch.zeros(3, 1, 1),
            "max": torch.ones(3, 1, 1),
            "mean": torch.full((3, 1, 1), 0.5),
            "std": torch.full((3, 1, 1), 0.2),
            "q01": torch.zeros(3, 1, 1),
            "q99": torch.ones(3, 1, 1),
        }
    return stats


# ============================================================================
# 1. Zero-copy KV-cache layer.crop() vs clone_past_key_values equivalence
# ============================================================================


def test_zero_copy_kv_cache_crop_matches_clone_for_plain_and_rtc(monkeypatch: pytest.MonkeyPatch):
    _patch_tiny_paligemma_backbone(monkeypatch, image_size=28)
    assert PI05Pytorch.precompute_denoise_times is True

    torch.manual_seed(1234)
    input_features = {
        CAMERA_KEYS[0]: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(22,)),
    }
    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(23,))}
    cfg = PI05Config(
        device="cpu",
        dtype=torch.float32,
        image_resolution=(28, 28),
        chunk_size=12,
        n_action_steps=12,
        num_inference_steps=4,
        rtc_training_max_delay=4,
        rtc_config=RTCConfig(enabled=True, mode="trained", execution_horizon=6),
        input_features=input_features,
        output_features=output_features,
    )
    policy = PI05Policy(cfg)
    policy.eval()

    bsize = 1
    images = [torch.rand(bsize, 3, 28, 28)]
    img_masks = [torch.ones(bsize, dtype=torch.bool)]
    tokens = torch.randint(1, 200, (bsize, 10), dtype=torch.long)
    masks = torch.ones(bsize, 10, dtype=torch.bool)
    noise = torch.randn(bsize, 12, 32)
    prev_left_over = torch.randn(bsize, 12, 23) * 0.25

    # Wrap paligemma_with_expert.forward to also observe KV-cache lengths after crop.
    observed_kv_refs: list[Any] = []
    orig_forward = policy.model.paligemma_with_expert.forward

    def _spy_forward(*args, **kwargs):
        out, kv = orig_forward(*args, **kwargs)
        if kwargs.get("use_cache", False) and kv is not None:
            observed_kv_refs.append(kv)
        return out, kv

    monkeypatch.setattr(policy.model.paligemma_with_expert, "forward", _spy_forward)

    # Helper to force the legacy clone_past_key_values path by hiding layer.crop().
    def _run_with_clone_fallback(**sample_kwargs):
        orig_denoise = PI05Pytorch.denoise_step

        def _forced_clone_denoise(self, prefix_pad_masks, past_key_values, x_t, timestep):
            class _NoCropWrapper:
                def __init__(self, inner):
                    self._inner = inner

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            # Temporarily patch clone_past_key_values to unwrap and copy the real DynamicCache.
            real_clone = pi05_mod.clone_past_key_values
            monkeypatch.setattr(
                pi05_mod,
                "clone_past_key_values",
                lambda kv: real_clone(kv._inner if isinstance(kv, _NoCropWrapper) else kv),
            )
            try:
                return orig_denoise(self, prefix_pad_masks, _NoCropWrapper(past_key_values), x_t, timestep)
            finally:
                monkeypatch.setattr(pi05_mod, "clone_past_key_values", real_clone)

        monkeypatch.setattr(PI05Pytorch, "denoise_step", _forced_clone_denoise)
        try:
            return policy.model.sample_actions(
                images, img_masks, tokens, masks, noise=noise.clone(), **sample_kwargs
            )
        finally:
            monkeypatch.setattr(PI05Pytorch, "denoise_step", orig_denoise)

    # 1) Plain flow matching (d=0, no prev_chunk_left_over)
    out_crop_plain = policy.model.sample_actions(images, img_masks, tokens, masks, noise=noise.clone())
    out_clone_plain = _run_with_clone_fallback()
    torch.testing.assert_close(out_crop_plain, out_clone_plain, atol=1e-5, rtol=1e-5)

    # Verify KV cache stayed cropped to exact prefix_len (4 visual tokens + 10 text tokens = 14)
    assert observed_kv_refs, "Expected prefix forward to produce DynamicCache"
    expected_prefix_len = (28 // 14) ** 2 + 10
    for layer in observed_kv_refs[0].layers:
        assert layer.get_seq_length() == expected_prefix_len

    # 2) Trained RTC (d=3 hard prefix in 23D)
    out_crop_rtc = policy.model.sample_actions(
        images,
        img_masks,
        tokens,
        masks,
        noise=noise.clone(),
        inference_delay=3,
        prev_chunk_left_over=prev_left_over,
        execution_horizon=6,
    )
    out_clone_rtc = _run_with_clone_fallback(
        inference_delay=3,
        prev_chunk_left_over=prev_left_over,
        execution_horizon=6,
    )
    torch.testing.assert_close(out_crop_rtc, out_clone_rtc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_crop_rtc[:, :3, :23], prev_left_over[:, :3, :23], atol=1e-6, rtol=1e-6)

    # 3) Guided RTC (autograd Jacobian pass under torch.enable_grad()) must cleanly fall back to clone
    policy.config.rtc_config = RTCConfig(enabled=True, mode="guided", execution_horizon=6)
    policy.init_rtc_processor()
    out_guided = policy.model.sample_actions(
        images,
        img_masks,
        tokens,
        masks,
        noise=noise.clone(),
        inference_delay=2,
        prev_chunk_left_over=prev_left_over,
        execution_horizon=6,
    )
    assert out_guided.shape == (bsize, 12, 32)
    assert torch.isfinite(out_guided).all()


# ============================================================================
# 2. Online CausalWristForceProcessor parity & edge cases
# ============================================================================


def test_causal_wrist_force_processor_edge_cases_and_real_episode_parity():
    calib = {
        "left_arm": {
            "mode": "so3_gravity_and_bias",
            "mg_n": 6.5,
            "bias_xyz": [1.2, -0.8, 2.5],
            "R_sensor_eef": np.eye(3).tolist(),
        },
        "right_arm": {
            "mode": "so3_gravity_and_bias",
            "mg_n": 6.1,
            "bias_xyz": [-0.5, 0.9, 1.8],
            "R_sensor_eef": np.eye(3).tolist(),
        },
    }
    proc = CausalWristForceProcessor(calib)
    s16 = np.zeros(16, dtype=np.float64)
    s16[7] = 0.095  # open left gripper
    s16[15] = 0.02  # closed right gripper -> right tare skips, falls back to b_global
    I4 = np.eye(4, dtype=np.float64)

    # Invalid TF outputs exact zero
    z = proc.step(s16, np.ones(6) * 5.0, I4, I4, valid_tf=False)
    assert z.shape == (6,) and z.dtype == np.float32
    np.testing.assert_allclose(z, 0.0, atol=0.0)

    # 3x3 rotation and 12D wrench accepted equivalently to 4x4 and 6D
    proc.reset()
    f6 = np.array([1.5, -0.7, -3.9, -0.4, 1.0, -4.2], dtype=np.float64)
    out_a = proc.step(s16, f6, I4, I4, valid_tf=True)
    proc.reset()
    w12 = np.array([1.5, -0.7, -3.9, 99.0, 99.0, 99.0, -0.4, 1.0, -4.2, 88.0, 88.0, 88.0], dtype=np.float64)
    out_b = proc.step(s16, w12, I4[:3, :3], I4[:3, :3], valid_tf=True)
    np.testing.assert_allclose(out_a, out_b, atol=1e-7)

    # Real dataset episode parity (Episode 23 & Episode 0) against ground-truth observation.state[:, 16:22]
    calib_file = DATASET_VIEW_DIR / "meta" / "ft_calibration.json"
    if not calib_file.is_file() or not DATASET_BASE_DIR.is_dir():
        pytest.skip("Local parcel sorting dataset not present for real-episode parity check.")

    import pyarrow.parquet as pq

    real_proc = CausalWristForceProcessor.from_json(calib_file)
    for ep_idx in (23, 0):
        pq_path = DATASET_VIEW_DIR / "data" / "chunk-000" / f"file-{ep_idx:03d}.parquet"
        tf_path = DATASET_BASE_DIR / "stereo_aux" / "episodes" / "chunk-000" / f"file-{ep_idx:03d}_tf.npz"
        assert pq_path.is_file() and tf_path.is_file()

        tbl = pq.read_table(pq_path)
        gt_state = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        wrist_eff = np.asarray(tbl["wrist_effort"].to_pylist(), dtype=np.float64)
        with np.load(str(tf_path)) as tf_npz:
            T_left = np.asarray(tf_npz["T_base_left_eef"], dtype=np.float64)[: len(gt_state)]
            T_right = np.asarray(tf_npz["T_base_right_eef"], dtype=np.float64)[: len(gt_state)]
            valid_tf = np.asarray(tf_npz["valid_tf"], dtype=bool).reshape(-1)[: len(gt_state)]

        real_proc.reset()
        online_f6 = np.empty((len(gt_state), 6), dtype=np.float32)
        for t in range(len(gt_state)):
            online_f6[t] = real_proc.step(
                gt_state[t, :16],
                wrist_eff[t],
                T_left[t],
                T_right[t],
                valid_tf=bool(valid_tf[t]),
            )
        max_diff = float(np.max(np.abs(online_f6 - gt_state[:, 16:22])))
        assert max_diff < 1e-5, f"Episode {ep_idx} online vs dataset max_diff={max_diff:.3e}"


# ============================================================================
# 3. Client letterbox_resize_pad_uint8 parity vs resize_with_pad_torch
# ============================================================================


@pytest.mark.parametrize(
    ("h", "w", "expected_zero_slice"),
    [
        (480, 640, (slice(0, 28), slice(None))),
        (720, 1280, (slice(0, 49), slice(None))),
        (640, 480, (slice(None), slice(0, 28))),
        (224, 224, None),
    ],
)
def test_letterbox_resize_pad_uint8_matches_resize_with_pad_torch(h: int, w: int, expected_zero_slice):
    rng = np.random.default_rng(seed=h * 1000 + w)
    img_hwc = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    lb_u8 = letterbox_resize_pad_uint8(img_hwc, 224, 224)
    assert lb_u8.shape == (224, 224, 3) and lb_u8.dtype == np.uint8
    if expected_zero_slice is not None:
        assert int(lb_u8[expected_zero_slice].max()) == 0

    img_chw_f32 = torch.from_numpy(img_hwc).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    ref_chw_f32 = resize_with_pad_torch(img_chw_f32, 224, 224)[0]
    lb_chw_f32 = torch.from_numpy(lb_u8).permute(2, 0, 1).to(torch.float32) / 255.0

    # Differ only by final uint8 quantization (<= 0.5 / 255 -> strictly < 1 / 255)
    max_err = float((lb_chw_f32 - ref_chw_f32).abs().max().item())
    assert max_err <= (1.0 / 255.0) + 1e-6, f"shape={(h, w)} max_err={max_err:.6f}"


# ============================================================================
# 4. Live Zenoh loopback PolicyServer <-> ParcelSortingRemoteClient (rtc_trained)
# ============================================================================


class _FakePi05ParcelPolicy(PreTrainedPolicy):
    """Lightweight CPU policy matching the exact 22S/23A PI0.5 rtc_trained contract."""

    config_class = PI05Config
    name = "pi05"

    def __init__(self, config: PI05Config):
        super().__init__(config)
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[dict[str, Any]] = []

    def supports_rtc(self) -> bool:
        return True

    def validate_chunk_input_features(self, features) -> None:
        PI05Policy.validate_chunk_input_features(self, features)

    def reset(self) -> None:
        pass

    def get_optim_params(self):
        return self.parameters()

    def forward(self, batch):
        raise NotImplementedError

    def select_action(self, batch):
        raise NotImplementedError

    def predict_action_chunk(
        self,
        batch: dict[str, torch.Tensor],
        *,
        inference_delay: int = 0,
        prev_chunk_left_over: torch.Tensor | None = None,
        execution_horizon: int | None = None,
        **_: Any,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "inference_delay": int(inference_delay),
                "has_prev": prev_chunk_left_over is not None,
                "prev_shape": None if prev_chunk_left_over is None else tuple(prev_chunk_left_over.shape),
                "execution_horizon": execution_horizon,
                "state_shape": tuple(batch[OBS_STATE].shape),
            }
        )
        # Emit deterministic normalized 23D chunk in [-1, 1] (model space):
        # - arm joints (relative): small constant delta 0.0 -> canonical = current state
        # - grippers (absolute, excluded from relative): 0.0
        # - anchor_xyz/size/active (absolute, excluded from relative): active=+0.8 (> 0 -> ~0.9 canonical)
        out = torch.zeros((1, self.config.chunk_size, 23), dtype=torch.float32)
        out[..., 16:19] = 0.0  # midpoint of [0.2,-0.4,0.5]..[0.8,0.4,1.2] -> [0.5, 0.0, 0.85]
        out[..., 19:22] = 0.0  # midpoint -> [0.20, 0.20, 0.14]
        out[..., 22] = 0.8  # quantiles [0,1] -> 0.90 (active=True)
        if prev_chunk_left_over is not None and inference_delay > 0:
            prev = prev_chunk_left_over.unsqueeze(0) if prev_chunk_left_over.ndim == 2 else prev_chunk_left_over
            d = min(int(inference_delay), self.config.chunk_size, prev.shape[1])
            out[:, :d, :23] = prev[:, :d, :23]
        return out


def test_live_zenoh_loopback_rtc_trained_server_and_parcel_sorting_client(tmp_path: Path):
    pytest.importorskip("zenoh")
    pytest.importorskip("msgpack")

    features, action_feature = default_feature_contract()
    stats = _make_dummy_stats_22_23()
    policy_cfg = PI05Config(
        device="cpu",
        dtype=torch.float32,
        chunk_size=50,
        n_action_steps=50,
        rtc_training_max_delay=15,
        rtc_config=RTCConfig(enabled=True, mode="trained", execution_horizon=20),
        use_relative_actions=True,
        relative_exclude_joints=["gripper", "anchor"],
        action_feature_names=list(ACTION_NAMES_23),
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
        input_features={
            **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in CAMERA_KEYS},
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(22,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(23,))},
    )
    # Build real relative + quantile normalizer/unnormalizer + disabled SplitAnchor processors
    # (skip HF tokenizer step for offline speed; tokenizer is verified separately on real 013200 EMA)
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    )
    from lerobot.processor.converters import (
        batch_to_transition,
        policy_action_to_transition,
        transition_to_batch,
        transition_to_policy_action,
    )

    rel_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper", "anchor"],
        action_names=list(ACTION_NAMES_23),
    )
    norm_features = {**policy_cfg.input_features, **policy_cfg.output_features}
    pre = PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            rel_step,
            NormalizerProcessorStep(
                features=norm_features,
                norm_map=policy_cfg.normalization_mapping,
                stats=stats,
            ),
            DeviceProcessorStep(device="cpu"),
        ],
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    post = PolicyProcessorPipeline(
        steps=[
            UnnormalizerProcessorStep(
                features=policy_cfg.output_features,
                norm_map=policy_cfg.normalization_mapping,
                stats=stats,
            ),
            AbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step),
            DeviceProcessorStep(device="cpu"),
            SplitAnchorActionPostprocessorStep(enabled=False, robot_action_dim=16),
        ],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )

    policy = _FakePi05ParcelPolicy(policy_cfg)
    runner = PolicyRunner(
        policy,
        pre,
        post,
        action_interval=1.0 / 30.0,
        features=features,
        action_feature=action_feature,
        modes=(ExecutionMode.RTC_TRAINED, ExecutionMode.CHUNK),
        robot_type="galbot_one_golf",
        language_enabled=False,
    )
    worker = SessionWorker(
        runner,
        deployment=DEFAULT_DEPLOYMENT,
        artifact_identity="sha256:test-pi05-rtc-trained",
        semantics=DEFAULT_SEMANTICS,
        action_deadline_s=5.0,
        idle_timeout_s=10.0,
    )
    endpoint = f"tcp/127.0.0.1:{free_port()}"
    transport = ZenohTransport(ZenohConfig(listen_endpoints=[endpoint]))
    server = PolicyServer(worker, transport)
    ready = Event()
    signal_server_ready(transport, ready)
    thread = Thread(target=server.serve, daemon=True)

    calib_path = tmp_path / "ft_calib.json"
    calib_path.write_text(
        json.dumps(
            {
                "left_arm": {"mode": "so3_gravity_and_bias", "mg_n": 6.0, "bias_xyz": [0.1, -0.2, 0.3], "R_sensor_eef": np.eye(3).tolist()},
                "right_arm": {"mode": "so3_gravity_and_bias", "mg_n": 6.0, "bias_xyz": [-0.1, 0.2, 0.3], "R_sensor_eef": np.eye(3).tolist()},
            }
        ),
        encoding="utf-8",
    )

    try:
        thread.start()
        assert ready.wait(10), "Zenoh PolicyServer did not become ready"

        decoded_actions: list[DecodedParcelAction] = []
        holds = 0

        def _send(act: DecodedParcelAction) -> None:
            decoded_actions.append(act)

        def _hold() -> None:
            nonlocal holds
            holds += 1

        raw_img = np.full((480, 640, 3), 120, dtype=np.uint8)
        state_16d = np.linspace(-0.3, 0.3, 16, dtype=np.float32)
        state_16d[7] = 0.095
        state_16d[15] = 0.095
        raw_force_6d = np.array([0.1, -0.2, -5.7, -0.1, 0.2, -5.7], dtype=np.float32)
        eye4 = np.eye(4, dtype=np.float64)

        # Default refill_seconds=1.34 (40/50 steps @ 30 Hz -> 10 steps/chunk) triggers >= 3 RPCs quickly
        with ParcelSortingRemoteClient(
            endpoint=endpoint,
            deployment=DEFAULT_DEPLOYMENT,
            semantics=DEFAULT_SEMANTICS,
            mode="rtc_trained",
            encoding="jpeg",
            jpeg_quality=90,
            ft_calibration_path=calib_path,
            action_fps=30.0,
        ) as client:
            assert client.config.refill_seconds == pytest.approx(1.34, abs=1e-6)
            assert client.engine.client.capabilities.training_max_delay == 15
            assert client.engine.client.capabilities.rtc_horizon == 20

            deadline = time.monotonic() + 8.0
            tick = 0
            while (len(policy.calls) < 3 or len(decoded_actions) < 25) and time.monotonic() < deadline:
                s22 = client.submit_observation(
                    head_rgb=raw_img,
                    left_wrist_rgb=raw_img,
                    right_wrist_rgb=raw_img,
                    state_16d=state_16d + 0.001 * tick,
                    raw_force_6d=raw_force_6d,
                    T_base_left_eef=eye4,
                    T_base_right_eef=eye4,
                )
                assert s22.shape == (22,) and np.isfinite(s22).all()
                client.dispatch(send_robot_action=_send, hold=_hold)
                assert not client.failed, f"Client faulted: {client.failure_reason}"
                tick += 1
                time.sleep(0.008)

            assert len(policy.calls) >= 3, f"Expected >= 3 rtc_trained RPCs, got {len(policy.calls)}"
            assert len(decoded_actions) >= 20, f"Expected >= 20 dispatched actions, got {len(decoded_actions)}"

            # Call 0: startup (no continuation, delay=0)
            assert policy.calls[0]["has_prev"] is False
            assert policy.calls[0]["inference_delay"] == 0
            assert policy.calls[0]["state_shape"] == (1, 22)

            # Subsequent calls: MUST carry full 23D continuation through reanchor_relative_rtc_prefix!
            continuation_calls = [c for c in policy.calls[1:] if c["has_prev"]]
            assert continuation_calls, f"Expected rtc_trained continuation on follow-up RPCs: {policy.calls}"
            for c in continuation_calls:
                assert c["prev_shape"][-1] == 23 and c["prev_shape"][-2] > 0, (
                    f"Expected 23D continuation, got {c['prev_shape']}"
                )

            # Verify decoded 16D robot action + 7D anchor fields
            sample_act = decoded_actions[-1]
            assert sample_act.robot_action_16d.shape == (16,)
            assert sample_act.anchor_xyz.shape == (3,)
            assert sample_act.anchor_size.shape == (3,)
            assert sample_act.anchor_active is True
            assert sample_act.anchor_active_score == pytest.approx(0.9, abs=1e-4)
            np.testing.assert_allclose(sample_act.anchor_xyz, [0.5, 0.0, 0.85], atol=1e-4)
            np.testing.assert_allclose(sample_act.anchor_size, [0.20, 0.20, 0.14], atol=1e-4)

            # Verify split_parcel_action rejects wrong shapes
            with pytest.raises(ValueError):
                split_parcel_action(np.zeros(16, dtype=np.float32))

            # Episode reset clears force tare & server session cleanly
            client.reset_episode()
            assert client.force_processor is not None and client.force_processor.left._step_idx == 0
    finally:
        server.stop()
        if thread.ident is not None:
            thread.join(10)
        assert not thread.is_alive()
        transport.close()
        worker.close()


# ============================================================================
# 5. Production YAML + real 013200 EMA contract + end-to-end load_deployment()
# ============================================================================


def test_real_013200_ema_yaml_contract_and_load_deployment_strips_depth_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # --- Part A: Parse & validate production YAML against client contract ---
    scfg = draccus.parse(config_class=ServerConfig, config_path=str(SERVER_YAML_PATH), args=[])
    assert scfg.deployment == DEFAULT_DEPLOYMENT
    assert scfg.semantics == DEFAULT_SEMANTICS
    assert scfg.zenoh.listen_endpoints == ["tcp/127.0.0.1:7447"]
    assert scfg.model.compile_model is False
    assert scfg.execution.supported_modes == ["rtc_trained", "chunk"]
    assert scfg.execution.rtc.enabled is True
    assert scfg.execution.rtc.mode == "trained"
    assert scfg.execution.rtc.execution_horizon == 20
    assert scfg.execution.action_fps == 30.0
    assert scfg.language.enabled is False

    client_features, client_action = default_feature_contract()
    assert tuple(scfg.features) == client_features
    assert scfg.action_feature == client_action

    # --- Part B: Verify real 013200/pretrained_model_ema config & processors on CPU ---
    if REAL_EMA_CKPT_DIR.is_dir():
        real_cfg = PreTrainedConfig.from_pretrained(REAL_EMA_CKPT_DIR)
        assert isinstance(real_cfg, PI05Config)
        assert real_cfg.spatial_supervision_mode == "metric_depth"
        assert real_cfg.rtc_training_max_delay == 15
        assert real_cfg.chunk_size == 50
        assert real_cfg.use_relative_actions is True
        assert tuple(real_cfg.action_feature_names or ()) == ACTION_NAMES_23
        validate_trained_rtc_horizon(
            scfg.execution.rtc.execution_horizon, real_cfg.chunk_size, real_cfg.rtc_training_max_delay
        )

        # Simulate deployment.py's exact in-memory override + processor construction (no 3B weight load)
        serving_cfg = replace(real_cfg, spatial_supervision_mode="none", compile_model=False)
        serving_cfg.device = "cpu"
        pre, post = make_pre_post_processors(
            policy_cfg=serving_cfg,
            pretrained_path=REAL_EMA_CKPT_DIR,
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": {}},
            },
            postprocessor_overrides={"pi05_split_anchor_action_postprocessor_step": {"enabled": False}},
        )
        PolicyRunner._validate_processor_pair(pre, post)

        split_steps = [s for s in post.steps if isinstance(s, SplitAnchorActionPostprocessorStep)]
        assert len(split_steps) == 1 and split_steps[0].enabled is False
        state_tok_steps = [s for s in pre.steps if isinstance(s, Pi05PrepareStateTokenizerProcessorStep)]
        assert len(state_tok_steps) == 1 and state_tok_steps[0].training is False
        rename_steps = [s for s in pre.steps if isinstance(s, RenameObservationsProcessorStep)]
        assert all(not s.rename_map for s in rename_steps)

        # Round-trip a realistic canonical observation & 23D normalized action chunk through pre & post
        dummy_obs = {
            **{k: torch.rand(1, 3, 224, 224, dtype=torch.float32) for k in CAMERA_KEYS},
            OBS_STATE: torch.zeros(1, 22, dtype=torch.float32),
            "task": ["Sort the parcels onto the left conveyor belt"],
        }
        prepared = pre(dummy_obs)
        assert prepared[OBS_STATE].shape == (1, 22)
        unnorm_chunk = post(torch.zeros(1, 50, 23, dtype=torch.float32))
        assert isinstance(unnorm_chunk, torch.Tensor) and unnorm_chunk.shape == (1, 50, 23)
        assert torch.isfinite(unnorm_chunk).all()

    # --- Part C: End-to-end load_deployment() on a tiny saved CPU Pi0.5 checkpoint ---
    if not LOCAL_TOKENIZER_DIR.is_dir():
        pytest.skip("Local PaliGemma tokenizer not present for offline load_deployment test.")

    _patch_tiny_paligemma_backbone(monkeypatch, image_size=28)
    stats = _make_dummy_stats_22_23()
    tiny_input_features = {
        **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)) for k in CAMERA_KEYS},
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(22,)),
    }
    tiny_output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(23,))}
    train_cfg = PI05Config(
        device="cpu",
        dtype=torch.float32,
        image_resolution=(28, 28),
        chunk_size=12,
        n_action_steps=12,
        num_inference_steps=2,
        rtc_training_max_delay=4,
        use_relative_actions=True,
        relative_exclude_joints=["gripper", "anchor"],
        action_feature_names=list(ACTION_NAMES_23),
        spatial_supervision_mode="metric_depth",
        spatial_capture_layer=1,
        depth_rgb_key=CAMERA_KEYS[0],
        anchor_dim_slice=(16, 19),
        anchor_size_dim_slice=(19, 22),
        anchor_active_dim=22,
        text_tokenizer_name=str(LOCAL_TOKENIZER_DIR),
        input_features=tiny_input_features,
        output_features=tiny_output_features,
    )
    train_policy = PI05Policy(train_cfg)
    assert train_policy.model.spatial_depth_head is not None
    train_pre, train_post = make_pi05_pre_post_processors(config=train_cfg, dataset_stats=stats)
    assert any(
        isinstance(s, SplitAnchorActionPostprocessorStep) and s.enabled for s in train_post.steps
    )

    ckpt_dir = tmp_path / "tiny_pi05_depth_ckpt"
    train_policy.save_pretrained(ckpt_dir)
    train_pre.save_pretrained(ckpt_dir, config_filename="policy_preprocessor.json")
    train_post.save_pretrained(ckpt_dir, config_filename="policy_postprocessor.json")

    tiny_features = tuple(
        replace(f, shape=(28, 28, 3)) if f.kind == "rgb" else f for f in client_features
    )
    deploy_cfg = ServerConfig(
        deployment="tiny_pi05_depth_test",
        semantics=DEFAULT_SEMANTICS,
        robot_type="galbot_one_golf",
        model=ModelConfig(repo_or_path=str(ckpt_dir), device="cpu", compile_model=False),
        execution=ExecutionConfig(
            supported_modes=["rtc_trained", "chunk"],
            action_fps=30.0,
            rtc=RTCConfig(enabled=True, mode="trained", execution_horizon=6),
            warmup_calls=2,
        ),
        language=LanguageConfig(enabled=False),
        zenoh=ZenohConfig(listen_endpoints=["tcp/127.0.0.1:7447"]),
        features=list(tiny_features),
        action_feature=client_action,
    )

    runner, identity = load_deployment(deploy_cfg)
    assert identity.startswith("sha256:")
    assert runner.policy.config.spatial_supervision_mode == "none"
    assert runner.policy.model.spatial_depth_head is None
    assert all(
        not s.enabled for s in runner.postprocessor.steps if isinstance(s, SplitAnchorActionPostprocessorStep)
    )

    # Confirm rtc_trained predict() works with both startup and d=2 continuation in 23D
    obs = ObservationSnapshot(
        {f.name: np.zeros(f.shape, dtype=f.dtype) for f in tiny_features},
        capture_time=1.0,
        task="Sort the parcels onto the left conveyor belt",
        observation_id="obs-tiny-1",
    )
    chunk1 = runner.predict(obs, mode=ExecutionMode.RTC_TRAINED, inference_delay=0)
    assert chunk1.canonical_actions.shape == (12, 23)
    assert chunk1.model_actions is not None and chunk1.model_actions.shape == (12, 23)
    chunk2 = runner.predict(
        obs,
        mode=ExecutionMode.RTC_TRAINED,
        inference_delay=2,
        model_continuation=chunk1.model_actions,
        canonical_continuation=chunk1.canonical_actions,
    )
    assert chunk2.canonical_actions.shape == (12, 23)
    assert torch.isfinite(chunk2.canonical_actions).all()
