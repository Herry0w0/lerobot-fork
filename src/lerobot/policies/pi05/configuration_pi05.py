#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig, is_depth_map
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from ..rtc.configuration_rtc import RTCConfig

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: torch.dtype | None = torch.float32

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # MEM short-horizon observation memory (https://arxiv.org/abs/2603.03596).
    # Historical image tokens are fused inside SigLIP and dropped before the
    # language backbone. Historical proprioceptive states become one continuous
    # backbone token per frame. Both paths are opt-in and independent.
    #
    # MEM pre-trains on six observations spaced one second apart. `memory_stride` is
    # counted in dataset frames, so the default matches that spacing only at 30 fps,
    # the usual LeRobot recording rate. Scale it with the dataset: a 10 fps dataset
    # such as `lerobot/robomme` needs `memory_stride=10` for the same one second.
    use_visual_memory: bool = False
    use_proprioceptive_memory: bool = False
    memory_frames: int = 6
    memory_stride: int = 30
    memory_temporal_attention_every: int = 4

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Relative actions: converts absolute actions to relative (relative to state).
    use_relative_actions: bool = False
    # Joint names to exclude from relative (kept absolute). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None
    # Maximum clean action-prefix length sampled during training. Zero disables trained RTC.
    rtc_training_max_delay: int = 0

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`
    text_tokenizer_name: str = "google/paligemma-3b-pt-224"

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    vision_bf16_autocast_training: bool = (
        False  # Run SigLIP vision tower matmuls under CUDA BF16 autocast during training (weights stay FP32)
    )
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    vlm_lr_multiplier: float = 1.0  # Relative LR scale for PaliGemma VLM + SigLIP vision tower
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    optimizer_fused: bool | None = None

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    # Training-only spatial / metric depth supervision
    spatial_supervision_mode: str = "none"  # "none" or "metric_depth"
    spatial_capture_layer: int = 12  # 0-indexed PaliGemma Gemma-2B block index (0..17)
    spatial_loss_weight: float = 0.25
    depth_key: str = "observation.depths.head_left"
    depth_rgb_key: str | None = None  # Explicit RGB camera key paired with depth_key
    depth_valid_min_m: float = 0.05
    depth_valid_max_m: float = 5.0
    depth_huber_delta: float = 0.2
    depth_silog_weight: float = 0.5

    # Joint flow-matching visual anchor prediction (e.g. 23D = 16D robot + xyz[3] + size[3] + active[1])
    anchor_dim_slice: tuple[int, int] | None = None
    anchor_size_dim_slice: tuple[int, int] | None = None
    anchor_active_dim: int | None = None
    anchor_xyz_loss_weight: float = 1.0
    anchor_size_loss_weight: float = 1.0
    anchor_active_loss_weight: float = 1.0

    # Training-only state regularization (SLA-style hierarchical dropout + joint noise)
    state_dropout_prob: float = 0.0
    state_joint_dropout_prob: float = 0.0
    state_dropout_preserve_from_dim: int | None = None
    state_joint_noise_std: float = 0.0

    # Training-only wrist camera dropout (masks wrist camera tokens via attention mask)
    wrist_camera_dropout_prob: float = 0.0
    wrist_camera_keys: list[str] | None = None

    # Populated from dataset metadata so depth maps never enter SigLIP
    _depth_feature_keys: set[str] = field(default_factory=set, init=False, repr=False)

    def _ensure_anchor_excluded_from_relative(self) -> None:
        has_anchor_cfg = (
            self.anchor_dim_slice is not None
            or self.anchor_size_dim_slice is not None
            or self.anchor_active_dim is not None
        )
        has_anchor_names = any("anchor" in str(name).lower() for name in (self.action_feature_names or []))
        if (has_anchor_cfg or has_anchor_names) and not any(
            str(joint).lower() == "anchor" for joint in self.relative_exclude_joints
        ):
            self.relative_exclude_joints = [*self.relative_exclude_joints, "anchor"]

    def __post_init__(self):
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )
        if not 0 <= self.rtc_training_max_delay < self.chunk_size:
            raise ValueError(
                "rtc_training_max_delay must satisfy "
                f"0 <= delay < chunk_size ({self.chunk_size}), got {self.rtc_training_max_delay}"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in [torch.bfloat16, torch.float32]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.memory_frames < 1:
            raise ValueError("memory_frames must be at least 1")
        if self.memory_stride < 1:
            raise ValueError("memory_stride must be at least 1")
        if self.memory_temporal_attention_every < 1:
            raise ValueError("memory_temporal_attention_every must be at least 1")

        if self.spatial_supervision_mode not in {"none", "metric_depth"}:
            raise ValueError(
                f"Invalid spatial_supervision_mode: {self.spatial_supervision_mode!r}. "
                "Expected 'none' or 'metric_depth'."
            )
        if not 0 <= self.spatial_capture_layer < 18:
            raise ValueError(
                f"spatial_capture_layer must satisfy 0 <= layer < 18, got {self.spatial_capture_layer}"
            )
        if self.spatial_loss_weight < 0.0:
            raise ValueError(f"spatial_loss_weight must be >= 0, got {self.spatial_loss_weight}")
        if not 0.0 < self.depth_valid_min_m < self.depth_valid_max_m:
            raise ValueError(
                "depth_valid_min_m and depth_valid_max_m must satisfy 0 < min < max, "
                f"got ({self.depth_valid_min_m}, {self.depth_valid_max_m})"
            )
        if self.depth_huber_delta <= 0.0:
            raise ValueError(f"depth_huber_delta must be > 0, got {self.depth_huber_delta}")
        if self.depth_silog_weight < 0.0:
            raise ValueError(f"depth_silog_weight must be >= 0, got {self.depth_silog_weight}")
        if self.spatial_supervision_mode != "none":
            if self.train_expert_only:
                raise ValueError(
                    "spatial_supervision_mode != 'none' requires train_expert_only=False so "
                    "spatial gradients flow through PaliGemma."
                )
            if self.freeze_vision_encoder:
                raise ValueError(
                    "spatial_supervision_mode != 'none' requires freeze_vision_encoder=False so "
                    "spatial gradients flow through SigLIP."
                )

        if self.vlm_lr_multiplier <= 0.0:
            raise ValueError(f"vlm_lr_multiplier must be > 0, got {self.vlm_lr_multiplier}")

        if (self.anchor_dim_slice is None) != (self.anchor_active_dim is None):
            raise ValueError("anchor_dim_slice and anchor_active_dim must be both set or both None")
        if self.anchor_size_dim_slice is not None and (
            self.anchor_dim_slice is None or self.anchor_active_dim is None
        ):
            raise ValueError("anchor_size_dim_slice requires both anchor_dim_slice and anchor_active_dim")
        if self.anchor_dim_slice is not None and self.anchor_active_dim is not None:
            if len(self.anchor_dim_slice) != 2:
                raise ValueError(f"anchor_dim_slice must be a 2-tuple (lo, hi), got {self.anchor_dim_slice}")
            lo, hi = self.anchor_dim_slice
            if not 0 <= lo < hi <= self.max_action_dim:
                raise ValueError(
                    f"anchor_dim_slice {(lo, hi)} must satisfy 0 <= lo < hi <= max_action_dim ({self.max_action_dim})"
                )
            if not 0 <= self.anchor_active_dim < self.max_action_dim:
                raise ValueError(
                    f"anchor_active_dim ({self.anchor_active_dim}) must be in [0, {self.max_action_dim})"
                )
            if lo <= self.anchor_active_dim < hi:
                raise ValueError(
                    f"anchor_active_dim ({self.anchor_active_dim}) must be outside anchor_dim_slice [{lo}, {hi})"
                )
            if self.anchor_size_dim_slice is not None:
                if len(self.anchor_size_dim_slice) != 2:
                    raise ValueError(
                        f"anchor_size_dim_slice must be a 2-tuple (lo, hi), got {self.anchor_size_dim_slice}"
                    )
                s_lo, s_hi = self.anchor_size_dim_slice
                if not 0 <= s_lo < s_hi <= self.max_action_dim:
                    raise ValueError(
                        f"anchor_size_dim_slice {(s_lo, s_hi)} must satisfy "
                        f"0 <= lo < hi <= max_action_dim ({self.max_action_dim})"
                    )
                if not (s_hi <= lo or hi <= s_lo):
                    raise ValueError(
                        f"anchor_size_dim_slice {(s_lo, s_hi)} overlaps anchor_dim_slice {(lo, hi)}"
                    )
                if s_lo <= self.anchor_active_dim < s_hi:
                    raise ValueError(
                        f"anchor_active_dim ({self.anchor_active_dim}) must be outside "
                        f"anchor_size_dim_slice [{s_lo}, {s_hi})"
                    )
        if self.anchor_xyz_loss_weight < 0.0:
            raise ValueError(f"anchor_xyz_loss_weight must be >= 0, got {self.anchor_xyz_loss_weight}")
        if self.anchor_size_loss_weight < 0.0:
            raise ValueError(f"anchor_size_loss_weight must be >= 0, got {self.anchor_size_loss_weight}")
        if self.anchor_active_loss_weight < 0.0:
            raise ValueError(
                f"anchor_active_loss_weight must be >= 0, got {self.anchor_active_loss_weight}"
            )

        if not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0.0, 1.0], got {self.state_dropout_prob}")
        if not 0.0 <= self.state_joint_dropout_prob <= 1.0:
            raise ValueError(
                f"state_joint_dropout_prob must be in [0.0, 1.0], got {self.state_joint_dropout_prob}"
            )
        if self.state_dropout_prob + self.state_joint_dropout_prob > 1.0 + 1e-9:
            raise ValueError(
                "state_dropout_prob + state_joint_dropout_prob must be <= 1.0, got "
                f"{self.state_dropout_prob} + {self.state_joint_dropout_prob}"
            )
        if (
            self.state_dropout_preserve_from_dim is not None
            and not 0 <= self.state_dropout_preserve_from_dim <= self.max_state_dim
        ):
            raise ValueError(
                f"state_dropout_preserve_from_dim ({self.state_dropout_preserve_from_dim}) must be in "
                f"[0, {self.max_state_dim}]"
            )
        if self.state_joint_dropout_prob > 0.0 and (
            self.state_dropout_preserve_from_dim is None or self.state_dropout_preserve_from_dim <= 0
        ):
            raise ValueError(
                "state_joint_dropout_prob > 0 requires state_dropout_preserve_from_dim > 0 "
                "(e.g. 16 to drop 16D robot joints while preserving trailing 6D wrist forces)."
            )
        if self.state_joint_noise_std < 0.0:
            raise ValueError(f"state_joint_noise_std must be >= 0, got {self.state_joint_noise_std}")

        if not 0.0 <= self.wrist_camera_dropout_prob <= 1.0:
            raise ValueError(
                f"wrist_camera_dropout_prob must be in [0.0, 1.0], got {self.wrist_camera_dropout_prob}"
            )

        self._ensure_anchor_excluded_from_relative()

    def set_dataset_feature_metadata(self, ds_features: dict[str, dict[str, Any]]) -> None:
        """Record depth keys from dataset metadata and sync state shape to the dataset."""
        self._depth_feature_keys = {k for k, ft in ds_features.items() if is_depth_map(ft)}
        if self.input_features is not None and OBS_STATE in ds_features:
            shape = tuple(ds_features[OBS_STATE]["shape"])
            self.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=shape)
        self._ensure_anchor_excluded_from_relative()

    @property
    def image_features(self) -> dict[str, PolicyFeature]:
        """RGB camera features only (exclude depth maps so they never enter SigLIP)."""
        return {
            key: ft
            for key, ft in super().image_features.items()
            if key not in self._depth_feature_keys
            and key != self.depth_key
            and not key.startswith("observation.depths.")
            and not (len(ft.shape) == 3 and ft.shape[0] == 1)
        }

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        self._ensure_anchor_excluded_from_relative()
        if self.input_features is None or self.output_features is None:
            raise ValueError(
                "input_features and output_features must be resolved (e.g. from the dataset) "
                "before calling validate_features()"
            )
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
            fused=self.optimizer_fused,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def image_observation_delta_indices(self) -> list[int] | None:
        if not self.use_visual_memory:
            return None
        horizon = (self.memory_frames - 1) * self.memory_stride
        return list(range(-horizon, 1, self.memory_stride))

    @property
    def state_observation_delta_indices(self) -> list[int] | None:
        if not self.use_proprioceptive_memory:
            return None
        horizon = (self.memory_frames - 1) * self.memory_stride
        return list(range(-horizon, 1, self.memory_stride))

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
