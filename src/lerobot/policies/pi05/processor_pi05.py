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

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    TokenizerProcessorStep,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import ACTION, OBS_STATE

from .configuration_pi05 import PI05Config

_GEOMETRIC_TRANSFORM_TYPES = frozenset(
    {
        "RandomCrop",
        "RandomResizedCrop",
        "RandomRotation",
        "RandomAffine",
        "RandomPerspective",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "CenterCrop",
        "ElasticTransform",
    }
)


def _has_anchor_outputs(config: PI05Config) -> bool:
    if (
        getattr(config, "anchor_dim_slice", None) is not None
        or getattr(config, "anchor_size_dim_slice", None) is not None
        or getattr(config, "anchor_active_dim", None) is not None
    ):
        return True
    action_names = getattr(config, "action_feature_names", None) or []
    return any("anchor" in str(name).lower() for name in action_names)


def _infer_robot_action_dim(config: PI05Config) -> int:
    starts: list[int] = []
    anchor_dim_slice = getattr(config, "anchor_dim_slice", None)
    if anchor_dim_slice is not None:
        starts.append(int(anchor_dim_slice[0]))
    anchor_size_dim_slice = getattr(config, "anchor_size_dim_slice", None)
    if anchor_size_dim_slice is not None:
        starts.append(int(anchor_size_dim_slice[0]))
    anchor_active_dim = getattr(config, "anchor_active_dim", None)
    if anchor_active_dim is not None:
        starts.append(int(anchor_active_dim))
    return min(starts) if starts else 16


def set_processor_training(pipeline: Any, mode: bool = True) -> None:
    """Toggle training-only behavior on processor steps that support ``set_training``."""
    for step in getattr(pipeline, "steps", ()):
        setter = getattr(step, "set_training", None)
        if callable(setter):
            setter(mode)


@contextmanager
def processor_eval_mode(pipeline: Any) -> Iterator[None]:
    """Temporarily disable training-only processor augmentations (e.g. state dropout/noise)."""
    steps = getattr(pipeline, "steps", ())
    prev_states = [
        (step, bool(step.training))
        for step in steps
        if callable(getattr(step, "set_training", None)) and hasattr(step, "training")
    ]
    for step, _ in prev_states:
        step.set_training(False)
    try:
        yield
    finally:
        for step, prev in prev_states:
            step.set_training(prev)


def _with_anchor_excluded(exclude_joints: Sequence[str] | None, config: PI05Config) -> list[str]:
    joints = list(exclude_joints or [])
    if _has_anchor_outputs(config) and not any(str(joint).lower() == "anchor" for joint in joints):
        joints.append("anchor")
    return joints


def validate_no_geometric_augmentations_for_spatial_supervision(
    policy_cfg: PI05Config,
    image_transforms_cfg: Any | None,
) -> None:
    """Ensure geometric image augmentations are disabled when spatial depth supervision is active."""
    spatial_mode = getattr(policy_cfg, "spatial_supervision_mode", "none")
    if spatial_mode in (None, "none") or image_transforms_cfg is None:
        return

    enabled = (
        image_transforms_cfg.get("enable", False)
        if isinstance(image_transforms_cfg, dict)
        else getattr(image_transforms_cfg, "enable", False)
    )
    if not enabled:
        return

    tfs = (
        image_transforms_cfg.get("tfs", {})
        if isinstance(image_transforms_cfg, dict)
        else getattr(image_transforms_cfg, "tfs", {})
    )
    if not isinstance(tfs, dict):
        return

    offending: list[str] = []
    for tf_name, tf_cfg in tfs.items():
        if isinstance(tf_cfg, dict):
            tf_type = tf_cfg.get("type", "")
            weight = tf_cfg.get("weight", 1.0)
        else:
            tf_type = getattr(tf_cfg, "type", "")
            weight = getattr(tf_cfg, "weight", 1.0)
        if float(weight) > 0.0 and tf_type in _GEOMETRIC_TRANSFORM_TYPES:
            offending.append(f"{tf_name} ({tf_type})")

    if offending:
        raise ValueError(
            "Geometric image augmentations cannot be enabled together with "
            f"spatial_supervision_mode={spatial_mode!r} because they misalign RGB views with "
            f"depth maps. Disable or remove: {', '.join(offending)}."
        )


@ProcessorStepRegistry.register(name="pi05_prepare_state_tokenizer_processor_step")
@dataclass
class Pi05PrepareStateTokenizerProcessorStep(ProcessorStep):
    """
    Processor step to prepare the state and tokenize the language input.
    """

    max_state_dim: int = 32
    task_key: str = "task"
    # MEM section III-D represents proprioception with a linear projection into the
    # backbone instead of discretized prompt tokens, so the state is carried once.
    # Set from `PI05Config.use_proprioceptive_memory`; stock PI0.5 keeps it in the prompt.
    include_state_in_prompt: bool = True
    state_dropout_prob: float = 0.0
    state_joint_dropout_prob: float = 0.0
    state_dropout_preserve_from_dim: int | None = None
    state_joint_noise_std: float = 0.0
    # Runtime-only training switch: never serialized, defaults to False on deserialization
    # so offline/held-out evaluation with ground-truth actions never leaks dropout or noise.
    _training: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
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
        if self.state_dropout_preserve_from_dim is not None and self.state_dropout_preserve_from_dim < 0:
            raise ValueError(
                "state_dropout_preserve_from_dim must be non-negative or None, "
                f"got {self.state_dropout_preserve_from_dim}"
            )
        if self.state_joint_dropout_prob > 0.0 and (
            self.state_dropout_preserve_from_dim is None or self.state_dropout_preserve_from_dim <= 0
        ):
            raise ValueError(
                "state_joint_dropout_prob > 0 requires state_dropout_preserve_from_dim > 0."
            )
        if self.state_joint_noise_std < 0.0:
            raise ValueError(f"state_joint_noise_std must be >= 0.0, got {self.state_joint_noise_std}")

    @property
    def training(self) -> bool:
        return self._training

    def set_training(self, mode: bool = True) -> None:
        self._training = bool(mode)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()

        observation = transition.get(TransitionKey.OBSERVATION)
        state = observation.get(OBS_STATE) if observation is not None else None
        if state is None:
            raise ValueError("State is required for PI05")
        complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA)
        if complementary_data is None:
            raise ValueError("Complementary data is required for PI05")
        tasks = complementary_data.get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")
        if isinstance(tasks, str):
            tasks = [tasks]

        # TODO: check if this necessary
        state = deepcopy(state)

        # Strictly gate dropout & noise on explicit training mode (never ACTION presence)
        # so held-out evaluation and deserialized checkpoints remain deterministic and clean.
        is_train = self._training
        apply_dropout = is_train and (self.state_dropout_prob > 0.0 or self.state_joint_dropout_prob > 0.0)
        # 0 = keep full State:, 1 = full SLA dropout (omit State:), 2 = drop joints & emit Force:
        drop_modes = [0] * len(tasks)
        if apply_dropout:
            draws = np.random.random(len(tasks))
            for i, u in enumerate(draws):
                if u < self.state_dropout_prob:
                    drop_modes[i] = 1
                elif u < self.state_dropout_prob + self.state_joint_dropout_prob:
                    drop_modes[i] = 2

        discretized_states = None
        if self.include_state_in_prompt:
            # State should already be normalized to [-1, 1] by the NormalizerProcessorStep that runs before this step
            # Discretize into 256 bins (see openpi `PaligemmaTokenizer.tokenize()`)
            prompt_state = state[:, -1] if state.ndim == 3 else state
            if prompt_state.ndim == 1:
                prompt_state = prompt_state.unsqueeze(0)
            state_np: np.ndarray = prompt_state.detach().float().cpu().numpy().copy()
            if is_train and self.state_joint_noise_std > 0.0:
                noise_end = (
                    min(self.state_dropout_preserve_from_dim, state_np.shape[1])
                    if self.state_dropout_preserve_from_dim is not None
                    else state_np.shape[1]
                )
                if noise_end > 0:
                    for i, mode in enumerate(drop_modes):
                        if mode == 0 and i < state_np.shape[0]:
                            state_np[i, :noise_end] += np.random.normal(
                                0.0, self.state_joint_noise_std, size=noise_end
                            )
            state_np = np.clip(state_np, -1.0, 1.0)
            discretized_states = np.asarray(np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1])) - 1
            discretized_states = np.clip(discretized_states, 0, 255)

        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            mode = drop_modes[i]
            if discretized_states is None or mode == 1:
                full_prompt = f"Task: {cleaned_text};\nAction: "
            elif mode == 2:
                preserve_from = self.state_dropout_preserve_from_dim
                if preserve_from is None or preserve_from >= discretized_states.shape[1]:
                    full_prompt = f"Task: {cleaned_text};\nAction: "
                else:
                    force_str = " ".join(map(str, discretized_states[i, preserve_from:]))
                    full_prompt = f"Task: {cleaned_text}, Force: {force_str};\nAction: "
            else:
                state_str = " ".join(map(str, discretized_states[i]))
                full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            full_prompts.append(full_prompt)

        complementary_data = dict(complementary_data)
        complementary_data[self.task_key] = full_prompts
        transition[TransitionKey.COMPLEMENTARY_DATA] = complementary_data
        # Normalize state to [-1, 1] range if needed (assuming it's already normalized by normalizer processor step!!)
        # Discretize into 256 bins (see openpi `PaligemmaTokenizer.tokenize()`)
        return transition

    def get_config(self) -> dict[str, Any]:
        return {
            "max_state_dim": self.max_state_dim,
            "task_key": self.task_key,
            "include_state_in_prompt": self.include_state_in_prompt,
            "state_dropout_prob": self.state_dropout_prob,
            "state_joint_dropout_prob": self.state_joint_dropout_prob,
            "state_dropout_preserve_from_dim": self.state_dropout_preserve_from_dim,
            "state_joint_noise_std": self.state_joint_noise_std,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        This step does not alter the feature definitions.
        """
        return features


@ProcessorStepRegistry.register(name="pi05_split_anchor_action_postprocessor_step")
@dataclass
class SplitAnchorActionPostprocessorStep(ProcessorStep):
    """Split robot control actions from predicted anchor metadata during postprocessing."""

    enabled: bool = False
    robot_action_dim: int = 16
    anchor_key: str = "predicted_anchor"
    _last_predicted_anchor: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if not self.enabled:
            return transition

        action = transition.get(TransitionKey.ACTION)
        if action is None or not isinstance(action, torch.Tensor) or action.shape[-1] <= self.robot_action_dim:
            return transition

        new_transition = transition.copy()
        robot_action = action[..., : self.robot_action_dim]
        anchor_meta = action[..., self.robot_action_dim :].clone()

        complementary_data = new_transition.get(TransitionKey.COMPLEMENTARY_DATA)
        complementary_data = dict(complementary_data) if complementary_data is not None else {}
        complementary_data[self.anchor_key] = anchor_meta

        self._last_predicted_anchor = anchor_meta.detach().clone()

        new_transition[TransitionKey.ACTION] = robot_action
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary_data
        return new_transition

    def get_last_predicted_anchor(self) -> torch.Tensor | None:
        return self._last_predicted_anchor

    def reset(self) -> None:
        self._last_predicted_anchor = None

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "robot_action_dim": self.robot_action_dim,
            "anchor_key": self.anchor_key,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        if not self.enabled:
            return features
        action_features = features.get(PipelineFeatureType.ACTION)
        if action_features and ACTION in action_features:
            action_ft = action_features[ACTION]
            if action_ft.shape and action_ft.shape[-1] > self.robot_action_dim:
                new_features = {k: dict(v) for k, v in features.items()}
                new_shape = (*action_ft.shape[:-1], self.robot_action_dim)
                new_features[PipelineFeatureType.ACTION][ACTION] = PolicyFeature(
                    type=action_ft.type, shape=new_shape
                )
                return new_features
        return features


def make_pi05_pre_post_processors(
    config: PI05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for the PI0 policy.

    The pre-processing pipeline prepares input data for the model by:
    1. Renaming features to match pretrained configurations.
    2. Normalizing input and output features based on dataset statistics.
    3. Adding a batch dimension.
    4. Appending a newline character to the task description for tokenizer compatibility.
    5. Tokenizing the text prompt using the PaliGemma tokenizer.
    6. Moving all data to the specified device.

    The post-processing pipeline handles the model's output by:
    1. Moving data to the CPU.
    2. Unnormalizing the output features to their original scale.

    Args:
        config: The configuration object for the PI0 policy.
        dataset_stats: A dictionary of statistics for normalization.
        preprocessor_kwargs: Additional arguments for the pre-processor pipeline.
        postprocessor_kwargs: Additional arguments for the post-processor pipeline.

    Returns:
        A tuple containing the configured pre-processor and post-processor pipelines.
    """

    exclude_joints = _with_anchor_excluded(getattr(config, "relative_exclude_joints", []), config)
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=exclude_joints,
        action_names=getattr(config, "action_feature_names", None),
    )

    steps = make_default_policy_processor_steps(config, dataset_stats)

    anchor_enabled = _has_anchor_outputs(config) and (
        getattr(config, "anchor_dim_slice", None) is not None
        or getattr(config, "anchor_size_dim_slice", None) is not None
        or getattr(config, "anchor_active_dim", None) is not None
    )
    split_anchor_step = SplitAnchorActionPostprocessorStep(
        enabled=anchor_enabled,
        robot_action_dim=_infer_robot_action_dim(config),
    )

    # OpenPI order: raw → relative → normalize → model → unnormalize → absolute
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,  # To mimic the same processor as pretrained one
        steps.add_batch_dim,
        relative_step,
        # NOTE: NormalizerProcessorStep MUST come before Pi05PrepareStateTokenizerProcessorStep
        # because the tokenizer step expects normalized state in [-1, 1] range for discretization
        steps.normalize,
        Pi05PrepareStateTokenizerProcessorStep(
            max_state_dim=config.max_state_dim,
            include_state_in_prompt=not config.use_proprioceptive_memory,
            state_dropout_prob=getattr(config, "state_dropout_prob", 0.0),
            state_joint_dropout_prob=getattr(config, "state_joint_dropout_prob", 0.0),
            state_dropout_preserve_from_dim=getattr(config, "state_dropout_preserve_from_dim", None),
            state_joint_noise_std=getattr(config, "state_joint_noise_std", 0.0),
        ),
        TokenizerProcessorStep(
            tokenizer_name=config.text_tokenizer_name,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        steps.to_device,
    ]

    output_steps: list[ProcessorStep] = [
        steps.unnormalize,
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        steps.to_cpu,
        split_anchor_step,
    ]

    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)


def make_pi05_pre_post_processors_from_pretrained(
    config: PI05Config,
    pretrained_path: str | Path,
    *,
    revision: str | None = None,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    dataset_meta: Any | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = "policy_preprocessor.json",
    postprocessor_config_filename: str = "policy_postprocessor.json",
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Load pretrained PI0.5 processors and align them with the active PI05Config."""
    del dataset_meta  # Features and stats arrive via `config` and `dataset_stats`.

    pre_overrides = deepcopy(preprocessor_overrides) if preprocessor_overrides is not None else {}
    post_overrides = deepcopy(postprocessor_overrides) if postprocessor_overrides is not None else {}

    state_step_ov = dict(pre_overrides.get("pi05_prepare_state_tokenizer_processor_step", {}))
    state_step_ov.setdefault("max_state_dim", config.max_state_dim)
    state_step_ov.setdefault("include_state_in_prompt", not config.use_proprioceptive_memory)
    state_step_ov.setdefault("state_dropout_prob", getattr(config, "state_dropout_prob", 0.0))
    state_step_ov.setdefault("state_joint_dropout_prob", getattr(config, "state_joint_dropout_prob", 0.0))
    state_step_ov.setdefault(
        "state_dropout_preserve_from_dim",
        getattr(config, "state_dropout_preserve_from_dim", None),
    )
    state_step_ov.setdefault("state_joint_noise_std", getattr(config, "state_joint_noise_std", 0.0))
    pre_overrides["pi05_prepare_state_tokenizer_processor_step"] = state_step_ov

    tok_ov = dict(pre_overrides.get("tokenizer_processor", {}))
    tok_ov.setdefault("max_length", config.tokenizer_max_length)
    pre_overrides["tokenizer_processor"] = tok_ov

    if config.use_relative_actions or "relative_actions_processor" in pre_overrides:
        rel_ov = dict(pre_overrides.get("relative_actions_processor", {}))
        rel_ov.setdefault("enabled", config.use_relative_actions)
        rel_ov["exclude_joints"] = _with_anchor_excluded(
            rel_ov.get("exclude_joints", getattr(config, "relative_exclude_joints", [])),
            config,
        )
        if getattr(config, "action_feature_names", None) is not None:
            rel_ov.setdefault("action_names", list(config.action_feature_names))
        pre_overrides["relative_actions_processor"] = rel_ov

    if config.use_relative_actions or "absolute_actions_processor" in post_overrides:
        abs_ov = dict(post_overrides.get("absolute_actions_processor", {}))
        abs_ov.setdefault("enabled", config.use_relative_actions)
        post_overrides["absolute_actions_processor"] = abs_ov

    if dataset_stats is not None:
        norm_ov = dict(pre_overrides.get("normalizer_processor", {}))
        norm_ov.setdefault("stats", dataset_stats)
        if config.input_features or config.output_features:
            norm_ov.setdefault(
                "features",
                {**(config.input_features or {}), **(config.output_features or {})},
            )
        norm_ov.setdefault("norm_map", config.normalization_mapping)
        pre_overrides["normalizer_processor"] = norm_ov

        unnorm_ov = dict(post_overrides.get("unnormalizer_processor", {}))
        unnorm_ov.setdefault("stats", dataset_stats)
        if config.output_features:
            unnorm_ov.setdefault("features", dict(config.output_features))
        unnorm_ov.setdefault("norm_map", config.normalization_mapping)
        post_overrides["unnormalizer_processor"] = unnorm_ov

    # Pop optional SplitAnchor override before loading from disk so stock checkpoints
    # without that serialized step do not fail unused-override validation.
    anchor_ov = dict(post_overrides.pop("pi05_split_anchor_action_postprocessor_step", {}))

    preprocessor, postprocessor = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
        trust_remote_code=config.trust_remote_code,
    )

    if config.device is not None and "device_processor" not in pre_overrides:
        from lerobot.processor import DeviceProcessorStep

        for step in preprocessor.steps:
            if isinstance(step, DeviceProcessorStep):
                step.device = config.device
                step.__post_init__()

    anchor_dim_slice = getattr(config, "anchor_dim_slice", None)
    anchor_size_dim_slice = getattr(config, "anchor_size_dim_slice", None)
    anchor_active_dim = getattr(config, "anchor_active_dim", None)
    anchor_enabled = (
        anchor_dim_slice is not None or anchor_size_dim_slice is not None or anchor_active_dim is not None
    )
    robot_action_dim = _infer_robot_action_dim(config)

    existing_split_steps = [
        step for step in postprocessor.steps if isinstance(step, SplitAnchorActionPostprocessorStep)
    ]
    if existing_split_steps:
        for step in existing_split_steps:
            step.enabled = anchor_ov.get("enabled", anchor_enabled)
            step.robot_action_dim = anchor_ov.get("robot_action_dim", robot_action_dim)
            step.anchor_key = anchor_ov.get("anchor_key", "predicted_anchor")
    else:
        split_step = SplitAnchorActionPostprocessorStep(
            enabled=anchor_ov.get("enabled", anchor_enabled),
            robot_action_dim=anchor_ov.get("robot_action_dim", robot_action_dim),
            anchor_key=anchor_ov.get("anchor_key", "predicted_anchor"),
        )
        postprocessor.steps = [*postprocessor.steps, split_step]
        if getattr(postprocessor, "_serialized_state_filenames", None) is not None:
            postprocessor._serialized_state_filenames = (*postprocessor._serialized_state_filenames, None)

    return preprocessor, postprocessor
