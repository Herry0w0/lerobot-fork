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

import inspect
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
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import OBS_STATE

from .configuration_pi05 import PI05Config


def set_processor_training(pipeline: Any, mode: bool = True, *, seed: int | None = None) -> None:
    """Toggle training-only behavior on processor steps that support ``set_training``."""
    for step in getattr(pipeline, "steps", ()):
        setter = getattr(step, "set_training", None)
        if callable(setter):
            if seed is not None and "seed" in inspect.signature(setter).parameters:
                setter(mode, seed=seed)
            else:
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


def _with_chassis_excluded(exclude_joints: Sequence[str] | None, config: PI05Config) -> list[str]:
    joints = list(exclude_joints or [])
    has_chassis = getattr(config, "chassis_action_dim", None) is not None or any(
        "chassis" in str(name).lower() for name in (getattr(config, "action_feature_names", None) or [])
    )
    if has_chassis and not any(str(joint).lower() == "chassis" for joint in joints):
        joints.append("chassis")
    return joints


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
    # Runtime-only training switch & optional rank-isolated RNG: never serialized,
    # defaults to False on deserialization so eval and real-robot inference remain deterministic.
    _training: bool = field(default=False, init=False, repr=False)
    _rng: np.random.Generator | None = field(default=None, init=False, repr=False)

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
            raise ValueError("state_joint_dropout_prob > 0 requires state_dropout_preserve_from_dim > 0.")
        if self.state_joint_noise_std < 0.0:
            raise ValueError(f"state_joint_noise_std must be >= 0.0, got {self.state_joint_noise_std}")

    @property
    def training(self) -> bool:
        return self._training

    def set_training(self, mode: bool = True, *, seed: int | None = None) -> None:
        self._training = bool(mode)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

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

        is_train = self._training
        apply_dropout = is_train and (self.state_dropout_prob > 0.0 or self.state_joint_dropout_prob > 0.0)
        # 0 = keep full State:, 1 = full dropout (omit State:), 2 = drop joints & emit Force:
        drop_modes = [0] * len(tasks)
        if apply_dropout:
            draws = (
                self._rng.random(len(tasks))
                if self._rng is not None
                else np.random.random(len(tasks))
            )
            for i, u in enumerate(draws):
                if u < self.state_dropout_prob:
                    drop_modes[i] = 1
                elif u < self.state_dropout_prob + self.state_joint_dropout_prob:
                    drop_modes[i] = 2

        discretized_states = None
        if self.include_state_in_prompt:
            # State should already be normalized to [-1, 1] by the NormalizerProcessorStep that runs before this step.
            # Guard against NaN/Inf and clip to [-1, 1] / [0, 255] so heavy wrist F/T spikes exceeding q01/q99
            # never emit out-of-vocab `-1` tokens or silently saturate NaN to bin 255.
            prompt_state = state[:, -1] if state.ndim == 3 else state
            if prompt_state.ndim == 1:
                prompt_state = prompt_state.unsqueeze(0)
            state_np: np.ndarray = prompt_state.detach().float().cpu().numpy().copy()
            if not np.all(np.isfinite(state_np)):
                raise ValueError(
                    "observation.state contains non-finite (NaN/Inf) values before Pi0.5 state discretization."
                )
            if is_train and self.state_joint_noise_std > 0.0:
                noise_end = (
                    min(self.state_dropout_preserve_from_dim, state_np.shape[1])
                    if self.state_dropout_preserve_from_dim is not None
                    else state_np.shape[1]
                )
                if noise_end > 0:
                    for i, mode in enumerate(drop_modes):
                        if mode == 0 and i < state_np.shape[0]:
                            noise = (
                                self._rng.normal(0.0, self.state_joint_noise_std, size=noise_end)
                                if self._rng is not None
                                else np.random.normal(0.0, self.state_joint_noise_std, size=noise_end)
                            )
                            state_np[i, :noise_end] += noise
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

    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=_with_chassis_excluded(getattr(config, "relative_exclude_joints", []), config),
        action_names=getattr(config, "action_feature_names", None),
        state_names=getattr(config, "state_feature_names", None),
        state_anchor_index=-1 if config.use_proprioceptive_memory else 0,
    )

    steps = make_default_policy_processor_steps(config, dataset_stats)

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
    ]

    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)


def _step_index_or_default(steps: list[ProcessorStep], step_type: type[ProcessorStep], default: int) -> int:
    for index, step in enumerate(steps):
        if isinstance(step, step_type):
            return index
    return default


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
    """Load pretrained PI0.5 processors (e.g. stock or customized pi05_base) and align with PI05Config.

    Stock ``lerobot/pi05_base`` checkpoints do not include ``relative_actions_processor`` or
    ``absolute_actions_processor`` in their serialized JSON pipelines. Like FastWAM, overrides for
    those steps are held back during loading and either applied in-place (if present) or inserted
    at the canonical OpenPI positions (before ``NormalizerProcessorStep`` / after
    ``UnnormalizerProcessorStep``) when ``use_relative_actions`` is enabled.
    """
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

    explicit_tokenizer_override = "tokenizer_processor" in pre_overrides
    has_bundled_tokenizer = Path(str(pretrained_path)).is_dir() and (
        Path(str(pretrained_path)) / "tokenizer"
    ).is_dir()
    # Forward explicit non-default config.text_tokenizer_name (e.g. local offline mirror) before
    # TokenizerProcessorStep.__post_init__ runs so gated Hub defaults don't fail offline, while
    # preserving self-contained checkpoint-bundled `tokenizer/` artifacts when present.
    if (
        not explicit_tokenizer_override
        and not has_bundled_tokenizer
        and getattr(config, "text_tokenizer_name", None)
        and config.text_tokenizer_name != PI05Config.text_tokenizer_name
    ):
        pre_overrides["tokenizer_processor"] = {
            "tokenizer_name": config.text_tokenizer_name,
            "max_length": config.tokenizer_max_length,
        }

    # Hold back relative/absolute overrides so stock pi05_base JSONs without these steps don't KeyError.
    raw_rel_ov = pre_overrides.pop("relative_actions_processor", None)
    raw_abs_ov = post_overrides.pop("absolute_actions_processor", None)

    rel_ov: dict[str, Any] | None = None
    if config.use_relative_actions or raw_rel_ov is not None:
        rel_ov = dict(raw_rel_ov or {})
        rel_ov.setdefault("enabled", config.use_relative_actions)
        rel_ov["exclude_joints"] = _with_chassis_excluded(
            rel_ov.get("exclude_joints", getattr(config, "relative_exclude_joints", [])),
            config,
        )
        if getattr(config, "action_feature_names", None) is not None:
            rel_ov.setdefault("action_names", list(config.action_feature_names))
        if getattr(config, "state_feature_names", None) is not None:
            rel_ov.setdefault("state_names", list(config.state_feature_names))
        if config.use_proprioceptive_memory:
            rel_ov.setdefault("state_anchor_index", -1)

    abs_ov: dict[str, Any] | None = None
    if config.use_relative_actions or raw_abs_ov is not None:
        abs_ov = dict(raw_abs_ov or {})
        abs_ov.setdefault("enabled", config.use_relative_actions)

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

    preprocessor, postprocessor = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
        trust_remote_code=config.trust_remote_code,
    )

    relative_step = next(
        (step for step in preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)), None
    )
    absolute_step = next(
        (step for step in postprocessor.steps if isinstance(step, AbsoluteActionsProcessorStep)), None
    )
    want_relative = bool(rel_ov and rel_ov.get("enabled", False)) or bool(
        abs_ov and abs_ov.get("enabled", False)
    )

    if relative_step is None and want_relative:
        relative_step = RelativeActionsProcessorStep(
            enabled=bool((rel_ov or {}).get("enabled", config.use_relative_actions)),
            exclude_joints=list((rel_ov or {}).get("exclude_joints", [])),
            action_names=(rel_ov or {}).get("action_names"),
            state_names=(rel_ov or {}).get("state_names"),
            state_anchor_index=int(
                (rel_ov or {}).get("state_anchor_index", -1 if config.use_proprioceptive_memory else 0)
            ),
        )
        pre_steps = list(preprocessor.steps)
        insert_at = _step_index_or_default(pre_steps, NormalizerProcessorStep, 0)
        pre_steps.insert(insert_at, relative_step)
        preprocessor.steps = pre_steps
    elif relative_step is not None and rel_ov is not None:
        for key, value in rel_ov.items():
            setattr(relative_step, key, value)

    if absolute_step is None and want_relative:
        absolute_step = AbsoluteActionsProcessorStep(
            enabled=bool((abs_ov or {}).get("enabled", config.use_relative_actions)),
            relative_step=relative_step,
        )
        post_steps = list(postprocessor.steps)
        unnorm_idx = _step_index_or_default(post_steps, UnnormalizerProcessorStep, -1)
        post_steps.insert(unnorm_idx + 1, absolute_step)
        postprocessor.steps = post_steps
    elif absolute_step is not None:
        if abs_ov is not None:
            for key, value in abs_ov.items():
                setattr(absolute_step, key, value)
        if absolute_step.relative_step is None and relative_step is not None:
            absolute_step.relative_step = relative_step

    if not explicit_tokenizer_override:
        for step in preprocessor.steps:
            if isinstance(step, TokenizerProcessorStep):
                step.max_length = config.tokenizer_max_length

    if config.device is not None and "device_processor" not in pre_overrides:
        from lerobot.processor import DeviceProcessorStep

        for step in preprocessor.steps:
            if isinstance(step, DeviceProcessorStep):
                step.device = config.device
                step.__post_init__()

    return preprocessor, postprocessor
