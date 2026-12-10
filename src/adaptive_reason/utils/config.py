"""Pydantic v2 configuration schemas and YAML I/O for ADAPTIVE-REASON."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class StreamPhaseConfig(BaseModel):
    """Configuration for a single phase in a composite multi-regime stream."""

    name: str
    regime_type: Literal[
        "stationary",
        "covariate_shift",
        "concept_drift",
        "class_incremental",
        "recurring",
        "noisy",
    ]
    num_steps: int = Field(ge=1, default=20)
    shift_intensity: float = Field(ge=0.0, default=1.0)
    domain_id: int = Field(ge=0, default=0)
    concept_id: int = Field(ge=0, default=0)
    active_classes: list[int] | None = None
    label_noise_rate: float = Field(ge=0.0, le=0.9, default=0.0)
    input_noise_std: float = Field(ge=0.0, default=0.0)
    gradual_transition_steps: int = Field(ge=0, default=0)


class StreamConfig(BaseModel):
    """Configuration for the Data Stream Engine."""

    dataset: Literal[
        "synthetic_gaussian",
        "rotating_hyperplane",
        "sea",
        "rotated_mnist",
        "permuted_mnist",
        "split_cifar100",
        "cifar100_c",
        "domainnet_mini",
        "electricity",
        "insects",
    ] = "synthetic_gaussian"
    scenario: Literal[
        "stationary",
        "abrupt",
        "gradual",
        "recurring",
        "class_il",
        "domain_il",
        "task_il",
        "composite",
    ] = "abrupt"
    input_dim: int = Field(ge=1, default=16)
    num_classes: int = Field(ge=2, default=6)
    batch_size: int = Field(ge=4, default=32)
    num_steps: int = Field(ge=2, default=60)
    num_tasks: int = Field(ge=1, default=3)
    shift_intensity: float = Field(ge=0.0, default=1.5)
    shift_frequency: int = Field(ge=1, default=20)
    gradual_window: int = Field(ge=1, default=10)
    label_noise_rate: float = Field(ge=0.0, le=0.9, default=0.0)
    input_noise_std: float = Field(ge=0.0, default=0.0)
    expose_task_id: bool = False
    eval_samples_per_regime: int = Field(ge=10, default=128)
    data_root: str = "datasets"
    download: bool = False
    phases: list[StreamPhaseConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_task_exposure(self) -> "StreamConfig":
        if self.scenario == "task_il":
            self.expose_task_id = True
        return self


class ModelConfig(BaseModel):
    """Backbone model architecture configuration."""

    architecture: Literal["mlp", "cnn", "resnet18"] = "mlp"
    input_dim: int = Field(ge=1, default=16)
    input_channels: int = Field(ge=1, default=1)
    image_size: int = Field(ge=8, default=28)
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 64])
    num_classes: int = Field(ge=2, default=6)
    dropout: float = Field(ge=0.0, lt=0.9, default=0.1)
    norm_type: Literal["batch", "layer", "group", "none"] = "batch"
    ensemble_size: int = Field(ge=1, default=1)


class MemoryConfig(BaseModel):
    """Bounded experience replay memory configuration."""

    capacity: int = Field(ge=0, default=500)
    max_bytes: int | None = Field(default=None, ge=1024)
    selection_strategy: Literal[
        "reservoir",
        "class_balanced",
        "ring",
        "importance_weighted",
    ] = "reservoir"
    store_logits: bool = True
    probe_size: int = Field(ge=0, default=64)


class DriftConfig(BaseModel):
    """Distribution shift detector configuration."""

    enable_feature_shift: bool = True
    enable_label_shift: bool = True
    enable_error_drift: bool = True
    enable_adwin: bool = True
    enable_confidence_shift: bool = True
    reference_window: int = Field(ge=16, default=64)
    ks_alpha: float = Field(gt=0.0, lt=0.5, default=0.01)
    mmd_threshold: float = Field(gt=0.0, default=0.15)
    js_label_threshold: float = Field(gt=0.0, default=0.12)
    adwin_delta: float = Field(gt=0.0, lt=1.0, default=0.002)
    page_hinkley_delta: float = Field(gt=0.0, default=0.005)
    page_hinkley_lambda: float = Field(gt=0.0, default=0.25)
    confidence_z_threshold: float = Field(gt=0.0, default=2.0)


class UncertaintyConfig(BaseModel):
    """Uncertainty estimation and post-hoc calibration configuration."""

    method: Literal["softmax", "mc_dropout", "ensemble"] = "mc_dropout"
    mc_passes: int = Field(ge=2, default=4)
    enable_temperature_scaling: bool = True
    ece_bins: int = Field(ge=2, default=10)
    probe_every_n_steps: int = Field(ge=1, default=2)
    mc_every_n_steps: int = Field(ge=1, default=1)


class ContinualLearningConfig(BaseModel):
    """Hyperparameters for continual learning strategies."""

    default_strategy: Literal[
        "noop",
        "naive_finetune",
        "experience_replay",
        "ewc",
        "lwf",
        "der_pp",
        "agem",
        "tta_tent",
        "buffer_realignment",
    ] = "experience_replay"
    optimizer: Literal["sgd", "adam"] = "adam"
    learning_rate: float = Field(gt=0.0, default=1e-3)
    weight_decay: float = Field(ge=0.0, default=0.0)
    epochs_per_batch: int = Field(ge=1, default=2)
    replay_batch_size: int = Field(ge=1, default=32)
    ewc_lambda: float = Field(ge=0.0, default=25.0)
    ewc_online_gamma: float = Field(ge=0.0, le=1.0, default=0.9)
    lwf_alpha: float = Field(ge=0.0, default=1.0)
    lwf_temperature: float = Field(gt=0.0, default=2.0)
    der_alpha: float = Field(ge=0.0, default=0.5)
    der_beta: float = Field(ge=0.0, default=0.5)
    tta_lr: float = Field(gt=0.0, default=1e-3)
    tta_entropy_margin: float = Field(gt=0.0, default=1.5)
    realignment_purge_fraction: float = Field(gt=0.0, le=1.0, default=0.35)


class BudgetConfig(BaseModel):
    """Explicit computational and memory budget constraints."""

    max_total_flops: float | None = Field(default=None, gt=0.0)
    max_memory_mb: float | None = Field(default=None, gt=0.0)
    charge_controller_flops: bool = True


class ControllerConfig(BaseModel):
    """Adaptive strategy controller configuration."""

    controller_type: Literal["rule_based", "bandit", "fixed", "periodic"] = "rule_based"
    fixed_strategy: str = "experience_replay"
    periodic_interval: int = Field(ge=1, default=5)
    decision_frequency: int = Field(ge=1, default=1)
    disable_shift_detection: bool = False
    disable_uncertainty: bool = False
    disable_regularization: bool = False
    available_strategies: list[str] = Field(
        default_factory=lambda: [
            "noop",
            "tta_tent",
            "ewc",
            "experience_replay",
            "der_pp",
            "buffer_realignment",
        ]
    )
    stationary_skip_confidence: float = Field(ge=0.0, le=1.0, default=0.80)
    stationary_accuracy_floor: float = Field(ge=0.0, le=1.0, default=0.85)
    retention_drop_threshold: float = Field(ge=0.0, le=1.0, default=0.08)
    uncertainty_high_threshold: float = Field(ge=0.0, default=0.90)
    cooldown_steps: int = Field(ge=0, default=2)
    bandit_gamma: float = Field(gt=0.0, le=1.0, default=0.15)
    bandit_discount: float = Field(gt=0.0, le=1.0, default=0.92)
    bandit_cost_weight: float = Field(ge=0.0, default=0.05)


class EvaluationConfig(BaseModel):
    """Evaluation and reporting configuration."""

    eval_every_n_steps: int = Field(ge=1, default=1)
    recovery_tolerance: float = Field(ge=0.0, le=0.5, default=0.05)
    output_dir: str = "results"
    save_artifacts: bool = True


class ExperimentConfig(BaseModel):
    """Top-level validated experiment configuration."""

    name: str = "adaptive_reason_experiment"
    seed: int = Field(ge=0, default=42)
    deterministic: bool = True
    device: Literal["auto", "cuda", "cpu"] = "auto"
    stream: StreamConfig = Field(default_factory=StreamConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    continual_learning: ContinualLearningConfig = Field(default_factory=ContinualLearningConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    controller: ControllerConfig = Field(default_factory=ControllerConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def sync_dimensions(self) -> "ExperimentConfig":
        if self.model.architecture == "mlp":
            self.model.input_dim = self.stream.input_dim
        self.model.num_classes = self.stream.num_classes
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return ExperimentConfig.model_validate(raw)


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Serialize a validated ExperimentConfig to YAML."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.model_dump(mode="json"), handle, sort_keys=False)
    return cfg_path
