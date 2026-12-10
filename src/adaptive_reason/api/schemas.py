"""Strictly validated Pydantic v2 API request & response schemas for ADAPTIVE-REASON."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ExperimentCreateRequest(BaseModel):
    """Strictly allowlisted experiment creation request (zero arbitrary code execution)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default="interactive_lab_run",
        min_length=2,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_\-\s]+$",
    )
    dataset: Literal[
        "synthetic_gaussian",
        "sea",
        "rotating_hyperplane",
        "rotated_mnist",
        "permuted_mnist",
        "split_cifar100",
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
    ] = "composite"
    architecture: Literal["mlp", "cnn"] = "mlp"
    controller_type: Literal["rule_based", "bandit", "fixed", "periodic"] = "rule_based"
    learning_strategy: Literal[
        "naive_finetune",
        "experience_replay",
        "ewc",
        "lwf",
        "der_pp",
        "agem",
        "tta_tent",
        "buffer_realignment",
    ] = "der_pp"
    memory_capacity: int = Field(default=300, ge=0, le=2000)
    memory_selection: Literal[
        "reservoir",
        "class_balanced",
        "ring",
        "importance_weighted",
    ] = "class_balanced"
    num_tasks: int = Field(default=3, ge=1, le=5)
    num_steps: int = Field(default=48, ge=12, le=100)
    batch_size: int = Field(default=32, ge=16, le=64)
    shift_intensity: float = Field(default=1.6, ge=0.0, le=3.5)
    label_noise_rate: float = Field(default=0.0, ge=0.0, le=0.4)
    decision_frequency: int = Field(default=2, ge=1, le=10)
    max_total_flops: float | None = Field(default=None, ge=1.0e7, le=5.0e11)
    seed: int = Field(default=42, ge=0, le=100_000)


class ExperimentStatusResponse(BaseModel):
    job_id: str
    name: str
    status: Literal["queued", "running", "completed", "failed"]
    created_utc: str
    started_utc: str | None = None
    completed_utc: str | None = None
    elapsed_s: float = 0.0
    current_step: int = 0
    total_steps: int = 0
    progress_pct: float = 0.0
    config_summary: dict[str, Any] = Field(default_factory=dict)
    latest_telemetry: dict[str, Any] | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    device: str
    cuda_available: bool
    torch_version: str
    cpu_count: int | None
    archived_raw_runs: int
    active_jobs: int
    completed_jobs: int
    staged_datasets: list[str]
