"""Core stream batch abstractions with strict learner/audit separation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

RegimeLabel = Literal[
    "stationary",
    "covariate_shift",
    "concept_drift",
    "class_incremental",
    "domain_incremental",
    "task_incremental",
    "recurring",
    "noisy",
]

ShiftGroundTruth = Literal["none", "covariate", "label", "concept", "mixed"]


@dataclass(frozen=True)
class LearnerBatch:
    """Data packet visible to continual learners, drift detectors, and controllers.

    Invariant:
        `task_id` MUST be `None` unless the experiment is explicitly configured as
        Task-Incremental Learning (`expose_task_id=True`). No ground-truth shift
        flags, future batches, or hidden regime identifiers ever exist on this object.
    """

    x: torch.Tensor
    y: torch.Tensor
    step: int
    task_id: int | None = None
    is_labeled: bool = True

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    def to(self, device: torch.device) -> "LearnerBatch":
        return LearnerBatch(
            x=self.x.to(device),
            y=self.y.to(device),
            step=self.step,
            task_id=self.task_id,
            is_labeled=self.is_labeled,
        )


@dataclass(frozen=True)
class StreamAuditMetadata:
    """Hidden ground-truth audit metadata reserved exclusively for EvaluationEngine.

    NEVER passed to continual learning strategies, shift detectors, or adaptive controllers.
    """

    step: int
    regime_name: str
    regime_type: RegimeLabel
    true_task_id: int
    true_domain_id: int
    true_concept_id: int
    active_classes: tuple[int, ...]
    shift_occurred: bool
    shift_type: ShiftGroundTruth
    shift_intensity: float
    label_noise_rate: float = 0.0
    input_noise_std: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamStep:
    """Container pairing the learner-visible batch with strictly isolated audit metadata."""

    learner_batch: LearnerBatch
    audit_meta: StreamAuditMetadata
