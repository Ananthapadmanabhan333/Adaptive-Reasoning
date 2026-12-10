"""Common training interface for modular continual learning strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from adaptive_reason.memory.buffer import ExperienceReplayBuffer
from adaptive_reason.models.backbones import BaseContinualModel
from adaptive_reason.streams.base import LearnerBatch
from adaptive_reason.utils.config import ContinualLearningConfig


@dataclass(frozen=True)
class UpdateReport:
    """Structured telemetry returned after executing one continual learning update step."""

    strategy_name: str
    loss: float
    num_gradient_steps: int
    samples_processed: int
    replay_samples_used: int
    estimated_flops: float
    extra: dict[str, Any] = field(default_factory=dict)


class BaseContinualStrategy(ABC):
    """Unified interface so every continual learning strategy is independently selectable and testable."""

    def __init__(self, name: str, config: ContinualLearningConfig) -> None:
        self.name = name
        self.config = config

    def _build_optimizer(
        self,
        params: list[nn.Parameter] | Any,
        lr_scale: float = 1.0,
    ) -> torch.optim.Optimizer:
        lr = self.config.learning_rate * max(0.05, lr_scale)
        if self.config.optimizer == "sgd":
            return torch.optim.SGD(params, lr=lr, weight_decay=self.config.weight_decay, momentum=0.0)
        return torch.optim.Adam(params, lr=lr, weight_decay=self.config.weight_decay)

    @abstractmethod
    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        """Execute a single continual learning update on `batch`."""

    def consolidate(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        device: torch.device,
    ) -> float:
        """Optional state consolidation hook (e.g., Fisher matrix or LwF teacher snapshot).

        Returns:
            Estimated FLOPs incurred during consolidation.
        """
        return 0.0

    def state_bytes(self) -> int:
        """Memory footprint in bytes of auxiliary strategy state (Fisher weights, old logits, etc.)."""
        return 0
