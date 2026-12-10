"""Base interfaces for causal adaptive strategy controllers.

Causality Guarantee:
    ControllerState contains ONLY information observable at or before decision time t:
    current shift detector report, prequential performance on already-arrived batches,
    current uncertainty estimate, retention accuracy on the internal episodic probe,
    current memory footprint, cumulative compute spent so far, and past controller
    decisions. Future test data, future shift timestamps, and StreamAuditMetadata are
    strictly inaccessible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from adaptive_reason.drift.composite import CompositeShiftReport


@dataclass(frozen=True)
class ControllerState:
    """Strictly causal decision-time state observed by the adaptive controller."""

    step: int
    shift_report: CompositeShiftReport
    recent_prequential_accuracy: float
    current_batch_accuracy: float | None
    predictive_entropy: float
    epistemic_uncertainty: float
    calibrated_confidence: float
    retention_probe_accuracy: float | None
    retention_drop: float
    memory_utilization: float
    memory_mb: float
    memory_samples: int
    cumulative_flops: float
    remaining_flops_ratio: float | None  # None if compute budget is uncapped
    recent_strategies: tuple[str, ...]
    steps_since_last_shift_action: int


@dataclass(frozen=True)
class ControllerDecision:
    """Logged decision output with explicit human-readable justification."""

    step: int
    strategy_name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    justification: str = ""
    controller_type: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)


class BaseAdaptiveController(ABC):
    """Abstract base controller that logs every decision and its causal justification."""

    def __init__(self, available_strategies: list[str], controller_type: str) -> None:
        if not available_strategies:
            raise ValueError("Controller requires at least one available strategy.")
        self.available_strategies = list(available_strategies)
        self.controller_type = controller_type
        self.decision_history: list[ControllerDecision] = []

    def _choose_fallback(self, preferred: list[str]) -> str:
        for candidate in preferred:
            if candidate in self.available_strategies:
                return candidate
        return self.available_strategies[0]

    def _record(self, decision: ControllerDecision) -> ControllerDecision:
        self.decision_history.append(decision)
        return decision

    @abstractmethod
    def select(self, state: ControllerState) -> ControllerDecision:
        """Select an adaptation strategy and optional hyperparameter overrides for step t."""

    def observe_outcome(self, reward: float, decision: ControllerDecision) -> None:
        """Optional causal feedback hook called AFTER step t completes (used by bandit controllers)."""
        return None
