"""Base abstractions for configurable distribution-shift and concept-drift detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

ShiftCategory = Literal["none", "covariate", "label", "concept", "mixed", "unknown"]


@dataclass(frozen=True)
class ShiftSignal:
    """Structured output of a distribution-shift detector at a single stream step.

    Explicitly exposes detection status, statistical confidence (0..1), step timestamp,
    normalized severity estimate, hypothesized shift category, and raw diagnostics.
    """

    detector_name: str
    detected: bool
    confidence: float
    timestamp: int
    severity: float
    estimated_shift_type: ShiftCategory
    details: dict[str, Any] = field(default_factory=dict)


class BaseShiftDetector(ABC):
    """Abstract base class for streaming shift detectors with full detection history."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.history: list[ShiftSignal] = []

    def _record(self, signal: ShiftSignal) -> ShiftSignal:
        self.history.append(signal)
        return signal

    @abstractmethod
    def reset(self) -> None:
        """Reset internal reference windows and detector state."""

    def detected_timestamps(self) -> list[int]:
        return [s.timestamp for s in self.history if s.detected]
