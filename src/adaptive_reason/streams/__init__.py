"""Data stream engine exports."""

from adaptive_reason.streams.base import (
    LearnerBatch,
    RegimeLabel,
    ShiftGroundTruth,
    StreamAuditMetadata,
    StreamStep,
)
from adaptive_reason.streams.generator import DataStreamEngine, EvaluationProbe
from adaptive_reason.streams.leakage import (
    TaskLeakageError,
    assert_no_audit_leakage,
    sanitize_batch_for_learner,
)

__all__ = [
    "DataStreamEngine",
    "EvaluationProbe",
    "LearnerBatch",
    "RegimeLabel",
    "ShiftGroundTruth",
    "StreamAuditMetadata",
    "StreamStep",
    "TaskLeakageError",
    "assert_no_audit_leakage",
    "sanitize_batch_for_learner",
]
