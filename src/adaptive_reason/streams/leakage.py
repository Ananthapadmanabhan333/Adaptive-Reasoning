"""Runtime task-information and future-data leakage firewall."""

from __future__ import annotations

from adaptive_reason.streams.base import LearnerBatch, StreamStep


class TaskLeakageError(RuntimeError):
    """Raised when hidden task labels or audit metadata would leak into a task-free learner."""


def sanitize_batch_for_learner(
    step_packet: StreamStep,
    *,
    allow_task_id: bool,
) -> LearnerBatch:
    """Extract a strictly leak-free LearnerBatch from a StreamStep.

    Args:
        step_packet: Full stream step containing both learner data and private audit metadata.
        allow_task_id: True ONLY in explicit Task-Incremental Learning (Task-IL).

    Returns:
        LearnerBatch stripped of all hidden audit fields and task IDs when disallowed.

    Raises:
        TaskLeakageError: If a task-free scenario attempts to pass a non-null task_id.
    """
    batch = step_packet.learner_batch
    if not allow_task_id and batch.task_id is not None:
        raise TaskLeakageError(
            f"Task ID leakage detected at step {batch.step}: task_id={batch.task_id} "
            "was attached in a task-free / boundary-uninformed scenario."
        )

    return LearnerBatch(
        x=batch.x,
        y=batch.y,
        step=batch.step,
        task_id=batch.task_id if allow_task_id else None,
        is_labeled=batch.is_labeled,
    )


def assert_no_audit_leakage(obj: object) -> None:
    """Verify an object handed to a learner or controller carries no StreamAuditMetadata."""
    if hasattr(obj, "audit_meta") or hasattr(obj, "shift_occurred") or hasattr(obj, "true_task_id"):
        raise TaskLeakageError(
            f"Leakage violation: object of type {type(obj).__name__} exposes hidden audit attributes."
        )
