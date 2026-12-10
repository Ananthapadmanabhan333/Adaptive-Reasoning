"""Unit tests for DataStreamEngine, synthetic/SEA generators, and task-leakage firewall."""

from __future__ import annotations

import pytest
import torch

from adaptive_reason.streams.base import LearnerBatch, StreamAuditMetadata, StreamStep
from adaptive_reason.streams.generator import DataStreamEngine
from adaptive_reason.streams.leakage import (
    TaskLeakageError,
    assert_no_audit_leakage,
    sanitize_batch_for_learner,
)
from adaptive_reason.utils.config import StreamConfig, StreamPhaseConfig


@pytest.mark.parametrize(
    "scenario",
    ["stationary", "abrupt", "gradual", "recurring", "class_il", "domain_il", "task_il"],
)
def test_all_stream_scenarios_generate_valid_batches(scenario: str) -> None:
    cfg = StreamConfig(
        dataset="synthetic_gaussian",
        scenario=scenario,  # type: ignore[arg-type]
        input_dim=8,
        num_classes=6,
        num_tasks=3,
        batch_size=16,
        num_steps=18,
        shift_frequency=6,
        gradual_window=4,
    )
    engine = DataStreamEngine(cfg, seed=123)
    steps = list(engine)
    assert len(steps) == 18
    assert len(engine.evaluation_probes) >= 1

    for packet in steps:
        assert packet.learner_batch.x.shape == (16, 8)
        assert packet.learner_batch.y.shape == (16,)
        if scenario == "task_il":
            assert packet.learner_batch.task_id is not None
        else:
            assert packet.learner_batch.task_id is None


def test_task_leakage_firewall_blocks_leaked_task_id() -> None:
    leaked_batch = LearnerBatch(
        x=torch.zeros(4, 8),
        y=torch.zeros(4, dtype=torch.long),
        step=0,
        task_id=2,
    )
    audit = StreamAuditMetadata(
        step=0,
        regime_name="r0",
        regime_type="class_incremental",
        true_task_id=2,
        true_domain_id=0,
        true_concept_id=0,
        active_classes=(0, 1),
        shift_occurred=False,
        shift_type="none",
        shift_intensity=0.0,
    )
    packet = StreamStep(learner_batch=leaked_batch, audit_meta=audit)

    with pytest.raises(TaskLeakageError):
        sanitize_batch_for_learner(packet, allow_task_id=False)

    # Explicitly permitted in Task-IL mode
    allowed = sanitize_batch_for_learner(packet, allow_task_id=True)
    assert allowed.task_id == 2
    assert_no_audit_leakage(allowed)

    with pytest.raises(TaskLeakageError):
        assert_no_audit_leakage(packet)


def test_composite_stream_and_determinism() -> None:
    cfg = StreamConfig(
        dataset="synthetic_gaussian",
        scenario="composite",
        input_dim=8,
        num_classes=4,
        batch_size=12,
        phases=[
            StreamPhaseConfig(name="p0", regime_type="stationary", num_steps=4, domain_id=0, concept_id=0),
            StreamPhaseConfig(name="p1", regime_type="covariate_shift", num_steps=4, domain_id=1, concept_id=0, shift_intensity=1.5),
            StreamPhaseConfig(name="p2", regime_type="concept_drift", num_steps=4, domain_id=1, concept_id=1, shift_intensity=1.5),
        ],
    )
    e1 = DataStreamEngine(cfg, seed=7)
    e2 = DataStreamEngine(cfg, seed=7)
    s1 = list(e1)
    s2 = list(e2)

    assert len(s1) == 12
    assert s1[4].audit_meta.shift_occurred and s1[4].audit_meta.shift_type == "covariate"
    assert s1[8].audit_meta.shift_occurred and s1[8].audit_meta.shift_type == "concept"
    for a, b in zip(s1, s2):
        assert torch.allclose(a.learner_batch.x, b.learner_batch.x)
        assert torch.equal(a.learner_batch.y, b.learner_batch.y)


def test_sea_and_rotating_hyperplane_streams() -> None:
    sea_cfg = StreamConfig(dataset="sea", scenario="abrupt", batch_size=16, num_steps=12, shift_frequency=6)
    sea_steps = list(DataStreamEngine(sea_cfg, seed=11))
    assert sea_steps[0].learner_batch.x.shape == (16, 3)
    assert set(sea_steps[0].learner_batch.y.tolist()).issubset({0, 1})

    hyp_cfg = StreamConfig(
        dataset="rotating_hyperplane",
        scenario="gradual",
        input_dim=6,
        batch_size=16,
        num_steps=12,
        shift_frequency=6,
    )
    hyp_steps = list(DataStreamEngine(hyp_cfg, seed=11))
    assert hyp_steps[0].learner_batch.x.shape == (16, 6)
