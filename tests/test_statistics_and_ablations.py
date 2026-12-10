"""Unit tests for statistical validation utilities and ablation flags."""

from __future__ import annotations

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine
from adaptive_reason.evaluation.statistics import (
    holm_bonferroni_adjust,
    paired_comparison,
    summarize_seeds,
)
from adaptive_reason.utils.config import (
    ControllerConfig,
    EvaluationConfig,
    ExperimentConfig,
    MemoryConfig,
    ModelConfig,
    StreamConfig,
)


def test_statistical_summary_and_paired_tests() -> None:
    a = [0.85, 0.87, 0.86, 0.88, 0.84]
    b = [0.71, 0.70, 0.72, 0.73, 0.69]
    s = summarize_seeds(a)
    assert s.n == 5
    assert abs(s.mean - 0.86) < 1e-6
    assert s.ci95_low < s.mean < s.ci95_high

    res = paired_comparison(a, b)
    assert res.n == 5
    assert res.mean_diff > 0.14
    assert res.ttest_p < 0.01
    assert res.cohens_dz > 1.0

    adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
    assert abs(adj[0] - 0.03) < 1e-9
    assert abs(adj[1] - 0.08) < 1e-9
    assert abs(adj[2] - 0.20) < 1e-9


def test_ablation_flags_and_decision_frequency() -> None:
    cfg = ExperimentConfig(
        name="ablation_smoke",
        seed=11,
        device="cpu",
        stream=StreamConfig(
            dataset="synthetic_gaussian",
            scenario="abrupt",
            input_dim=8,
            num_classes=4,
            batch_size=16,
            num_steps=16,
            shift_frequency=8,
            eval_samples_per_regime=32,
        ),
        model=ModelConfig(architecture="mlp", hidden_dims=[32, 16]),
        memory=MemoryConfig(capacity=64, probe_size=16),
        controller=ControllerConfig(
            controller_type="rule_based",
            decision_frequency=4,
            disable_shift_detection=True,
            disable_uncertainty=True,
            disable_regularization=True,
        ),
        evaluation=EvaluationConfig(eval_every_n_steps=4, save_artifacts=False),
    )
    res = AdaptiveLearningEngine(cfg).run()
    assert res.evaluation.number_of_model_updates >= 0
    assert all(not r.detected for r in res.shift_history)


def test_fixed_baseline_incurs_zero_controller_overhead() -> None:
    cfg = ExperimentConfig(
        name="fixed_zero_ctrl_flops",
        seed=11,
        device="cpu",
        stream=StreamConfig(
            dataset="synthetic_gaussian",
            scenario="stationary",
            input_dim=8,
            num_classes=4,
            batch_size=16,
            num_steps=12,
            eval_samples_per_regime=32,
        ),
        model=ModelConfig(architecture="mlp", hidden_dims=[32, 16]),
        memory=MemoryConfig(capacity=64, probe_size=16),
        controller=ControllerConfig(controller_type="fixed", fixed_strategy="experience_replay"),
        evaluation=EvaluationConfig(eval_every_n_steps=4, save_artifacts=False),
    )
    res = AdaptiveLearningEngine(cfg).run()
    assert res.resources.total_controller_flops == 0.0
    assert res.evaluation.controller_overhead_ratio == 0.0

