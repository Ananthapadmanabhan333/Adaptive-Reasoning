"""End-to-end integration tests for AdaptiveLearningEngine, EvaluationEngine, and API runner."""

from __future__ import annotations

from pathlib import Path

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine
from adaptive_reason.api.runner import compare_experiments, run_experiment
from adaptive_reason.utils.config import (
    BudgetConfig,
    ContinualLearningConfig,
    ControllerConfig,
    EvaluationConfig,
    ExperimentConfig,
    MemoryConfig,
    ModelConfig,
    StreamConfig,
    load_config,
)


def _fast_config(name: str = "test_run", controller_type: str = "rule_based") -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        seed=42,
        deterministic=True,
        device="cpu",
        stream=StreamConfig(
            dataset="synthetic_gaussian",
            scenario="abrupt",
            input_dim=10,
            num_classes=4,
            batch_size=24,
            num_steps=24,
            shift_intensity=1.6,
            shift_frequency=8,
            eval_samples_per_regime=64,
        ),
        model=ModelConfig(architecture="mlp", hidden_dims=[64, 32], dropout=0.1, norm_type="batch"),
        memory=MemoryConfig(capacity=160, selection_strategy="class_balanced", store_logits=True, probe_size=32),
        continual_learning=ContinualLearningConfig(learning_rate=0.005, epochs_per_batch=2, replay_batch_size=24),
        controller=ControllerConfig(controller_type=controller_type),  # type: ignore[arg-type]
        evaluation=EvaluationConfig(eval_every_n_steps=2, save_artifacts=False),
    )


def test_engine_end_to_end_reproducibility_and_metrics() -> None:
    cfg1 = _fast_config("repro_a", controller_type="rule_based")
    cfg2 = _fast_config("repro_b", controller_type="rule_based")

    res1 = AdaptiveLearningEngine(cfg1).run()
    res2 = AdaptiveLearningEngine(cfg2).run()

    ev1 = res1.evaluation
    ev2 = res2.evaluation

    # Exact reproducibility under identical seed
    assert abs(ev1.anytime_average_accuracy - ev2.anytime_average_accuracy) < 1e-6
    assert abs(ev1.final_average_retention_accuracy - ev2.final_average_retention_accuracy) < 1e-6
    assert [d.strategy_name for d in res1.decisions] == [d.strategy_name for d in res2.decisions]

    # Metric sanity checks
    assert 0.0 <= ev1.anytime_average_accuracy <= 1.0
    assert 0.0 <= ev1.forgetting_measure <= 1.0
    assert -1.0 <= ev1.backward_transfer <= 1.0
    assert 0.0 <= ev1.mean_ece <= 1.0
    assert ev1.total_flops > 0.0
    assert ev1.peak_memory_mb > 0.0
    assert ev1.mean_inference_latency_ms >= 0.0
    assert len(res1.decisions) == 24
    assert len(res1.shift_history) == 24


def test_compute_budget_enforces_noop_deferral() -> None:
    cfg = _fast_config("tight_budget", controller_type="rule_based")
    cfg.budget = BudgetConfig(max_total_flops=4.0e6, charge_controller_flops=True)
    res = AdaptiveLearningEngine(cfg).run()
    assert res.evaluation.strategy_counts.get("noop", 0) >= 1


def test_yaml_config_and_artifact_persistence(tmp_path: Path) -> None:
    cfg = load_config("configs/composite_multiregime.yaml")
    # Keep unit test fast while exercising the real YAML schema & artifact writer
    for phase in cfg.stream.phases:
        phase.num_steps = 4
    cfg.evaluation.output_dir = str(tmp_path)
    cfg.evaluation.save_artifacts = True

    res = run_experiment(cfg, save_artifacts=True)
    run_dir = tmp_path / f"{cfg.name}_seed{cfg.seed}"
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "decisions.json").exists()
    assert (run_dir / "step_metrics.csv").exists()
    assert (run_dir / "events.jsonl").exists()
    assert res.evaluation.anytime_average_accuracy > 0.0


def test_compare_experiments_dataframe() -> None:
    cfg_fixed = _fast_config("cmp_er", controller_type="fixed")
    cfg_fixed.controller.fixed_strategy = "experience_replay"
    cfg_adapt = _fast_config("cmp_dt", controller_type="rule_based")
    cfg_bandit = _fast_config("cmp_bandit", controller_type="bandit")

    df = compare_experiments([cfg_fixed, cfg_adapt, cfg_bandit], save_artifacts=False)
    assert len(df) == 3
    for col in [
        "anytime_acc",
        "final_retention_acc",
        "forgetting",
        "bwt",
        "mean_ece",
        "total_flops",
        "ctrl_overhead_ratio",
    ]:
        assert col in df.columns
