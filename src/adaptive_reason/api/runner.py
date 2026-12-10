"""High-level programmatic API for running and comparing reproducible experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine, EngineRunResult
from adaptive_reason.utils.config import ExperimentConfig, load_config, save_config
from adaptive_reason.utils.logging_utils import StructuredLogger


def run_experiment(
    config: ExperimentConfig | str | Path,
    *,
    save_artifacts: bool | None = None,
) -> EngineRunResult:
    """Execute one configuration-driven experiment and optionally persist JSON/CSV artifacts."""
    cfg = load_config(config) if isinstance(config, (str, Path)) else config
    should_save = cfg.evaluation.save_artifacts if save_artifacts is None else save_artifacts

    run_dir: Path | None = None
    log_file: Path | None = None
    if should_save:
        run_dir = Path(cfg.evaluation.output_dir) / f"{cfg.name}_seed{cfg.seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = run_dir / "events.jsonl"
        save_config(cfg, run_dir / "config.yaml")

    logger = StructuredLogger(name=f"adaptive_reason.{cfg.name}", log_file=log_file)
    engine = AdaptiveLearningEngine(cfg, logger=logger)
    result = engine.run()

    if run_dir is not None:
        _persist_artifacts(result, run_dir)

    return result


def _persist_artifacts(result: EngineRunResult, run_dir: Path) -> None:
    summary_payload: dict[str, Any] = {
        "experiment_name": result.config.name,
        "seed": result.config.seed,
        "device": result.device_info.device_name,
        "evaluation": result.evaluation.to_dict(),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    decisions_payload = [
        {
            "step": d.step,
            "strategy": d.strategy_name,
            "controller_type": d.controller_type,
            "overrides": d.overrides,
            "justification": d.justification,
            "diagnostics": d.diagnostics,
        }
        for d in result.decisions
    ]
    (run_dir / "decisions.json").write_text(
        json.dumps(decisions_payload, indent=2, default=str), encoding="utf-8"
    )

    step_rows = [
        {
            "step": r.step,
            "regime_name": r.regime_name,
            "regime_type": r.regime_type,
            "prequential_accuracy": r.prequential_accuracy,
            "ece": r.ece,
            "brier_score": r.brier_score,
            "shift_ground_truth": r.shift_ground_truth,
            "shift_detected": r.shift_detected,
            "estimated_shift_type": r.estimated_shift_type,
            "selected_strategy": r.selected_strategy,
        }
        for r in result.step_records
    ]
    pd.DataFrame(step_rows).to_csv(run_dir / "step_metrics.csv", index=False)


def compare_experiments(
    configs: list[ExperimentConfig],
    *,
    save_artifacts: bool = False,
) -> pd.DataFrame:
    """Run multiple experiment configurations and return a comparative Pandas DataFrame."""
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        res = run_experiment(cfg, save_artifacts=save_artifacts)
        ev = res.evaluation
        rows.append(
            {
                "name": cfg.name,
                "seed": cfg.seed,
                "controller": cfg.controller.controller_type,
                "fixed_strategy": (
                    cfg.controller.fixed_strategy
                    if cfg.controller.controller_type in {"fixed", "periodic"}
                    else "adaptive"
                ),
                "anytime_acc": ev.anytime_average_accuracy,
                "final_retention_acc": ev.final_average_retention_accuracy,
                "forgetting": ev.forgetting_measure,
                "bwt": ev.backward_transfer,
                "fwt": ev.forward_transfer,
                "worst_regime_acc": ev.worst_regime_accuracy,
                "mean_ece": ev.mean_ece,
                "false_alarm_rate": ev.false_alarm_rate,
                "total_flops": ev.total_flops,
                "ctrl_overhead_ratio": ev.controller_overhead_ratio,
                "peak_memory_mb": ev.peak_memory_mb,
                "train_time_s": ev.total_train_time_s,
            }
        )
    return pd.DataFrame(rows)
