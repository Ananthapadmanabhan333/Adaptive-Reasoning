"""Reusable multi-seed experimental laboratory runner separating raw & processed outputs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine, EngineRunResult
from adaptive_reason.evaluation.statistics import (
    holm_bonferroni_adjust,
    paired_comparison,
    summarize_seeds,
)
from adaptive_reason.utils.config import ExperimentConfig, save_config


def record_environment(output_path: Path) -> dict[str, Any]:
    """Capture exact hardware, Python, and package metadata for reproducibility."""
    import importlib.metadata as md

    pkgs = [
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "river",
        "pydantic",
        "PyYAML",
        "matplotlib",
        "pytest",
    ]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = md.version(p)
        except Exception:
            versions[p] = "not_installed"

    info = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": versions,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def run_single_seed_raw(
    config: ExperimentConfig,
    raw_dir: Path,
    suite_name: str,
    benchmark_name: str,
    method_label: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute one seed and store raw per-seed JSON summary & step-level learning curve."""
    run_id = f"{benchmark_name}__{method_label}__seed{config.seed}"
    run_dir = raw_dir / suite_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")

    result: EngineRunResult = AdaptiveLearningEngine(config).run()
    ev = result.evaluation

    raw_summary: dict[str, Any] = {
        "suite": suite_name,
        "benchmark": benchmark_name,
        "method": method_label,
        "seed": config.seed,
        "controller_type": config.controller.controller_type,
        "memory_capacity": config.memory.capacity,
        "max_total_flops": config.budget.max_total_flops,
        "decision_frequency": config.controller.decision_frequency,
        **ev.to_dict(),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(raw_summary, indent=2, default=str), encoding="utf-8"
    )

    step_rows = []
    for r in result.step_records:
        row: dict[str, Any] = {
            "suite": suite_name,
            "benchmark": benchmark_name,
            "method": method_label,
            "seed": config.seed,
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
            "num_gradient_steps": r.num_gradient_steps,
        }
        if r.probe_accuracies:
            row["mean_probe_accuracy"] = float(np.mean(list(r.probe_accuracies.values())))
            # Also store earliest probe accuracy to plot forgetting trajectory directly
            first_key = sorted(r.probe_accuracies.keys())[0]
            row["first_task_probe_accuracy"] = float(r.probe_accuracies[first_key])
        else:
            row["mean_probe_accuracy"] = np.nan
            row["first_task_probe_accuracy"] = np.nan
        step_rows.append(row)

    step_df = pd.DataFrame(step_rows)
    step_df.to_csv(run_dir / "steps.csv", index=False)

    decisions_rows = [
        {
            "step": d.step,
            "strategy": d.strategy_name,
            "justification": d.justification,
        }
        for d in result.decisions
    ]
    (run_dir / "decisions.json").write_text(json.dumps(decisions_rows, indent=2), encoding="utf-8")
    return raw_summary, step_df


def aggregate_seed_summaries(
    raw_df: pd.DataFrame,
    group_cols: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    """Aggregate raw multi-seed results into mean, std, 95% CI, median, and IQR."""
    rows: list[dict[str, Any]] = []
    for keys, grp in raw_df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(grp))
        for m in metrics:
            vals = grp[m].dropna().tolist() if m in grp.columns else []
            s = summarize_seeds(vals)
            row[f"{m}_mean"] = s.mean
            row[f"{m}_std"] = s.std
            row[f"{m}_ci95"] = s.ci95_halfwidth
            row[f"{m}_median"] = s.median
        rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_significance_table(
    raw_df: pd.DataFrame,
    *,
    group_col: str,
    reference_method: str,
    metrics: list[str],
) -> pd.DataFrame:
    """Compare reference_method against every other method per group using paired tests + Holm-Bonferroni."""
    rows: list[dict[str, Any]] = []
    for grp_val, grp in raw_df.groupby(group_col, sort=False):
        ref_df = grp[grp["method"] == reference_method].sort_values("seed")
        if ref_df.empty:
            continue
        other_methods = [m for m in grp["method"].unique() if m != reference_method]
        for metric in metrics:
            p_vals_t: list[float] = []
            p_vals_w: list[float] = []
            temp_rows: list[dict[str, Any]] = []
            for other in other_methods:
                oth_df = grp[grp["method"] == other].sort_values("seed")
                merged = pd.merge(
                    ref_df[["seed", metric]],
                    oth_df[["seed", metric]],
                    on="seed",
                    suffixes=("_ref", "_oth"),
                )
                if len(merged) < 2:
                    continue
                res = paired_comparison(
                    merged[f"{metric}_ref"].tolist(),
                    merged[f"{metric}_oth"].tolist(),
                )
                p_vals_t.append(res.ttest_p)
                p_vals_w.append(res.wilcoxon_p)
                temp_rows.append(
                    {
                        group_col: grp_val,
                        "metric": metric,
                        "reference": reference_method,
                        "comparator": other,
                        "n_seeds": res.n,
                        "ref_mean": res.mean_a,
                        "comp_mean": res.mean_b,
                        "diff_mean": res.mean_diff,
                        "ttest_p": res.ttest_p,
                        "wilcoxon_p": res.wilcoxon_p,
                        "cohens_dz": res.cohens_dz,
                        "hedges_g": res.hedges_g,
                    }
                )
            adj_t = holm_bonferroni_adjust(p_vals_t)
            adj_w = holm_bonferroni_adjust(p_vals_w)
            for row, at, aw in zip(temp_rows, adj_t, adj_w):
                row["ttest_p_holm"] = at
                row["wilcoxon_p_holm"] = aw
                row["sig_ttest_05"] = bool(at < 0.05)
                row["sig_wilcoxon_05"] = bool(aw < 0.05)
                rows.append(row)
    return pd.DataFrame(rows)
