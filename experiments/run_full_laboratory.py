"""Master reproducible experimental laboratory executing all Prompt 03 suites.

Executes (across multiple independent random seeds, saving raw & processed outputs separately):
1. Suite A — Benchmarks:
   - Rotated MNIST (Domain-IL)
   - Permuted MNIST (Domain-IL)
   - Split CIFAR-100 (Class-IL)
   - SEA Concepts (Abrupt Real Concept Drift)
   - Rotating Hyperplane (Gradual Real Concept Drift)
   - Composite Multi-Regime Synthetic Stream
2. Suite B — 8 Controlled Experimental Conditions:
   - No distribution shift (Stationary)
   - Abrupt distribution shift
   - Gradual distribution shift
   - Recurring distribution shift
   - Multiple sequential tasks (Class-IL)
   - Limited memory (M = 60)
   - Limited computation (strict FLOP cap)
   - Noisy incoming data (25% symmetric label noise)
3. Suite C — Resource Sensitivity Sweeps:
   - Memory sweep: M in {0, 50, 150, 400, 1000}
   - Compute budget sweep: C_total in {0.35x, 0.65x, 1.0x, 1.5x}
4. Suite D — Controlled Leave-One-Out Ablations & Controller Decision Frequency:
   - Full ADAPTIVE-REASON (DT)
   - w/o Shift Detection
   - w/o Adaptive Controller (Fixed DER++)
   - w/o Replay Memory (M = 0)
   - w/o Regularization (alpha = lambda = 0)
   - w/o Uncertainty Estimation
   - Constrained Memory (M = 60)
   - Controller Decision Frequency sweep: k in {1, 2, 5, 10}
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import pandas as pd

from experiments.lab_runner import (
    aggregate_seed_summaries,
    compute_paired_significance_table,
    record_environment,
    run_single_seed_raw,
)
from experiments.plotting import generate_all_figures
from adaptive_reason.utils.config import (
    BudgetConfig,
    ContinualLearningConfig,
    ControllerConfig,
    EvaluationConfig,
    ExperimentConfig,
    MemoryConfig,
    ModelConfig,
    StreamConfig,
    UncertaintyConfig,
    load_config,
)

CORE_METRICS = [
    "anytime_average_accuracy",
    "final_average_retention_accuracy",
    "previous_task_retention",
    "forgetting_measure",
    "backward_transfer",
    "forward_transfer",
    "worst_regime_accuracy",
    "mean_detection_delay",
    "mean_adaptation_delay",
    "mean_recovery_time",
    "mean_pre_shift_accuracy",
    "mean_post_shift_accuracy",
    "false_alarm_rate",
    "mean_ece",
    "total_train_time_s",
    "mean_inference_latency_ms",
    "total_flops",
    "controller_overhead_ratio",
    "peak_memory_mb",
    "number_of_model_updates",
]

METHOD_SPECS: list[tuple[str, str, str]] = [
    ("naive_finetune", "fixed", "naive_finetune"),
    ("ewc", "fixed", "ewc"),
    ("lwf", "fixed", "lwf"),
    ("experience_replay", "fixed", "experience_replay"),
    ("der_pp", "fixed", "der_pp"),
    ("agem", "fixed", "agem"),
    ("periodic_er", "periodic", "experience_replay"),
    ("adaptive_dt", "rule_based", "der_pp"),
    ("adaptive_bandit", "bandit", "der_pp"),
]


def _apply_method(base: ExperimentConfig, method_label: str, ctrl_type: str, fixed_strat: str, seed: int) -> ExperimentConfig:
    cfg = base.model_copy(deep=True)
    cfg.seed = seed
    cfg.name = f"{base.name}__{method_label}"
    cfg.controller.controller_type = ctrl_type  # type: ignore[assignment]
    cfg.controller.fixed_strategy = fixed_strat
    return cfg


def _build_condition_base(condition_name: str) -> ExperimentConfig:
    """Construct controlled single-condition experiment isolating one variable at a time."""
    common_model = ModelConfig(architecture="mlp", input_dim=16, hidden_dims=[128, 64], num_classes=6, dropout=0.1, norm_type="batch")
    common_mem = MemoryConfig(capacity=300, selection_strategy="class_balanced", store_logits=True, probe_size=36)
    common_unc = UncertaintyConfig(method="mc_dropout", mc_passes=3, mc_every_n_steps=4, probe_every_n_steps=4, enable_temperature_scaling=True)
    common_cl = ContinualLearningConfig(optimizer="adam", learning_rate=0.004, epochs_per_batch=2, replay_batch_size=32, ewc_lambda=25.0, der_alpha=0.5, der_beta=0.5)
    common_ctrl = ControllerConfig(controller_type="rule_based", decision_frequency=2, periodic_interval=4)
    common_eval = EvaluationConfig(eval_every_n_steps=3, recovery_tolerance=0.05, save_artifacts=False)
    common_budget = BudgetConfig(charge_controller_flops=True)

    if condition_name == "no_shift_stationary":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="stationary", input_dim=16, num_classes=6, batch_size=32, num_steps=45, eval_samples_per_regime=160)
    elif condition_name == "abrupt_shift":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="abrupt", input_dim=16, num_classes=6, batch_size=32, num_steps=48, shift_frequency=16, shift_intensity=1.8, eval_samples_per_regime=160)
    elif condition_name == "gradual_shift":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="gradual", input_dim=16, num_classes=6, batch_size=32, num_steps=48, shift_frequency=16, gradual_window=10, shift_intensity=1.8, eval_samples_per_regime=160)
    elif condition_name == "recurring_shift":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="recurring", input_dim=16, num_classes=6, batch_size=32, num_steps=60, shift_frequency=12, shift_intensity=1.8, eval_samples_per_regime=160)
    elif condition_name == "sequential_class_il":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="class_il", input_dim=16, num_classes=6, num_tasks=3, batch_size=32, num_steps=45, eval_samples_per_regime=160)
    elif condition_name == "limited_memory":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="class_il", input_dim=16, num_classes=6, num_tasks=3, batch_size=32, num_steps=45, eval_samples_per_regime=160)
        common_mem = MemoryConfig(capacity=60, selection_strategy="class_balanced", store_logits=True, probe_size=24)
    elif condition_name == "limited_compute":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="abrupt", input_dim=16, num_classes=6, batch_size=32, num_steps=48, shift_frequency=16, shift_intensity=1.8, eval_samples_per_regime=160)
        # ~55% of full unbudgeted DER++ compute (~320M FLOPs on this 16->128->64->6 MLP)
        common_budget = BudgetConfig(max_total_flops=1.6e8, charge_controller_flops=True)
    elif condition_name == "noisy_data":
        stream = StreamConfig(dataset="synthetic_gaussian", scenario="abrupt", input_dim=16, num_classes=6, batch_size=32, num_steps=48, shift_frequency=16, shift_intensity=1.6, label_noise_rate=0.25, input_noise_std=0.25, eval_samples_per_regime=160)
    else:
        raise ValueError(f"Unknown condition: {condition_name}")

    return ExperimentConfig(
        name=f"cond_{condition_name}",
        seed=11,
        deterministic=True,
        device="auto",
        stream=stream,
        model=common_model,
        memory=common_mem,
        uncertainty=common_unc,
        continual_learning=common_cl,
        budget=common_budget,
        controller=common_ctrl,
        evaluation=common_eval,
    )


def run_suite_benchmarks(seeds: list[int], raw_dir: Path, proc_dir: Path) -> pd.DataFrame:
    print("\n=== SUITE A: Core Benchmarks (Multi-Seed) ===", flush=True)
    config_files = [
        ("rotated_mnist", Path("experiments/configs/rotated_mnist.yaml"), seeds),
        ("permuted_mnist", Path("experiments/configs/permuted_mnist.yaml"), seeds),
        ("split_cifar100", Path("experiments/configs/split_cifar100.yaml"), seeds[:3]),
        ("sea_concepts", Path("experiments/configs/sea_concepts.yaml"), seeds),
        ("rotating_hyperplane", Path("experiments/configs/rotating_hyperplane.yaml"), seeds),
        ("composite_multiregime", Path("experiments/configs/composite_multiregime.yaml"), seeds),
    ]

    # Use core subset of methods on Split CIFAR-100 to stay tractable on CPU while keeping all major baselines.
    cifar_methods = {"naive_finetune", "ewc", "experience_replay", "der_pp", "periodic_er", "adaptive_dt"}

    records: list[dict[str, Any]] = []
    for bench_name, cfg_path, bench_seeds in config_files:
        base_cfg = load_config(cfg_path)
        t0 = time.perf_counter()
        active_methods = [
            m for m in METHOD_SPECS if (bench_name != "split_cifar100" or m[0] in cifar_methods)
        ]
        print(f"Running benchmark '{bench_name}' ({len(active_methods)} methods x {len(bench_seeds)} seeds)...", flush=True)
        for method_label, ctrl_type, fixed_strat in active_methods:
            for seed in bench_seeds:
                cfg = _apply_method(base_cfg, method_label, ctrl_type, fixed_strat, seed)
                summary, _ = run_single_seed_raw(cfg, raw_dir, "benchmarks", bench_name, method_label)
                records.append(summary)
        print(f"  -> Done '{bench_name}' in {time.perf_counter() - t0:.1f}s", flush=True)

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(proc_dir / "benchmarks_raw.csv", index=False)

    agg_df = aggregate_seed_summaries(raw_df, ["benchmark", "method"], CORE_METRICS)
    agg_df.to_csv(proc_dir / "benchmarks_summary.csv", index=False)

    sig_df = compute_paired_significance_table(
        raw_df,
        group_col="benchmark",
        reference_method="adaptive_dt",
        metrics=["anytime_average_accuracy", "final_average_retention_accuracy", "forgetting_measure", "total_flops"],
    )
    sig_df.to_csv(proc_dir / "benchmarks_significance.csv", index=False)
    return agg_df


def run_suite_conditions(seeds: list[int], raw_dir: Path, proc_dir: Path) -> pd.DataFrame:
    print("\n=== SUITE B: 8 Controlled Experimental Conditions (5 Seeds) ===", flush=True)
    conditions = [
        "no_shift_stationary",
        "abrupt_shift",
        "gradual_shift",
        "recurring_shift",
        "sequential_class_il",
        "limited_memory",
        "limited_compute",
        "noisy_data",
    ]
    records: list[dict[str, Any]] = []
    for cond_name in conditions:
        base_cfg = _build_condition_base(cond_name)
        t0 = time.perf_counter()
        for method_label, ctrl_type, fixed_strat in METHOD_SPECS:
            for seed in seeds:
                cfg = _apply_method(base_cfg, method_label, ctrl_type, fixed_strat, seed)
                summary, _ = run_single_seed_raw(cfg, raw_dir, "conditions", cond_name, method_label)
                summary["condition"] = cond_name
                records.append(summary)
        print(f"  -> Condition '{cond_name}' done in {time.perf_counter() - t0:.1f}s", flush=True)

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(proc_dir / "conditions_raw.csv", index=False)

    agg_df = aggregate_seed_summaries(raw_df, ["condition", "method"], CORE_METRICS)
    agg_df.to_csv(proc_dir / "conditions_summary.csv", index=False)

    sig_df = compute_paired_significance_table(
        raw_df,
        group_col="condition",
        reference_method="adaptive_dt",
        metrics=["anytime_average_accuracy", "final_average_retention_accuracy", "forgetting_measure", "total_flops"],
    )
    sig_df.to_csv(proc_dir / "conditions_significance.csv", index=False)
    return agg_df


def run_suite_resource_sweeps(seeds: list[int], raw_dir: Path, proc_dir: Path) -> None:
    print("\n=== SUITE C: Memory & Compute Sweeps (5 Seeds) ===", flush=True)
    base_comp = load_config("experiments/configs/composite_multiregime.yaml")
    sweep_methods = [
        ("ewc", "fixed", "ewc"),
        ("experience_replay", "fixed", "experience_replay"),
        ("der_pp", "fixed", "der_pp"),
        ("adaptive_dt", "rule_based", "der_pp"),
    ]

    # 1. Memory capacity sweep
    mem_records: list[dict[str, Any]] = []
    for cap in [0, 50, 150, 400, 1000]:
        for method_label, ctrl_type, fixed_strat in sweep_methods:
            for seed in seeds:
                cfg = _apply_method(base_comp, method_label, ctrl_type, fixed_strat, seed)
                cfg.memory.capacity = cap
                cfg.memory.probe_size = min(40, cap) if cap > 0 else 0
                summary, _ = run_single_seed_raw(cfg, raw_dir, "memory_sweep", f"cap_{cap}", method_label)
                mem_records.append(summary)
    mem_raw = pd.DataFrame(mem_records)
    mem_raw.to_csv(proc_dir / "memory_sweep_raw.csv", index=False)
    mem_agg = aggregate_seed_summaries(mem_raw, ["memory_capacity", "method"], CORE_METRICS)
    mem_agg.to_csv(proc_dir / "memory_sweep_summary.csv", index=False)

    # 2. Compute FLOP budget sweep
    comp_records: list[dict[str, Any]] = []
    for budget_label, max_flops in [
        ("budget_120M", 1.2e8),
        ("budget_220M", 2.2e8),
        ("budget_360M", 3.6e8),
        ("budget_600M", 6.0e8),
    ]:
        for method_label, ctrl_type, fixed_strat in sweep_methods:
            for seed in seeds:
                cfg = _apply_method(base_comp, method_label, ctrl_type, fixed_strat, seed)
                cfg.budget.max_total_flops = max_flops
                summary, _ = run_single_seed_raw(cfg, raw_dir, "compute_sweep", budget_label, method_label)
                summary["budget_label"] = budget_label
                comp_records.append(summary)
    comp_raw = pd.DataFrame(comp_records)
    comp_raw.to_csv(proc_dir / "compute_sweep_raw.csv", index=False)
    comp_agg = aggregate_seed_summaries(comp_raw, ["budget_label", "max_total_flops", "method"], CORE_METRICS)
    comp_agg.to_csv(proc_dir / "compute_sweep_summary.csv", index=False)
    print("  -> Memory & Compute sweeps complete.", flush=True)


def run_suite_ablations(seeds: list[int], raw_dir: Path, proc_dir: Path) -> None:
    print("\n=== SUITE D: Controlled Ablations & Controller Decision Frequency (5 Seeds) ===", flush=True)
    base_comp = load_config("experiments/configs/composite_multiregime.yaml")

    ablation_variants: list[tuple[str, Any]] = [
        ("full_adaptive_dt", lambda c: None),
        ("wo_shift_detection", lambda c: setattr(c.controller, "disable_shift_detection", True)),
        ("wo_adaptive_controller_fixed_der", lambda c: (setattr(c.controller, "controller_type", "fixed"), setattr(c.controller, "fixed_strategy", "der_pp"))),
        ("wo_replay_memory", lambda c: (setattr(c.memory, "capacity", 0), setattr(c.memory, "probe_size", 0))),
        ("wo_regularization", lambda c: setattr(c.controller, "disable_regularization", True)),
        ("wo_uncertainty", lambda c: setattr(c.controller, "disable_uncertainty", True)),
        ("low_memory_cap60", lambda c: (setattr(c.memory, "capacity", 60), setattr(c.memory, "probe_size", 24))),
    ]

    abl_records: list[dict[str, Any]] = []
    for var_name, mutator in ablation_variants:
        for seed in seeds:
            cfg = base_comp.model_copy(deep=True)
            cfg.seed = seed
            cfg.name = f"ablation__{var_name}"
            mutator(cfg)
            summary, _ = run_single_seed_raw(cfg, raw_dir, "ablation", "composite_ablation", var_name)
            abl_records.append(summary)

    abl_raw = pd.DataFrame(abl_records)
    abl_raw.to_csv(proc_dir / "ablation_raw.csv", index=False)
    abl_agg = aggregate_seed_summaries(abl_raw, ["method"], CORE_METRICS)
    abl_agg.to_csv(proc_dir / "ablation_summary.csv", index=False)

    abl_sig = compute_paired_significance_table(
        abl_raw,
        group_col="benchmark",
        reference_method="full_adaptive_dt",
        metrics=["anytime_average_accuracy", "final_average_retention_accuracy", "forgetting_measure", "total_flops"],
    )
    abl_sig.to_csv(proc_dir / "ablation_significance.csv", index=False)

    # Controller decision frequency sweep: k in {1, 2, 5, 10}
    freq_records: list[dict[str, Any]] = []
    for k in [1, 2, 5, 10]:
        for seed in seeds:
            cfg = base_comp.model_copy(deep=True)
            cfg.seed = seed
            cfg.name = f"decision_freq_k{k}"
            cfg.controller.decision_frequency = k
            cfg.uncertainty.mc_every_n_steps = k
            cfg.uncertainty.probe_every_n_steps = k
            summary, _ = run_single_seed_raw(cfg, raw_dir, "decision_freq", f"freq_k{k}", f"freq_k{k}")
            freq_records.append(summary)

    freq_raw = pd.DataFrame(freq_records)
    freq_raw.to_csv(proc_dir / "decision_freq_raw.csv", index=False)
    freq_agg = aggregate_seed_summaries(freq_raw, ["decision_frequency"], CORE_METRICS)
    freq_agg.to_csv(proc_dir / "decision_freq_summary.csv", index=False)
    print("  -> Ablation & decision frequency suites complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute full ADAPTIVE-REASON experimental laboratory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["benchmarks", "conditions", "sweeps", "ablations", "figures"],
        choices=["benchmarks", "conditions", "sweeps", "ablations", "figures"],
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("results/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    env = record_environment(args.processed_dir / "environment.json")
    print(f"Environment recorded | CPU count={env['cpu_count']} | CUDA={env['cuda_available']}", flush=True)

    if "benchmarks" in args.suites:
        run_suite_benchmarks(args.seeds, args.raw_dir, args.processed_dir)
    if "conditions" in args.suites:
        run_suite_conditions(args.seeds, args.raw_dir, args.processed_dir)
    if "sweeps" in args.suites:
        run_suite_resource_sweeps(args.seeds, args.raw_dir, args.processed_dir)
    if "ablations" in args.suites:
        run_suite_ablations(args.seeds, args.raw_dir, args.processed_dir)
    if "figures" in args.suites:
        print("\n=== Generating Publication-Quality Figures ===", flush=True)
        figs = generate_all_figures(args.processed_dir, args.raw_dir, args.figures_dir)
        for f in figs:
            print(f"  -> Saved {f}", flush=True)

    print(f"\nSELECTED EXPERIMENTAL SUITES COMPLETE in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
