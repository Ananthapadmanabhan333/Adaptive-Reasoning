"""Publication-quality visualization suite for ADAPTIVE-REASON experimental results."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-safe Okabe-Ito inspired palette
PALETTE: dict[str, str] = {
    "naive_finetune": "#999999",
    "ewc": "#E69F00",
    "lwf": "#CC79A7",
    "experience_replay": "#56B4E9",
    "der_pp": "#0072B2",
    "agem": "#F0E442",
    "periodic_er": "#8C564B",
    "adaptive_dt": "#009E73",
    "adaptive_bandit": "#D55E00",
}

PRETTY_NAMES: dict[str, str] = {
    "naive_finetune": "Naive Fine-Tune",
    "ewc": "Online EWC",
    "lwf": "LwF",
    "experience_replay": "Exp. Replay (ER)",
    "der_pp": "DER++ (Fixed)",
    "agem": "A-GEM",
    "periodic_er": "Periodic ER",
    "adaptive_dt": "ADAPTIVE-REASON (DT)",
    "adaptive_bandit": "ADAPTIVE-REASON (Bandit)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def generate_all_figures(processed_dir: Path, raw_dir: Path, fig_dir: Path) -> list[Path]:
    """Generate all 8 publication-quality figures from real experimental outputs."""
    _configure_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    bench_agg = pd.read_csv(processed_dir / "benchmarks_summary.csv")
    bench_raw = pd.read_csv(processed_dir / "benchmarks_raw.csv")
    cond_agg = pd.read_csv(processed_dir / "conditions_summary.csv")
    mem_agg = pd.read_csv(processed_dir / "memory_sweep_summary.csv")
    comp_agg = pd.read_csv(processed_dir / "compute_sweep_summary.csv")
    abl_agg = pd.read_csv(processed_dir / "ablation_summary.csv")
    freq_agg = pd.read_csv(processed_dir / "decision_freq_summary.csv")

    # 1. Accuracy across sequential tasks (per-task final accuracy & anytime accuracy on vision + sequential benchmarks)
    p1 = _plot_sequential_task_accuracy(bench_agg, bench_raw, fig_dir / "fig1_sequential_task_accuracy.png")
    generated.append(p1)

    # 2. Forgetting curves (Task 0 retention trajectory over time + forgetting measure bar comparison)
    p2 = _plot_forgetting_curves(bench_agg, raw_dir, fig_dir / "fig2_forgetting_curves.png")
    generated.append(p2)

    # 3. Performance before and after distribution shifts
    p3 = _plot_pre_post_shift(bench_agg, cond_agg, fig_dir / "fig3_pre_post_shift_performance.png")
    generated.append(p3)

    # 4. Adaptation recovery curves (Composite Multi-Regime & SEA Abrupt Drift)
    p4 = _plot_adaptation_recovery_curves(raw_dir, fig_dir / "fig4_adaptation_recovery_curves.png")
    generated.append(p4)

    # 5. Memory versus performance
    p5 = _plot_memory_vs_performance(mem_agg, fig_dir / "fig5_memory_vs_performance.png")
    generated.append(p5)

    # 6. Compute versus performance (Pareto frontier)
    p6 = _plot_compute_vs_performance(comp_agg, fig_dir / "fig6_compute_vs_performance.png")
    generated.append(p6)

    # 7. Baseline comparisons across all 8 experimental conditions
    p7 = _plot_baseline_comparison(cond_agg, fig_dir / "fig7_baseline_comparison.png")
    generated.append(p7)

    # 8. Ablation study & Controller decision frequency
    p8 = _plot_ablation_study(abl_agg, freq_agg, fig_dir / "fig8_ablation_study.png")
    generated.append(p8)

    return generated


def _plot_sequential_task_accuracy(bench_agg: pd.DataFrame, bench_raw: pd.DataFrame, out_path: Path) -> Path:
    target_benches = [b for b in ["rotated_mnist", "permuted_mnist", "split_cifar100", "composite_multiregime"] if b in bench_agg["benchmark"].unique()]
    fig, axes = plt.subplots(1, len(target_benches), figsize=(4.2 * len(target_benches), 4.2), sharey=False)
    if len(target_benches) == 1:
        axes = [axes]

    titles = {
        "rotated_mnist": "Rotated MNIST (Domain-IL)",
        "permuted_mnist": "Permuted MNIST (Domain-IL)",
        "split_cifar100": "Split CIFAR-100 (Class-IL)",
        "composite_multiregime": "Composite Multi-Regime",
    }

    for ax, bench in zip(axes, target_benches):
        sub = bench_agg[bench_agg["benchmark"] == bench]
        methods = list(sub["method"])
        x = np.arange(len(methods))
        w = 0.36
        anytime = sub["anytime_average_accuracy_mean"].values
        anytime_ci = sub["anytime_average_accuracy_ci95"].fillna(0.0).values
        ret = sub["final_average_retention_accuracy_mean"].values
        ret_ci = sub["final_average_retention_accuracy_ci95"].fillna(0.0).values

        ax.bar(x - w / 2, anytime, w, yerr=anytime_ci, capsize=3, label="Anytime Inc. Acc", color="#0072B2", alpha=0.88)
        ax.bar(x + w / 2, ret, w, yerr=ret_ci, capsize=3, label="Final Retention Acc", color="#009E73", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY_NAMES.get(m, m) for m in methods], rotation=38, ha="right", fontsize=8)
        ax.set_title(titles.get(bench, bench))
        ax.set_ylim(0.0, 1.05)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy (Mean ± 95% CI)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Sequential Learning Performance Across Vision & Multi-Regime Benchmarks", y=1.08, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_forgetting_curves(bench_agg: pd.DataFrame, raw_dir: Path, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left panel: Task-0 probe retention trajectory over steps on Rotated MNIST (or fallback)
    suite_dir = raw_dir / "benchmarks"
    target_bench = "rotated_mnist" if list(suite_dir.glob("rotated_mnist__*")) else "composite_multiregime"
    methods_to_plot = ["naive_finetune", "ewc", "experience_replay", "der_pp", "adaptive_dt"]
    for m in methods_to_plot:
        step_dfs = [pd.read_csv(p / "steps.csv") for p in sorted(suite_dir.glob(f"{target_bench}__{m}__seed*")) if (p / "steps.csv").exists()]
        if not step_dfs:
            continue
        comb = pd.concat(step_dfs, ignore_index=True)
        comb = comb.dropna(subset=["first_task_probe_accuracy"])
        if comb.empty:
            continue
        grp = comb.groupby("step")["first_task_probe_accuracy"].agg(["mean", "std", "count"]).reset_index()
        ci = 1.96 * grp["std"].fillna(0.0) / np.sqrt(grp["count"].clip(lower=1))
        color = PALETTE.get(m, "#333333")
        lw = 2.4 if m == "adaptive_dt" else 1.6
        axes[0].plot(grp["step"], grp["mean"], label=PRETTY_NAMES.get(m, m), color=color, linewidth=lw)
        axes[0].fill_between(grp["step"], (grp["mean"] - ci).clip(0, 1), (grp["mean"] + ci).clip(0, 1), color=color, alpha=0.14)

    axes[0].set_title(f"Task-0 Retention Trajectory ({target_bench.replace('_', ' ').title()})")
    axes[0].set_xlabel("Stream Step")
    axes[0].set_ylabel("Task-0 Probe Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(frameon=True, loc="lower left")

    # Right panel: Forgetting Measure across benchmarks
    show_benches = [b for b in ["rotated_mnist", "permuted_mnist", "split_cifar100", "composite_multiregime"] if b in bench_agg["benchmark"].unique()]
    show_methods = [m for m in ["naive_finetune", "ewc", "experience_replay", "der_pp", "adaptive_dt"] if m in bench_agg["method"].unique()]
    x = np.arange(len(show_benches))
    w = 0.78 / max(1, len(show_methods))
    for i, m in enumerate(show_methods):
        vals = []
        cis = []
        for b in show_benches:
            row = bench_agg[(bench_agg["benchmark"] == b) & (bench_agg["method"] == m)]
            vals.append(float(row["forgetting_measure_mean"].iloc[0]) if not row.empty else 0.0)
            cis.append(float(row["forgetting_measure_ci95"].fillna(0.0).iloc[0]) if not row.empty else 0.0)
        offset = (i - (len(show_methods) - 1) / 2.0) * w
        axes[1].bar(x + offset, vals, w, yerr=cis, capsize=2.5, label=PRETTY_NAMES.get(m, m), color=PALETTE.get(m, "#555555"))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([b.replace("_", "\n").title() for b in show_benches])
    axes[1].set_title("Average Forgetting Measure (Lower is Better)")
    axes[1].set_ylabel("Forgetting Measure (Mean ± 95% CI)")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(frameon=True, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_pre_post_shift(bench_agg: pd.DataFrame, cond_agg: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    panels = [
        (axes[0], bench_agg[bench_agg["benchmark"] == "composite_multiregime"], "Composite Multi-Regime Stream"),
        (axes[1], cond_agg[cond_agg["condition"] == "abrupt_shift"], "Controlled Abrupt Distribution Shift"),
    ]
    for ax, sub, title in panels:
        if sub.empty:
            continue
        methods = list(sub["method"])
        x = np.arange(len(methods))
        w = 0.36
        pre = sub["mean_pre_shift_accuracy_mean"].fillna(0.0).values
        pre_ci = sub["mean_pre_shift_accuracy_ci95"].fillna(0.0).values
        post = sub["mean_post_shift_accuracy_mean"].fillna(0.0).values
        post_ci = sub["mean_post_shift_accuracy_ci95"].fillna(0.0).values

        ax.bar(x - w / 2, pre, w, yerr=pre_ci, capsize=3, label="Pre-Shift Acc (3 steps before)", color="#56B4E9")
        ax.bar(x + w / 2, post, w, yerr=post_ci, capsize=3, label="Immediate Post-Shift Acc (0–2 steps)", color="#D55E00")
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY_NAMES.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Prequential Accuracy (Mean ± 95% CI)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Model Performance Immediately Before vs. After Distribution Shifts", y=1.08, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_adaptation_recovery_curves(raw_dir: Path, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    suite_dir = raw_dir / "benchmarks"
    panels = [
        (axes[0], "composite_multiregime", "Composite Multi-Regime Stream"),
        (axes[1], "sea_concepts", "SEA Concepts (Abrupt Real Concept Drift)"),
    ]
    methods = ["naive_finetune", "ewc", "experience_replay", "der_pp", "periodic_er", "adaptive_dt", "adaptive_bandit"]

    for ax, bench, title in panels:
        shift_steps: list[int] = []
        for m in methods:
            dfs = [pd.read_csv(p / "steps.csv") for p in sorted(suite_dir.glob(f"{bench}__{m}__seed*")) if (p / "steps.csv").exists()]
            if not dfs:
                continue
            comb = pd.concat(dfs, ignore_index=True)
            if not shift_steps:
                shift_steps = sorted(comb.loc[comb["shift_ground_truth"] == True, "step"].unique().tolist())
            grp = comb.groupby("step")["prequential_accuracy"].agg(["mean", "std", "count"]).reset_index()
            # 3-step rolling smooth for visual clarity while preserving exact shift drops
            smooth_mean = grp["mean"].rolling(window=3, min_periods=1).mean()
            ci = 1.96 * grp["std"].fillna(0.0) / np.sqrt(grp["count"].clip(lower=1))
            color = PALETTE.get(m, "#333333")
            lw = 2.4 if m == "adaptive_dt" else (1.9 if m == "adaptive_bandit" else 1.4)
            ls = "--" if m == "periodic_er" else "-"
            ax.plot(grp["step"], smooth_mean, label=PRETTY_NAMES.get(m, m), color=color, linewidth=lw, linestyle=ls)
            if m in {"adaptive_dt", "der_pp"}:
                ax.fill_between(grp["step"], (smooth_mean - ci).clip(0, 1), (smooth_mean + ci).clip(0, 1), color=color, alpha=0.12)

        for idx_s, s_step in enumerate(shift_steps):
            ax.axvline(s_step, color="#444444", linestyle=":", linewidth=1.0, alpha=0.75, label="True Shift" if idx_s == 0 else None)

        ax.set_title(title)
        ax.set_xlabel("Stream Step")
        ax.set_ylabel("Prequential Accuracy (3-step MA)")
        ax.set_ylim(0.0, 1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Online Adaptation & Post-Shift Recovery Curves (Mean Across 5 Seeds)", y=1.11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_memory_vs_performance(mem_agg: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for m in mem_agg["method"].unique():
        sub = mem_agg[mem_agg["method"] == m].sort_values("memory_capacity")
        color = PALETTE.get(m, "#333333")
        lw = 2.4 if m == "adaptive_dt" else 1.6
        axes[0].errorbar(
            sub["memory_capacity"],
            sub["final_average_retention_accuracy_mean"],
            yerr=sub["final_average_retention_accuracy_ci95"].fillna(0.0),
            marker="o",
            capsize=3,
            linewidth=lw,
            color=color,
            label=PRETTY_NAMES.get(m, m),
        )
        axes[1].errorbar(
            sub["memory_capacity"],
            sub["forgetting_measure_mean"],
            yerr=sub["forgetting_measure_ci95"].fillna(0.0),
            marker="s",
            capsize=3,
            linewidth=lw,
            color=color,
            label=PRETTY_NAMES.get(m, m),
        )

    axes[0].set_title("Final Retention Accuracy vs. Replay Capacity")
    axes[0].set_xlabel("Replay Buffer Capacity (Samples)")
    axes[0].set_ylabel("Final Retention Accuracy (Mean ± 95% CI)")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].set_title("Forgetting Measure vs. Replay Capacity")
    axes[1].set_xlabel("Replay Buffer Capacity (Samples)")
    axes[1].set_ylabel("Forgetting Measure (Lower is Better)")
    axes[1].set_ylim(0.0, 1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_compute_vs_performance(comp_agg: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for m in comp_agg["method"].unique():
        sub = comp_agg[comp_agg["method"] == m].sort_values("total_flops_mean")
        mflops = sub["total_flops_mean"].values / 1e6
        color = PALETTE.get(m, "#333333")
        lw = 2.4 if m == "adaptive_dt" else 1.6
        axes[0].errorbar(
            mflops,
            sub["anytime_average_accuracy_mean"],
            yerr=sub["anytime_average_accuracy_ci95"].fillna(0.0),
            marker="o",
            capsize=3,
            linewidth=lw,
            color=color,
            label=PRETTY_NAMES.get(m, m),
        )
        axes[1].errorbar(
            mflops,
            sub["final_average_retention_accuracy_mean"],
            yerr=sub["final_average_retention_accuracy_ci95"].fillna(0.0),
            marker="^",
            capsize=3,
            linewidth=lw,
            color=color,
            label=PRETTY_NAMES.get(m, m),
        )

    axes[0].set_title("Anytime Accuracy vs. Total Charged FLOPs")
    axes[0].set_xlabel("Total Charged Compute (MFLOPs, incl. Controller)")
    axes[0].set_ylabel("Anytime Accuracy (Mean ± 95% CI)")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].set_title("Retention Accuracy vs. Total Charged FLOPs")
    axes[1].set_xlabel("Total Charged Compute (MFLOPs, incl. Controller)")
    axes[1].set_ylabel("Final Retention Accuracy (Mean ± 95% CI)")
    axes[1].set_ylim(0.0, 1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_baseline_comparison(cond_agg: pd.DataFrame, out_path: Path) -> Path:
    pivot = cond_agg.pivot(index="condition", columns="method", values="anytime_average_accuracy_mean")
    ordered_methods = [m for m in ["naive_finetune", "ewc", "lwf", "experience_replay", "der_pp", "agem", "periodic_er", "adaptive_dt", "adaptive_bandit"] if m in pivot.columns]
    pivot = pivot[ordered_methods]

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    data = pivot.values.astype(float)
    im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=max(0.0, float(np.nanmin(data)) - 0.05), vmax=1.0)
    ax.set_xticks(np.arange(len(ordered_methods)))
    ax.set_xticklabels([PRETTY_NAMES.get(m, m) for m in ordered_methods], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(c).replace("_", " ").title() for c in pivot.index])
    ax.set_title("Anytime Prequential Accuracy Across All 8 Controlled Experimental Conditions (5-Seed Mean)", fontweight="bold")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if val < 0.65 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Anytime Accuracy")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_ablation_study(abl_agg: pd.DataFrame, freq_agg: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Left: Leave-one-out ablation comparison
    variants = list(abl_agg["method"])
    x = np.arange(len(variants))
    w = 0.36
    any_m = abl_agg["anytime_average_accuracy_mean"].values
    any_ci = abl_agg["anytime_average_accuracy_ci95"].fillna(0.0).values
    ret_m = abl_agg["final_average_retention_accuracy_mean"].values
    ret_ci = abl_agg["final_average_retention_accuracy_ci95"].fillna(0.0).values

    axes[0].bar(x - w / 2, any_m, w, yerr=any_ci, capsize=3, label="Anytime Accuracy", color="#0072B2")
    axes[0].bar(x + w / 2, ret_m, w, yerr=ret_ci, capsize=3, label="Final Retention Accuracy", color="#009E73")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([v.replace("_", "\n") for v in variants], rotation=28, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Accuracy (Mean ± 95% CI)")
    axes[0].set_title("Component Ablation Study (Composite Multi-Regime)")
    axes[0].legend(frameon=True, loc="lower right", fontsize=8)

    # Right: Controller decision frequency sweep (Accuracy + Overhead Ratio)
    fsub = freq_agg.sort_values("decision_frequency")
    freqs = fsub["decision_frequency"].values
    ax2 = axes[1].twinx()
    l1 = axes[1].errorbar(
        freqs,
        fsub["anytime_average_accuracy_mean"],
        yerr=fsub["anytime_average_accuracy_ci95"].fillna(0.0),
        marker="o",
        capsize=3,
        color="#0072B2",
        linewidth=2.0,
        label="Anytime Accuracy",
    )
    l2 = axes[1].errorbar(
        freqs,
        fsub["final_average_retention_accuracy_mean"],
        yerr=fsub["final_average_retention_accuracy_ci95"].fillna(0.0),
        marker="s",
        capsize=3,
        color="#009E73",
        linewidth=2.0,
        label="Retention Accuracy",
    )
    l3 = ax2.plot(
        freqs,
        fsub["controller_overhead_ratio_mean"] * 100.0,
        marker="^",
        linestyle="--",
        color="#D55E00",
        linewidth=2.0,
        label="Controller FLOP Overhead (%)",
    )
    axes[1].set_xticks(freqs)
    axes[1].set_xlabel("Controller Decision Frequency (Every k Steps)")
    axes[1].set_ylabel("Accuracy (Mean ± 95% CI)")
    axes[1].set_ylim(0.0, 1.05)
    ax2.set_ylabel("Controller FLOP Overhead (%)", color="#D55E00")
    ax2.set_ylim(0.0, max(35.0, float(fsub["controller_overhead_ratio_mean"].max() * 130.0)))
    axes[1].set_title("Effect of Controller Decision Frequency")

    lines = [l1, l2, l3[0]]
    lbls = [l.get_label() for l in lines]
    axes[1].legend(lines, lbls, loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
