"""CLI script comparing adaptive controllers against fixed continual learning baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

from adaptive_reason.api.runner import compare_experiments
from adaptive_reason.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare adaptive vs. fixed strategies on a YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Base YAML experiment config.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Optional CSV path to write comparison table.",
    )
    args = parser.parse_args()

    base = load_config(args.config)
    base.seed = args.seed

    variants = [
        ("naive_finetune", "fixed", "naive_finetune"),
        ("ewc", "fixed", "ewc"),
        ("experience_replay", "fixed", "experience_replay"),
        ("der_pp", "fixed", "der_pp"),
        ("agem", "fixed", "agem"),
        ("periodic_er", "periodic", "experience_replay"),
        ("adaptive_rule_based", "rule_based", "der_pp"),
        ("adaptive_bandit", "bandit", "der_pp"),
    ]

    configs = []
    for label, ctrl_type, fixed_strat in variants:
        cfg = base.model_copy(deep=True)
        cfg.name = f"{base.name}__{label}"
        cfg.controller.controller_type = ctrl_type  # type: ignore[assignment]
        cfg.controller.fixed_strategy = fixed_strat
        configs.append(cfg)

    df = compare_experiments(configs, save_artifacts=False)
    print(df.to_string(index=False))
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
