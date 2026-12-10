"""CLI entrypoint to execute a single configuration-driven ADAPTIVE-REASON experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptive_reason.api.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an ADAPTIVE-REASON continual learning experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML experiment configuration file.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable writing JSON/CSV artifacts to results/.",
    )
    args = parser.parse_args()

    result = run_experiment(args.config, save_artifacts=not args.no_save)
    print(json.dumps(result.evaluation.to_dict(), indent=2))


if __name__ == "__main__":
    main()
