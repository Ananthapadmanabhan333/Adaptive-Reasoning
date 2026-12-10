"""Standalone evaluation script regenerating figures & significance audits from saved raw CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.plotting import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate figures from saved processed & raw results.")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("results/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    figs = generate_all_figures(args.processed_dir, args.raw_dir, args.figures_dir)
    for fig in figs:
        print(f"Generated {fig}")


if __name__ == "__main__":
    main()
