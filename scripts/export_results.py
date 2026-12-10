"""Export processed experimental summaries into LaTeX and Markdown tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def export_markdown_table(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if pd.notna(v) else "N/A")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export processed CSV summaries to Markdown/LaTeX tables.")
    parser.add_argument("--processed-dir", type=Path, default=Path("results/processed"))
    parser.add_argument("--export-dir", type=Path, default=Path("results/processed/exports"))
    args = parser.parse_args()

    for csv_path in sorted(args.processed_dir.glob("*_summary.csv")):
        df = pd.read_csv(csv_path)
        export_markdown_table(df, args.export_dir / f"{csv_path.stem}.md")
        print(f"Exported {csv_path.name} -> {args.export_dir / (csv_path.stem + '.md')}")


if __name__ == "__main__":
    main()
