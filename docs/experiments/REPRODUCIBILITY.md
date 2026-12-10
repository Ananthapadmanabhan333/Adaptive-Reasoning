# ADAPTIVE-REASON: Reproducibility Protocol & Artifact Guide

This document provides exact instructions to reproduce all experimental suites, statistical tables, and publication figures in the ADAPTIVE-REASON laboratory.

---

## 1. Repository Artifact Separation

To maintain strict scientific auditability, raw per-seed outputs are isolated from aggregated summaries and plots:

| Path | Contents | Mutability |
| :--- | :--- | :--- |
| `experiments/configs/*.yaml` | Immutable YAML configurations for core benchmarks | Version-controlled inputs |
| `experiments/run_full_laboratory.py` | Master multi-seed training & evaluation orchestrator | Version-controlled code |
| `scripts/prepare_datasets.py` | Stages compact official vision datasets (MNIST, CIFAR-100) + manifest | Version-controlled utility |
| `scripts/run_experiment.py` | Single-config CLI training/evaluation runner | Version-controlled utility |
| `scripts/evaluate_suite.py` | Regenerates all 8 figures from saved CSVs without re-training | Version-controlled utility |
| `scripts/export_results.py` | Exports processed CSV summaries to Markdown tables | Version-controlled utility |
| `results/raw/<suite>/<run>/` | Unmodified per-seed outputs (`config.yaml`, `summary.json`, `steps.csv`, `decisions.json`) | Generated raw evidence |
| `results/processed/` | Environment record (`environment.json`), concatenated raw tables (`*_raw.csv`), seed-aggregated statistics (`*_summary.csv`), and Holm–Bonferroni significance audits (`*_significance.csv`) | Derived analytical tables |
| `results/figures/` | Publication-quality 300 DPI PNG visualizations (`fig1`–`fig8`) | Derived visual evidence |

---

## 2. Environment Setup

```powershell
# 1. Create and activate project virtual environment (Python 3.11+)
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1

# 2. Verify pinned dependencies
# See requirements.txt (torch==2.12.1, torchvision==0.27.1, numpy==1.26.4,
# pandas==2.1.1, scikit-learn==1.3.0, scipy==1.11.3, river==0.21.2,
# pydantic==2.13.4, PyYAML==6.0.3, matplotlib==3.7.3, pytest==7.4.2)
python -m pytest -v
```

Exact runtime hardware, OS, Python version, thread counts, CUDA status, and package versions for the completed experimental run are archived automatically in [`results/processed/environment.json`](file:///e:/Adaptive%20Reason/results/processed/environment.json).

---

## 3. Step-by-Step Reproduction Commands

### Step 1: Stage Compact Official Datasets (~180 MB total)
```powershell
.\.venv\Scripts\python scripts\prepare_datasets.py --datasets mnist cifar100
```
*Note: Full DomainNet (~18 GB) is intentionally excluded from automated CPU staging; see `datasets/dataset_manifest.json` and `docs/experiments/BENCHMARKS.md`.*

### Step 2: Execute Full Multi-Seed Experimental Laboratory
```powershell
.\.venv\Scripts\python -m experiments.run_full_laboratory --seeds 11 22 33 44 55
```
This runs:
- **Suite A (Benchmarks):** Rotated MNIST (5 seeds), Permuted MNIST (5 seeds), Split CIFAR-100 (3 seeds on CPU), SEA Concepts (5 seeds), Rotating Hyperplane (5 seeds), Composite Multi-Regime (5 seeds).
- **Suite B (8 Controlled Conditions):** Stationary, Abrupt Shift, Gradual Shift, Recurring Shift, Sequential Class-IL, Limited Memory ($M=60$), Limited Compute ($C_{\max}=1.6\times 10^8$ FLOPs), Noisy Data ($\eta=0.25$, input $\sigma=0.25$), across 5 seeds.
- **Suite C (Resource Sweeps):** Memory capacities $M \in \{0, 50, 150, 400, 1000\}$ and Compute caps $C_{\max} \in \{1.2\times 10^8, 2.2\times 10^8, 3.6\times 10^8, 6.0\times 10^8\}$ FLOPs across 5 seeds.
- **Suite D (Controlled Ablations & Decision Frequency):** 7 leave-one-out ablations + controller decision frequency $k \in \{1, 2, 5, 10\}$ across 5 seeds.

### Step 3: Regenerate Figures & Export Tables Independently
```powershell
.\.venv\Scripts\python -m scripts.evaluate_suite
.\.venv\Scripts\python scripts\export_results.py
```

---

## 4. Determinism & Anti-Leakage Verification

- Every run calls `set_global_seed(seed, deterministic=True)` across Python `random`, `numpy`, and `torch`.
- Automated unit tests in `tests/test_engine_and_evaluation.py` and `tests/test_streams_and_leakage.py` verify identical metric reproduction across repeated runs and enforce runtime `TaskLeakageError` protection against task-label or hidden audit-metadata leakage.
- No failed runs are dropped or filtered from `results/raw/` or `results/processed/`.
