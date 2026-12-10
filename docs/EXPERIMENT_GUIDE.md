# ADAPTIVE-REASON: Experiment & Reproducibility Guide

This guide explains how to configure, execute, evaluate, and export reproducible continual learning experiments via CLI, YAML configs, or the interactive laboratory UI.

---

## 1. Running a Single YAML Experiment

Pre-configured YAML templates live in `configs/` and `experiments/configs/`:

```powershell
# Run an abrupt distribution-shift experiment and print JSON evaluation summary
.\.venv\Scripts\python scripts\run_experiment.py --config configs\abrupt_drift.yaml

# Run the 6-phase Composite Multi-Regime benchmark
.\.venv\Scripts\python scripts\run_experiment.py --config configs\composite_multiregime.yaml

# Compare 8 strategies head-to-head on a single seed
.\.venv\Scripts\python scripts\run_comparison.py --config configs\composite_multiregime.yaml --seed 42
```

When `save_artifacts: true` is set, outputs are written to `results/<name>_seed<seed>/`:
- `config.yaml` — immutable copy of exact run parameters
- `summary.json` — all scalar continual learning, drift, calibration, and resource metrics
- `step_metrics.csv` — step-by-step prequential accuracy, ECE, Brier score, shifts, and selected strategies
- `decisions.json` — every controller decision and causal justification
- `events.jsonl` — structured step-level telemetry log

---

## 2. Reproducing the Full Multi-Seed Experimental Laboratory (838 Runs)

```powershell
# Stage official MNIST & CIFAR-100 datasets first
.\.venv\Scripts\python scripts\prepare_datasets.py --datasets mnist cifar100

# Execute all 4 suites across 5 seeds + regenerate all 8 publication figures
.\.venv\Scripts\python -m experiments.run_full_laboratory --seeds 11 22 33 44 55
```

You can also execute individual suites independently:
```powershell
# Suite A: Rotated MNIST, Permuted MNIST, Split CIFAR-100, SEA, Hyperplane, Composite
.\.venv\Scripts\python -m experiments.run_full_laboratory --suites benchmarks --seeds 11 22 33 44 55

# Suite B, C, D: 8 Controlled Conditions, Memory/Compute Sweeps, Leave-One-Out Ablations
.\.venv\Scripts\python -m experiments.run_full_laboratory --suites conditions sweeps ablations --seeds 11 22 33 44 55

# Regenerate all 8 300-DPI figures & Markdown export tables from saved CSVs
.\.venv\Scripts\python -m scripts.evaluate_suite
.\.venv\Scripts\python scripts\export_results.py
```

---

## 3. Custom Experiment YAML Example

```yaml
name: custom_budgeted_shift
seed: 42
deterministic: true
device: auto

stream:
  dataset: synthetic_gaussian
  scenario: recurring
  input_dim: 16
  num_classes: 6
  batch_size: 32
  num_steps: 60
  shift_frequency: 12
  shift_intensity: 1.8
  expose_task_id: false

model:
  architecture: mlp
  hidden_dims: [128, 64]
  dropout: 0.1
  norm_type: batch

memory:
  capacity: 300
  selection_strategy: class_balanced
  store_logits: true
  probe_size: 40

budget:
  max_total_flops: 220000000.0
  charge_controller_flops: true

controller:
  controller_type: rule_based
  decision_frequency: 5
```

---

## 4. Artifact Organization

- **Raw per-seed evidence (unmodified):** `results/raw/<suite>/<run_id>/`
- **Processed multi-seed statistics & Holm–Bonferroni tests:** `results/processed/*_summary.csv`, `*_significance.csv`, `environment.json`
- **Publication figures (300 DPI PNG):** `results/figures/fig1`–`fig8`
