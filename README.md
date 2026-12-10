# ADAPTIVE-REASON

**Continual Learning and Adaptive Intelligence Under Distribution Shift**

> **Research Status Notice:** *ADAPTIVE-REASON is an independent AI/ML research project and MSc research portfolio artifact. It is **not** peer-reviewed, submitted to, or published in any conference or journal, and no institutional affiliation or endorsement is claimed.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C.svg)](requirements.txt)
[![React + TypeScript](https://img.shields.io/badge/Platform-React%20%2B%20FastAPI-4F86F7.svg)](docs/PLATFORM_GUIDE.md)

---

## Overview

ADAPTIVE-REASON investigates **Budgeted Non-Stationary Continual Learning (B-NSCL)** without oracle task boundaries:

> *Can an intelligent learning system detect changes in its operating environment, select appropriate adaptation strategies under explicit memory and computational constraints, acquire new knowledge, and preserve previously learned capabilities without catastrophic forgetting?*

Rather than claiming unconditional superiority of a composite heuristic, this repository provides a **scientifically audited, reproducible research engine, an 838-run multi-seed experimental laboratory, a 14-section academic manuscript, and an interactive research platform** that honestly maps both where adaptive strategy selection succeeds and where it fails.

---

## System Architecture

```text
DataStreamEngine (Stationary | Abrupt | Gradual | Recurring | Class-IL | Domain-IL | Task-IL | Composite)
       │
       ├──► StreamAuditMetadata (PRIVATE — isolated strictly inside EvaluationEngine)
       │
       └──► LearnerBatch ──► TaskLeakageError Firewall (sanitize_batch_for_learner)
                                  │
                                  ▼
                 [1] Prequential Inference & Uncertainty Decomposition
                     (Raw MSP vs. MC-Dropout / Ensemble Epistemic MI + Temperature Scaling)
                                  │
                                  ▼
                 [2] Multi-Signal Shift Monitor (CompositeShiftDetector)
                     (BBSD KS+MMD | Label JS+NovelClass | Page-Hinkley | River ADWIN | Entropy Z)
                                  │
                                  ▼
                 [3] Causal Retention Probe (Stratified Slice of Bounded Replay Buffer)
                                  │
                                  ▼
                 [4] Adaptive Strategy Controller (Rule-Based DT | Discounted EXP3 | Fixed | Periodic)
                                  │
                                  ▼
                 [5] Modular Continual Learning Engine (9 Independently Testable Strategies)
                     (No-Op | Fine-Tune | ER | Online EWC | LwF | DER++ | A-GEM | Tent/EATA | Buffer Realignment)
                                  │
                                  ▼
                 [6] Bounded Memory & Resource Profiler ──► EvaluationEngine ──► FastAPI + React Workbench
```

---

## Key Verified Experimental Findings (838 Multi-Seed Runs)

All numbers reflect real PyTorch executions archived unmodified in `results/raw/` (5 seeds across Rotated MNIST, Permuted MNIST, SEA Concepts, Rotating Hyperplane, Composite Multi-Regime, 8 Controlled Conditions, Resource Sweeps, and Ablations; 3 seeds on CPU-scoped online Split CIFAR-100; Holm–Bonferroni $\alpha = 0.05$):

| Finding / Research Hypothesis | Honest Empirical Verdict | Verified Evidence |
| :--- | :--- | :--- |
| **H1: Adaptive Selection vs. Fixed Baselines** | **Partially Supported (Budget-Conditional); Rejected When Uncapped** | Beats fixed `DER++`/`ER` by **+27.1 pp** (`64.7%` vs. `37.6%`/`37.4%`) under tight compute caps (`120M` FLOPs) and significantly outperforms `Periodic ER` ($p_{\text{holm}} < 0.02$). Under **uncapped compute**, fixed `DER++`/`ER` matches or exceeds `ADAPTIVE-REASON (DT)`, and unguided `Bandit (EXP3)` suffers short-horizon exploration regret. |
| **H2: Replay + Regularization Coupling** | **Supported in Class-IL; Conditional Under Real Drift** | Coupling replay + logit distillation (`DER++`) raises Class-IL anytime accuracy by **+17.5 to +19.1 pp** over pure `ER` and avoids $>91\%$ forgetting of `EWC`/`LwF`, but must be relaxed during real $P(Y \mid X)$ concept drift. |
| **H3: Change-Aware vs. Periodic Retraining** | **Supported on Shifts; Inconclusive Under 25% Noise** | Near-zero shift detection delay ($\Delta t_{\text{det}} \le 0.05$) and significant gains over `Periodic ER` on Rotated MNIST (`+21.2 pp`), Permuted MNIST (`+33.0 pp`), and Composite (`+9.7 pp`); sustained 25% label noise still causes excess alarms. |
| **H4: Budget-Constrained Efficiency** | **Conditionally Supported** | Cuts total FLOPs by **67.0%** (stationary), **58.6%–60.9%** (recurring/gradual), **51.8%** (SEA), and **29.3%** (Composite). Exposes the need for horizon-aware budget pacing on `0%`-stationary streams (`limited_compute` / `budget_360M`). |
| **Decision Frequency Ablation ($k \in \{1, 2, 5, 10\}$)** | **Clear `k = 5` Sweet Spot** | Moving from $k=1$ to $k=5$ cuts controller sensing overhead nearly **3×** (`33.4% → 11.7%`) while achieving peak anytime accuracy (`73.7%`) and minimum total FLOPs (`561.2M`). |

### Selected Experimental Figures

| Online Adaptation & Post-Shift Recovery | Compute Budget Pareto Sweep |
| :---: | :---: |
| ![Adaptation Recovery Curves](results/figures/fig4_adaptation_recovery_curves.png) | ![Compute vs Performance](results/figures/fig6_compute_vs_performance.png) |

---

## Interactive Research Platform

ADAPTIVE-REASON includes a dark scientific web laboratory (**FastAPI + React + TypeScript + Tailwind CSS + Recharts + Framer Motion**) featuring Research Overview, Live 2D PCA Data Stream Lab, Multi-Detector Shift Monitor, Causal Controller Decision Inspector, Live PyTorch Experiment Runner, Catastrophic Forgetting Analysis, Verified Benchmark Explorer, and Built-In Documentation Reader.

![ADAPTIVE-REASON Interactive Research Platform](docs/screenshots/platform_overview.png)

---

## Quickstart & Installation

Full setup details live in [`docs/INSTALLATION.md`](docs/INSTALLATION.md) and [`docs/EXPERIMENT_GUIDE.md`](docs/EXPERIMENT_GUIDE.md).

```powershell
# 0. Clone the repository
git clone https://github.com/Ananthapadmanabhan333/Adaptive-Reasoning.git
cd Adaptive-Reasoning

# 1. Create virtual environment & install pinned Python dependencies
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .

# 2. Run all 41 unit, leakage-firewall, and FastAPI security tests
.\.venv\Scripts\python -m pytest -v

# 3. Stage compact official vision benchmarks (MNIST ~11 MB, CIFAR-100 ~169 MB)
.\.venv\Scripts\python scripts\prepare_datasets.py --datasets mnist cifar100

# 4. Reproduce the multi-seed experimental laboratory & regenerate all 8 figures
.\.venv\Scripts\python -m experiments.run_full_laboratory --seeds 11 22 33 44 55

# 5. Launch the Interactive Research Platform (two terminals)
.\.venv\Scripts\python scripts\run_api.py --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev
```

Open **`http://localhost:5173`** (Vite proxies `/api/*` to FastAPI on `http://127.0.0.1:8000`; Swagger UI at `http://127.0.0.1:8000/docs`).

---

## Complete Documentation Index

| Category | Documents |
| :--- | :--- |
| **Academic Manuscript & Audit** | [`docs/RESEARCH_PAPER.md`](docs/RESEARCH_PAPER.md) · [`docs/FINAL_RESEARCH_AUDIT.md`](docs/FINAL_RESEARCH_AUDIT.md) · [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) · [`docs/REPRODUCIBILITY_CHECKLIST.md`](docs/REPRODUCIBILITY_CHECKLIST.md) |
| **University & Portfolio Positioning** | [`docs/RESEARCH_PORTFOLIO_SUMMARY.md`](docs/RESEARCH_PORTFOLIO_SUMMARY.md) · [`docs/UNIVERSITY_ALIGNMENT.md`](docs/UNIVERSITY_ALIGNMENT.md) |
| **Research Foundation (Phase 0)** | [`PROBLEM_STATEMENT.md`](docs/research/PROBLEM_STATEMENT.md) · [`LITERATURE_REVIEW.md`](docs/research/LITERATURE_REVIEW.md) · [`RELATED_WORK.md`](docs/research/RELATED_WORK.md) · [`RESEARCH_GAP.md`](docs/research/RESEARCH_GAP.md) · [`HYPOTHESES.md`](docs/research/HYPOTHESES.md) · [`METHODOLOGY.md`](docs/research/METHODOLOGY.md) · [`RESEARCH_ROADMAP.md`](docs/research/RESEARCH_ROADMAP.md) |
| **Experimental Evidence (Phase 3)** | [`BENCHMARKS.md`](docs/experiments/BENCHMARKS.md) · [`METRICS.md`](docs/experiments/METRICS.md) · [`BASELINE_COMPARISON.md`](docs/experiments/BASELINE_COMPARISON.md) · [`ABLATION_STUDY.md`](docs/experiments/ABLATION_STUDY.md) · [`REPRODUCIBILITY.md`](docs/experiments/REPRODUCIBILITY.md) |
| **Engineering & Platform Guides** | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/INSTALLATION.md`](docs/INSTALLATION.md) · [`docs/EXPERIMENT_GUIDE.md`](docs/EXPERIMENT_GUIDE.md) · [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) · [`docs/PLATFORM_GUIDE.md`](docs/PLATFORM_GUIDE.md) |

---

## Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for software citation metadata and [`CONTRIBUTING.md`](CONTRIBUTING.md) for scientific contribution guidelines.
