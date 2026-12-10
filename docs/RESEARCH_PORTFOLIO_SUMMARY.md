# ADAPTIVE-REASON: MSc Research Portfolio Summary

**Project:** ADAPTIVE-REASON — Continual Learning and Adaptive Intelligence Under Distribution Shift  
**Author Status:** Independent MSc AI/ML Research Portfolio Project (Unpublished / Non-Peer-Reviewed)  
**Target Programs:** Research-Oriented M.Sc. AI / ML / Data Science Programs (specifically positioned for TU Darmstadt and Saarland University)

---

## 1. Purpose of This Portfolio Artifact

ADAPTIVE-REASON was designed from inception to demonstrate end-to-end independent research capability rather than software feature accumulation:

1. **Problem Identification & Formalization:** Formulating **Budgeted Non-Stationary Continual Learning (B-NSCL)** without oracle task boundaries, uniting continual learning, concept drift detection, uncertainty calibration, and compute parity.
2. **Literature Mastery:** Synthesizing 54 verified primary publications (1954–2026), accurately separating genuine open questions from engineering integration (`docs/research/`).
3. **Algorithmic & Systems Engineering:** Implementing a clean, modular, type-checked PyTorch framework with 9 continual learning strategies, 5 shift detectors, 4 bounded memory policies, 4 causal controllers, runtime leakage guards, and 41 automated tests (`src/adaptive_reason/`).
4. **Experimental Rigor & Statistical Honesty:** Executing **838 real multi-seed PyTorch runs** across vision (Rotated/Permuted MNIST, CPU-scoped Split CIFAR-100), tabular drift (SEA, Rotating Hyperplane), and controlled multi-regime streams with Student-$t$ 95% CIs, paired Wilcoxon / $t$-tests, Holm–Bonferroni correction, Hedges' $g$, and candid reporting of both validated wins and refuted hypotheses (`docs/experiments/`, `results/`).
5. **Scientific Communication & Inspection Tooling:** Delivering a complete 14-section academic manuscript (`docs/RESEARCH_PAPER.md`), 8 publication-quality 300-DPI figures (`results/figures/`), and a secure interactive research workbench (`FastAPI` + `React`/`TypeScript`/`Tailwind`/`Recharts`).

---

## 2. Snapshot of Verified Research Outcomes

- **Where Adaptive Control Wins:** On non-stationary streams containing stationary intervals under strict FLOP caps (`budget_120M`), `ADAPTIVE-REASON-DT` outperformed fixed `DER++` and `ER` by **+27.1 percentage points** (`64.7%` vs. `37.6%`/`37.4%`), cut compute by **29%–67%** across stationary, recurring, gradual, and SEA benchmarks, and beat `Periodic ER` significantly ($p_{\text{holm}} < 0.02$) across vision and synthetic suites.
- **Where Adaptive Control Does Not Win (Honest Boundary Mapping):** Under unconstrained compute, static `DER++` / `ER` matched or exceeded `ADAPTIVE-REASON-DT` in raw accuracy; unguided EXP3 bandits failed due to short-horizon exploration regret; and without horizon-aware budget pacing, eager controllers exhausted tight FLOP caps early on 0%-stationary perpetual-shift streams.
- **Most Actionable Diagnostic Discovery:** Leave-one-out ablations proved that (a) running controller decisions every $k=5$ steps cuts sensing overhead nearly 3× (`33.4% -> 11.7%`) while slightly improving accuracy, and (b) static confidence thresholds prematurely defer updates when compute is uncapped.

---

## 3. Reading Guide for Admissions & Faculty Reviewers

- **5-Minute Overview:** [`README.md`](file:///e:/Adaptive%20Reason/README.md) → [`docs/FINAL_RESEARCH_AUDIT.md`](file:///e:/Adaptive%20Reason/docs/FINAL_RESEARCH_AUDIT.md)
- **Full Academic Writing Sample:** [`docs/RESEARCH_PAPER.md`](file:///e:/Adaptive%20Reason/docs/RESEARCH_PAPER.md)
- **Methodological & Statistical Depth:** [`docs/experiments/BASELINE_COMPARISON.md`](file:///e:/Adaptive%20Reason/docs/experiments/BASELINE_COMPARISON.md) & [`docs/experiments/ABLATION_STUDY.md`](file:///e:/Adaptive%20Reason/docs/experiments/ABLATION_STUDY.md)
- **University Alignment:** [`docs/UNIVERSITY_ALIGNMENT.md`](file:///e:/Adaptive%20Reason/docs/UNIVERSITY_ALIGNMENT.md)
- **Interactive Inspection:** Launch FastAPI (`scripts/run_api.py`) + React (`frontend/`) per [`docs/INSTALLATION.md`](file:///e:/Adaptive%20Reason/docs/INSTALLATION.md).
