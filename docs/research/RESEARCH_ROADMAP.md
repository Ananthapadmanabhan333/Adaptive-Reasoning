# ADAPTIVE-REASON: Complete Research & Implementation Roadmap

This roadmap translates the scientific design in `PROBLEM_STATEMENT.md`, `RESEARCH_GAP.md`, `HYPOTHESES.md`, and `METHODOLOGY.md` into a **phase-gated, reproducible execution plan**. Every engineering milestone is explicitly tied to a scientific hypothesis and governed by quantitative exit criteria—preventing premature feature building before core research assumptions are verified.

---

## Phase Overview

| Phase | Title | Core Scientific Objective | Primary Hypotheses | Duration Estimate |
| :---: | :--- | :--- | :---: | :---: |
| **Phase 0** | Research Foundation & Protocol Lock | Finalize problem formulation, verified bibliography, gap demarcation, falsifiable hypotheses, and CLEVA-Compass experimental specification | Foundation (All) | Completed (Prompt 01) |
| **Phase 1** | Reproducible Streaming & Budget Harness | Build deterministic stream generators, exact FLOP/memory profiler, and verified implementations of all fixed continual learning & drift baselines | Baseline parity & E1–E8 infrastructure | Weeks 1–3 |
| **Phase 2** | Shift Sensing, Uncertainty & Strategy Portfolio | Implement and unit-test dual-signal change detection (BBSD + ADWIN/Page-Hinkley), epistemic uncertainty estimation, and modular adaptation arms ($s_0 \dots s_5$) | H2 (coupling), H3 (detection/FPR) | Weeks 4–6 |
| **Phase 3** | Adaptive Controllers & Core Hypothesis Experiments | Implement `ADAPTIVE-REASON-DT`, `ADAPTIVE-REASON-Bandit`, and `Oracle-Switch`; execute full E1–E8 suites and Multi-Regime Composite Streams on Synthetic, SEA, INSECTS, Rotated/Permuted MNIST, and Split CIFAR-100 / CIFAR-100-C | H1, H2, H3, H4 | Weeks 7–10 |
| **Phase 4** | Ablations, Scalability Validation & Statistical Audit | Run leave-one-out component ablations, compute/memory Pareto sweeps, noise stress-tests, and conditional scalability validation on DomainNet-Mini; complete Wilcoxon + Holm–Bonferroni statistical analysis | All (falsification & boundary mapping) | Weeks 11–13 |
| **Phase 5** | Scientific Synthesis, Paper & Portfolio Packaging | Author research technical report / workshop-style paper, CLEVA-Compass transparency sheet, reproducible artifact scripts, and clean open-source repository | Portfolio Delivery | Weeks 14–16 |

---

## Detailed Phase Specifications and Exit Criteria

### Phase 0: Research Foundation & Protocol Lock *(Current Stage — Complete)*
- **Deliverables:** All eight foundational research documents in `docs/research/`:
  - `PROBLEM_STATEMENT.md`, `LITERATURE_REVIEW.md`, `RELATED_WORK.md`, `RESEARCH_GAP.md`, `HYPOTHESES.md`, `METHODOLOGY.md`, `UNIVERSITY_ALIGNMENT.md`, `RESEARCH_ROADMAP.md`.
- **Exit Gate:** Clear separation between genuine research gap, engineering integration, and untested hypotheses; 100% verified citations and dataset licenses; explicit falsification rules locked before writing training code.

---

### Phase 1: Reproducible Streaming Harness & Verified Baselines (Weeks 1–3)
- **Engineering Scope:**
  1. **Stream Abstraction Layer:** Unified prequential (*test-then-train*) iterator supporting Controlled Synthetic Distribution Streams (CSDS), River streams (SEA, Electricity, INSECTS), Rotated MNIST, Permuted MNIST, Split CIFAR-100, CIFAR-100-C, and Multi-Regime Composite Streams with ground-truth shift metadata hidden from the learner.
  2. **Budget & Telemetry Profiler:** Exact FLOPs counter (forward/backward MACs for model updates + controller overhead $c_{\text{ctrl}}$), peak memory tracker (exemplars + logits + Fisher matrices in MB), and unified metric logger ($\text{AUC}_{\text{acc}}$, $A_T$, $F_T$, $BWT$, $FWT$, Worst-Regime Acc, $\text{ECE}$, $\text{NLL}$, $\Delta t_{\text{det}}$, $\tau_{\text{rec}}$, $\text{FPR}$).
  3. **Verified Baseline Suite:** Modular implementations (leveraging PyTorch, Avalanche, and River where appropriate) of:
     - Naive Online SGD, Joint Offline Oracle
     - Online EWC, MAS, LwF
     - ER (Reservoir), A-GEM, DER++, GDumb
     - Periodic Retraining, Tent / EATA-style TTA, ADWIN + Reset, AMR-style Buffer Realignment
- **Scientific Verification & Exit Gate:**
  - Confirm known literature behaviors on sanity benchmarks before building any novel controller:
    - EWC/MAS succeed on Domain-IL (Permuted/Rotated MNIST) and fail on Split CIFAR-100 Class-IL (reproducing van de Ven et al., 2022).
    - ER and DER++ outperform EWC/A-GEM on Split CIFAR-100 Class-IL (reproducing Chaudhry et al., 2019b; Buzzega et al., 2020).
    - Compute-budgeted ER matches or beats heavier baselines when FLOPs are equalized (reproducing Prabhu et al., 2023).
  - Determinism check: identical seed produces bit-reproducible or $< 0.05\%$ variance metrics.

---

### Phase 2: Dual-Signal Change Sensing, Uncertainty & Modular Strategy Arms (Weeks 4–6)
- **Engineering & Scientific Scope:**
  1. **Dual-Signal Change Detector:**
     - *Channel A (Unsupervised Representation/Output Shift):* BBSD two-sample Kolmogorov–Smirnov / MMD over penultimate features and softmax outputs (Rabanser et al., 2019).
     - *Channel B (Supervised Streaming Error Shift):* ADWIN (Bifet & Gavaldà, 2007) and Page-Hinkley (Page, 1954) over prequential loss.
     - *Channel C (Novel Class Emergence):* Exact label-set tracking $\mathcal{Y}_t \setminus \mathcal{Y}_{<t}$.
  2. **Lightweight Uncertainty & Retention Telemetry:**
     - Predictive entropy, top-2 margin, and lightweight epistemic disagreement (MC-Dropout $K=4$ forward passes or shallow dual-head probe; explicitly profiled for FLOPs).
     - Stratified micro-probe over episodic buffer $\mathcal{M}$ to estimate live retention drift $r_t$.
  3. **Shift-Type Diagnostic Classifier:** Maps $(d_{\text{feat}}, d_{\text{pred}}, u_t, \text{novel\_class})$ into operational regime beliefs: `{Stationary, Covariate Shift, Class Expansion, Real Concept Drift, Suspected Noise}`.
  4. **Modular Strategy Arms ($s_0 \dots s_5$):** Standardized interface ensuring smooth mid-stream switching without BatchNorm corruption or optimizer-state shock (explicitly testing BatchNorm vs. GroupNorm/LayerNorm stability per Niu et al., 2023).
- **Scientific Verification & Exit Gate (Go / No-Go Check for H3):**
  - On Controlled Synthetic Streams (E1, E2, E3, E8), verify that the dual-signal detector achieves **$\text{FPR} \le 5\%$** on stationary and $\eta = 20\%$ label-noise streams while achieving strictly shorter detection delay than periodic intervals.
  - Verify that sensing overhead $c_{\text{ctrl}}$ stays **$< 10\%$** of a standard single-pass update step. If overhead exceeds $10\%$, optimize or simplify uncertainty/shift probes (e.g., cached feature moments instead of repeated MC passes) *before* proceeding to Phase 3.

---

### Phase 3: Adaptive Controllers & Core Hypothesis Experiments (Weeks 7–10)
- **Controller Implementations:**
  1. **`ADAPTIVE-REASON-DT`:** Transparent decision-theoretic state machine with hysteresis, shift-modulated regularization weight $\lambda_t$, and explicit budget-pacing logic.
  2. **`ADAPTIVE-REASON-Bandit`:** Discounted/sliding-window EXP3-style non-stationary contextual bandit optimizing $(\Delta \text{Acc}_{\text{preq}} + \lambda_{\text{ret}} \Delta r_t - \lambda_{\text{cost}} c(s_t))$.
  3. **`Oracle-Switch` Upper Bound:** Uses hidden ground-truth regime labels to select the ideal arm—strictly for computing controller regret.
- **Experimental Execution Matrix (All $\ge 5$ Seeds, Disjoint Validation Tuning):**
  - **Tier 1 (Fast Diagnostic & Drift Verification):** CSDS, SEA Concepts, Electricity, INSECTS (Abrupt/Gradual/Incremental), Rotated MNIST, Permuted MNIST.
  - **Tier 2 (Deep Visual Continual Learning & Composite Regimes):** Split CIFAR-100 (Class-IL & Task-IL), CIFAR-100-C (Gradual/Abrupt/Recurring corruptions), and Multi-Regime Composite CIFAR-100 Streams (mixing stationary, corruption, class expansion, label noise, real label-swap concept drift, and recurring domains).
- **Exit Gate:** Complete raw telemetry logs for H1, H2, H3, and H4 across all 8 regimes (E1–E8) with zero missing seeds and verified budget parity.

---

### Phase 4: Ablations, Scalability Validation & Statistical Audit (Weeks 11–13)
- **Mandatory Ablation Studies:**
  1. *Controller Components:* Remove BBSD; remove ADWIN; remove Uncertainty Gate; remove Temporal Compute Deferral (`No-Op`); remove Shift-Modulated Regularization; remove Buffer Realignment ($s_5$).
  2. *Budget & Stationary-Fraction Sensitivity:* Sweep $M \in \{0, 200, 500, 2000\}$, $C_{\text{total}} \in \{0.25\times, 0.5\times, 1.0\times, 2.0\times\}$, and stationary stream proportion $\{0\%, 30\%, 60\%\}$ to map exact win/loss phase boundaries.
  3. *DT vs. Bandit Analysis:* Quantify exploration regret vs. rule-brittleness across stream lengths $T$.
- **Conditional Scalability Validation (DomainNet-Mini):**
  - Execute compute-feasible **DomainNet-Mini** (4 domains × 50–100 balanced classes, ResNet-18) comparing the top-performing ADAPTIVE-REASON controller against compute-matched ER, DER++, Online EWC, and AMR-style replay.
- **Statistical Audit:**
  - Execute paired two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction ($\alpha = 0.05$).
  - Explicitly document every falsified sub-claim or neutral regime (e.g., pure homogeneous Class-IL negative control).

---

### Phase 5: Scientific Synthesis, Paper & Portfolio Packaging (Weeks 14–16)
- **Deliverables:**
  1. **Research Paper / Technical Report (LaTeX / PDF, 8–10 pages + Appendix):** Structured to ICML/NeurIPS/CoLLAs standards, including problem formalization, theoretical trade-off discussion, empirical tables with 95% CIs, Pareto frontier plots, ablation tables, and explicit Limitations & Failure Modes section.
  2. **CLEVA-Compass Transparency Report:** Structured summary card reporting all continual learning assumptions (Mundt et al., 2021).
  3. **Reproducible Artifact Package:** One-command scripts (`reproduce_tables.py`, `reproduce_figures.py`), locked `pyproject.toml` / environment spec, YAML configs for every experiment, and automated pytest suite verifying budget accounting and zero data leakage.
  4. **Optional Interactive Inspection Notebook / Analysis UI (Post-Research Only):** Only after all experiments and statistical audits are locked, optionally add a lightweight read-only telemetry explorer to visualize regime switches, shift scores, uncertainty trajectories, and Pareto frontiers for portfolio demonstration.

---

## Risk Register & Scientific Contingencies

| Scientific Risk | Early Detection Point | Pre-Committed Mitigation / Scientific Response |
| :--- | :--- | :--- |
| **Controller overhead $c_{\text{ctrl}}$ erases FLOP savings (refuting H4)** | Phase 2 Gate | Replace costly MC-Dropout / full-batch MMD with single-pass logit entropy + running first/second feature-moment distance; if overhead still dominates, report exact break-even stream stationarity threshold honestly. |
| **Bandit controller suffers excessive exploration regret in short streams** | Phase 3 | Compare warm-started/prior-guided contextual bandit against `ADAPTIVE-REASON-DT`; treat the DT vs. Bandit sample-efficiency trade-off as an explicit empirical finding rather than hiding the weaker controller. |
| **Dual-signal detector confuses high label noise ($\eta = 30\%$) with real concept drift** | Phase 2 / E8 | Incorporate loss-distribution bimodality / small-loss filtering and hysteresis windows; document the exact noise ceiling $\eta_{\max}$ where shift typing remains reliable. |
| **Mid-stream strategy switching destabilizes BatchNorm statistics** | Phase 2 | Benchmark BatchNorm vs. GroupNorm/LayerNorm (following SAR; Niu et al., 2023) and isolate BN-running-stats updates strictly to covariate-shift TTA steps. |
| **Single-GPU compute bottleneck on DomainNet** | Phase 4 | Pre-commit to deterministic **DomainNet-Mini** (4 domains, 50–100 classes) with documented stratification script rather than running an under-seeded or cherry-picked full DomainNet run. |
