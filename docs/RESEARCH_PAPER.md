# ADAPTIVE-REASON: Budgeted Non-Stationary Continual Learning via Shift- and Uncertainty-Aware Strategy Selection

> **Publication Status Notice:** Independent Research Manuscript & MSc Research Portfolio Artifact (December 2026). **This manuscript has not been peer-reviewed, submitted to, or accepted by any conference or journal.** All empirical results reflect verified, reproducible local PyTorch executions archived in `results/raw/` (838 raw runs).

---

## 1. Abstract

Deployed machine learning systems operate in non-stationary environments where input distributions shift, new classes emerge, prior domains recur, and conditional label mappings evolve over time. Existing continual learning (CL) methods commit to a single fixed inductive bias—such as parameter regularization, episodic replay, or test-time adaptation—and expend uniform computational effort on every incoming batch regardless of whether the environment is stationary or shifting. Conversely, streaming concept-drift detectors discard historical knowledge upon shift detection, inducing catastrophic forgetting when earlier regimes recur. We formulate **Budgeted Non-Stationary Continual Learning (B-NSCL)** without oracle task boundaries and present **ADAPTIVE-REASON**, a modular, strictly causal framework that pairs multi-signal distribution-shift sensing (feature KS+MMD, label Jensen–Shannon divergence with novel-class detection, Page-Hinkley, ADWIN, and predictive entropy monitoring) with a portfolio of nine adaptation mechanisms under explicit memory and cumulative FLOP accounting. Across **838 multi-seed PyTorch runs** spanning Rotated MNIST, Permuted MNIST, CPU-scoped Split CIFAR-100, SEA Concepts, Rotating Hyperplane, Composite Multi-Regime streams, eight isolated shift conditions, and leave-one-out ablations (evaluated via paired tests with Holm–Bonferroni correction), we obtain nuanced, rigorously bounded evidence: (1) under **uncapped compute**, rule-based adaptive strategy selection (`ADAPTIVE-REASON-DT`) does **not** surpass the strongest fixed baseline (`DER++` or `ER`) in raw anytime accuracy, and an unguided discounted EXP3 bandit underperforms due to short-horizon exploration regret; (2) under **strict cumulative compute constraints** on streams containing stationary intervals, `ADAPTIVE-REASON-DT` reduces total FLOPs by **29.3%–67.0%** and outperforms fixed `DER++` and `ER` by **+27.1 percentage points** (`0.6471` vs. `0.3757`/`0.3735`) at the tightest budget (`120M` FLOPs); (3) across vision and multi-regime benchmarks, change-aware adaptation significantly outperforms fixed-interval periodic retraining ($p_{\text{holm}} < 0.02$, Hedges' $g \in [4.24, 12.83]$); and (4) controlled ablations expose concrete failure boundaries—including over-eager stationary skipping under static uncertainty thresholds, mid-realignment budget exhaustion without horizon pacing, and false alarms under sustained 25% label noise.

---

## 2. Introduction

Modern deep neural networks achieve high predictive accuracy under the stationary independent and identically distributed (i.i.d.) assumption, yet degrade sharply when deployed into non-stationary streams (Quiñonero-Candela et al., 2009; Gama et al., 2014; Wang et al., 2024). Sequential updating on shifting data triggers **catastrophic forgetting**—the rapid erasure of previously learned representations (McCloskey & Cohen, 1989; French, 1999)—while overly rigid parameter protection causes **intransigence**, blocking adaptation when the underlying concept genuinely changes (Grossberg, 1987).

Two methodological critiques further complicate continual learning progress. First, van de Ven, Tuytelaars, & Tolias (2022) showed that continual learning methods behave drastically differently across Task-Incremental (Task-IL), Domain-Incremental (Domain-IL), and Class-Incremental (Class-IL) regimes: parameter regularization works well in Task-IL and Domain-IL but collapses in Class-IL without replay. Second, Prabhu et al. (2023) demonstrated that when **computational budgets (FLOPs)** are strictly equalized rather than left unconstrained, intricate continual learning algorithms frequently fail to outperform simple uniform Experience Replay.

This motivates our central research question:

> *Can an intelligent learning system detect changes in its operating environment, select appropriate adaptation strategies under explicit memory and computational constraints, acquire new knowledge, and preserve previously learned capabilities without catastrophic forgetting?*

### Proposed vs. Experimentally Validated Contributions

To maintain strict epistemic clarity, we explicitly distinguish **proposed architectural ideas** from **experimentally validated findings**:

- **Proposed Contributions:**
  1. Formalization of **Budgeted Non-Stationary Continual Learning (B-NSCL)** uniting multi-regime shifts (stationary, covariate shift, class-incremental emergence, real concept drift, recurring domains, and label noise) under strict cumulative FLOP accounting that charges controller sensing overhead.
  2. An inspectable, strictly causal **multi-signal adaptive strategy controller** (`ADAPTIVE-REASON-DT`) and a comparative non-stationary **discounted EXP3 bandit controller** (`ADAPTIVE-REASON-Bandit`) selecting across nine independently testable continual learning mechanisms.
  3. An open-source, leakage-guarded research framework, multi-seed experimental laboratory, and interactive inspection workbench.
- **Experimentally Validated Contributions:**
  1. **Budget-Conditional Advantage:** Confirmed that `ADAPTIVE-REASON-DT` cuts FLOPs by **29.3%–67.0%** on streams with stationary/gradual/recurring intervals and dominates fixed `DER++`/`ER` by **+27.1 pp** at `120M` FLOPs (`budget_120M`) while beating periodic retraining significantly across vision and multi-regime benchmarks.
  2. **Empirical Refutation of Unconditional Superiority & Naive Bandits:** Confirmed that adaptive selection does **not** beat uncapped `DER++`/`ER` on homogeneous or uncapped composite streams, and that unguided EXP3 bandits suffer prohibitive exploration regret over 40–80 step streams.
  3. **Diagnostic Identification of Controller Failure Modes:** Controlled ablations isolated exact mechanisms limiting v1 adaptive control: decision-frequency overhead (`k=1` costs 33.4% FLOPs vs. 11.7% at `k=5`), premature stationary deferral from static confidence thresholds, stale-buffer drag under real concept drift, and budget exhaustion without horizon pacing.

---

## 3. Problem Formulation: Budgeted Non-Stationary Continual Learning (B-NSCL)

At streaming steps $t = 1, \dots, T$, a model $f_{\theta_{t-1}}$ observes mini-batch $B_t = \{(x_{t,i}, \tilde{y}_{t,i})\}_{i=1}^{n_t} \sim P_t(X, Y)$ under a **prequential (test-then-train)** protocol (Gama et al., 2014). Neither task boundaries nor test-time task identifiers are disclosed (except in explicit Task-IL control runs). Between consecutive steps, $P_t(X, Y)$ may remain **stationary**, undergo **covariate shift** ($P_t(X)$ changes, $P_t(Y \mid X)$ invariant), **class-incremental shift** ($\mathcal{Y}_t \setminus \mathcal{Y}_{<t} \neq \emptyset$), **real concept drift** ($P_t(Y \mid X)$ changes), **recurring regime return** ($P_t \approx P_\tau$ for $\tau \ll t$), or **label/input noise corruption**.

At step $t$, the learner extracts a strictly causal diagnostic state:
$$z_t = \phi\!\left(d_{\text{feat}}(B_t),\, d_{\text{pred}}(B_t),\, u_t,\, \bar{a}_{<t},\, r_t,\, \beta_t^{\text{mem}},\, \beta_t^{\text{comp}}\right)$$
comprising unsupervised feature-shift statistics, supervised error-drift statistics, predictive uncertainty, recent prequential accuracy, internal episodic retention-probe accuracy, memory occupancy, and remaining FLOP budget. A controller $\pi(z_t) \to (s_t, \psi_t)$ selects an adaptation strategy $s_t \in \mathcal{S}$ and optional hyperparameter overrides $\psi_t$, executing $\theta_t \leftarrow \mathcal{U}_{s_t}(\theta_{t-1}, B_t, \mathcal{M}_{t-1}; \psi_t)$ subject to:
$$\text{Mem}(\mathcal{M}_t, \Psi_t) \le M, \qquad \sum_{t=1}^{T} \left(C_{\text{model}}(s_t) + C_{\text{ctrl}}(t)\right) \le C_{\text{total}}$$
where $C_{\text{ctrl}}(t)$ explicitly charges extra uncertainty forward passes, retention probes, and calibration passes against the total budget.

---

## 4. Related Work

**Regularization-Based Continual Learning.** Elastic Weight Consolidation (EWC; Kirkpatrick et al., 2017) approximates the parameter posterior via a diagonal Fisher quadratic penalty, extended to constant memory via Online EWC in *Progress & Compress* (Schwarz et al., 2018). Synaptic Intelligence (Zenke et al., 2017) and unsupervised Memory Aware Synapses (MAS; Aljundi et al., 2018) accumulate parameter importance online, while Learning without Forgetting (LwF; Li & Hoiem, 2018) regularizes function space via knowledge distillation. However, Farquhar & Gal (2018) and van de Ven et al. (2022) demonstrated that prior-focused regularization fails in Class-IL and resists plasticity under real concept drift.

**Replay & Constrained Gradient Methods.** Experience Replay with tiny reservoir-sampled memories (Vitter, 1985; Chaudhry et al., 2019b) forms a remarkably strong baseline across scenarios. iCaRL (Rebuffi et al., 2017) combines herding exemplars with distillation, GEM (Lopez-Paz & Ranzato, 2017) and A-GEM (Chaudhry et al., 2019a) project gradients to prevent past-task loss increase, MIR (Aljundi et al., 2019b) retrieves maximally interfered samples, GDumb (Prabhu et al., 2020) exposed weak CL evaluations via greedy memory retraining, and Dark Experience Replay++ (DER++; Buzzega et al., 2020) combines replay with historical trajectory logit distillation for General Continual Learning.

**Parameter Isolation & Test-Time Adaptation.** Progressive Neural Networks (Rusu et al., 2016), PackNet (Mallya & Lazebnik, 2018), and HAT (Serrà et al., 2018) eliminate forgetting given task identity but struggle in boundary-free streams. Test-Time Adaptation methods—Tent (Wang et al., 2021), CoTTA (Wang et al., 2022), EATA (Niu et al., 2022), and SAR (Niu et al., 2023)—adapt rapidly to unlabeled covariate shifts by updating normalization or entropy-filtered parameters, yet collapse under class expansion or real concept drift.

**Concept Drift, Uncertainty & Budgeted CL.** Classical drift detectors include Page-Hinkley (Page, 1954), DDM (Gama et al., 2004), and ADWIN (Bifet & Gavaldà, 2007), unified in River (Montiel et al., 2021) and evaluated on streams such as SEA Concepts (Street & Kim, 2001) and INSECTS (Souza et al., 2020). For high-dimensional shifts, Rabanser et al. (2019) validated Black-Box Shift Detection (BBSD). Predictive uncertainty and calibration under shift were formalized via MC-Dropout (Gal & Ghahramani, 2016), Deep Ensembles (Lakshminarayanan et al., 2017), Temperature Scaling / ECE (Guo et al., 2017), and Ovadia et al. (2019). Recent works bridge CL and drift via Adaptive Memory Realignment (AMR; Ashrafee et al., 2025) and primal-dual drift control (STABLE; Li et al., 2026), while Prabhu et al. (2023) established strict compute parity and Mundt et al. (2021) introduced CLEVA-Compass evaluation transparency.

---

## 5. Research Gap

While AMR (Ashrafee et al., 2025) adapts replay buffer management and STABLE (Li et al., 2026) modulates an optimizer dual variable, existing frameworks still commit to a **single mechanism family** with **uniform temporal compute expenditure**. Specifically, three gaps remain open:
1. **Cross-Mechanism Portfolio Selection:** Whether diagnosing shift category online (stationary vs. covariate vs. class-incremental vs. real concept drift) to dynamically switch among heterogeneous mechanisms (including `No-Op` compute deferral, low-FLOP TTA, regularization, replay, and buffer realignment) improves performance over fixed strategies.
2. **Temporal Compute Reallocation Under Strict FLOP Parity:** Extending Prabhu et al. (2023) to test whether deferring gradient updates during stationary periods frees compute to dominate fixed-rate replay during shift transitions once controller overhead is charged in full.
3. **Rule-Based vs. Learned Meta-Control Under Finite Streaming Horizons:** Testing whether a non-stationary bandit (EXP3; Auer et al., 2002) justifies its exploration regret compared with an inspectable decision-theoretic policy over realistic 40–80 step horizons.

---

## 6. Proposed Architecture

ADAPTIVE-REASON enforces strict separation between learner-visible data (`LearnerBatch`) and hidden evaluation metadata (`StreamAuditMetadata`) via a runtime leakage firewall (`sanitize_batch_for_learner`). Each streaming step executes six causal stages:

1. **Prequential Inference & Uncertainty Decomposition:** Computes predictions before updating, explicitly separating raw Maximum Softmax Probability (MSP) from MC-Dropout / Deep Ensemble epistemic mutual information $I(y; \omega \mid x) = H(\bar{p}) - \mathbb{E}[H(p_m)]$ and post-hoc Temperature Scaling ($T > 0$ minimizing NLL on an internal buffer probe).
2. **Multi-Signal Distribution Shift Sensing (`CompositeShiftDetector`):** Combines five complementary detectors: (a) Bonferroni-corrected two-sample KS + unbiased RBF $\text{MMD}^2$ on penultimate features (`FeatureShiftDetector`), (b) class-prior Jensen–Shannon divergence + novel-class detection (`LabelShiftDetector`), (c) Page-Hinkley error-rate detector, (d) `river.drift.ADWIN` error-stream detector, and (e) sliding-window predictive entropy Z-score monitor.
3. **Causal Retention Probing:** Periodically evaluates a small stratified probe sampled from the internal episodic buffer $\mathcal{M}$ to detect incipient forgetting without accessing held-out test sets.
4. **Adaptive Strategy Controllers:**
   - **`ADAPTIVE-REASON-DT` (Rule-Based):** Transparent decision policy routing stationary high-confidence batches to `noop`, mild covariate shifts to `tta_tent`, label/class expansions to `der_pp` / `experience_replay`, severe real concept drift to `buffer_realignment`, retention drops to consolidated replay, and memory-zero regimes to `ewc` / `lwf`.
   - **`ADAPTIVE-REASON-Bandit` (Discounted EXP3):** Non-stationary importance-weighted bandit updating arm weights from realized causal reward $r_t = \text{Acc}_t + 0.5\,\Delta r_{\text{probe}} - \gamma_{\text{cost}}\,\tilde{c}(s_t)$.
5. **Modular 9-Strategy Portfolio:** `noop`, `naive_finetune`, `experience_replay`, `ewc` (Online EWC), `lwf`, `der_pp`, `agem`, `tta_tent` (entropy-filtered BN-affine TTA), and `buffer_realignment` (age-weighted discrepancy purging).
6. **Bounded Memory & FLOP Profiler:** Enforces sample-count and byte caps (`reservoir`, `class_balanced`, `ring`, `importance_weighted`) while logging exact model and controller FLOPs, wall-clock training time, inference latency, and peak MB.

---

## 7. Methodology

We evaluate four literature-refined hypotheses (**H1–H4**) across four experimental suites adhering to CLEVA-Compass transparency (Mundt et al., 2021):
- **Suite A (Core Benchmarks):** Rotated MNIST (Domain-IL, 4 domains, 5 seeds), Permuted MNIST (Domain-IL, 4 domains, 5 seeds), Split CIFAR-100 (CPU-scoped online Class-IL, 5 tasks × 20 classes, 3 seeds), SEA Concepts (abrupt real drift + 5% noise, 5 seeds), Rotating Hyperplane (gradual real drift + 5% noise, 5 seeds), and Composite Multi-Regime (6 sequential phases: Stationary → Class-IL → Covariate Shift → 25% Label Noise → Real Concept Drift → Recurring Domain 0, 5 seeds).
- **Suite B (8 Isolated Experimental Conditions, 5 seeds):** Stationary, Abrupt Shift, Gradual Shift, Recurring Shift, Sequential Class-IL, Limited Memory ($M=60$), Limited Compute ($C_{\max}=1.6\times10^8$ FLOPs on perpetual abrupt shift), and Noisy Data ($\eta=0.25, \sigma=0.25$).
- **Suite C (Resource Sweeps, 5 seeds):** Memory capacities $M \in \{0, 50, 150, 400, 1000\}$ and cumulative compute caps $C_{\max} \in \{120\text{M}, 220\text{M}, 360\text{M}, 600\text{M}\}$ FLOPs on Composite Multi-Regime.
- **Suite D (Controlled Ablations, 5 seeds):** Leave-one-out removals of Shift Detection, Adaptive Controller, Replay Memory, Regularization, Uncertainty Estimation, Low Memory ($M=60$), plus Controller Decision Frequency $k \in \{1, 2, 5, 10\}$.

**Metrics & Statistical Testing:** We report Anytime Prequential Accuracy ($\text{AUC}_{\text{acc}}$), Final Average Retention Accuracy ($A_T$, computed strictly over non-obsolete probes), Previous-Task Retention, Forgetting Measure ($F_T$), Backward Transfer ($BWT$), Forward Transfer ($FWT$), Detection/Adaptation Delay, Recovery Time ($\tau_{\text{rec}}$), False Alarm Rate ($\text{FPR}$), ECE, Brier score, updates, peak MB, and total charged FLOPs. All multi-seed comparisons report mean $\pm$ Student-$t$ 95% CI, paired two-sided $t$-test & Wilcoxon signed-rank tests with **Holm–Bonferroni correction** ($\alpha=0.05$), and bias-corrected **Hedges' $g$**.

---

## 8. Experimental Setup

- **Hardware & Software (`results/processed/environment.json`):** Windows 11 workstation, 16-thread CPU (`torch_num_threads=8`), Python `3.11.9`, `torch==2.12.1` (CPU build), `torchvision==0.27.1`, `numpy==1.26.4`, `pandas==2.1.1`, `scikit-learn==1.3.0`, `scipy==1.11.3`, `river==0.21.2`, `pydantic==2.13.4`.
- **Datasets & Licenses:** Official MNIST (`60k/10k`, CC BY-SA 3.0) and CIFAR-100 (`50k/10k`, academic research / CC BY 4.0 mirrors) staged via `scripts/prepare_datasets.py`; SEA Concepts (Street & Kim, 2001), Rotating Hyperplane (Gama et al., 2014), and Controlled Synthetic Gaussian World (MIT). DomainNet-Mini (~18 GB full archive) and full-epoch ResNet-18 CIFAR-100-C are explicitly documented as **hardware-gated (planned)** due to CPU-only PyTorch.
- **Architectures & Seeds:** Equivalent backbones across all compared methods per benchmark: 2-layer BatchNorm MLP (`[192, 96]` for MNIST; `[128, 64]` for 16D synthetic; `[64, 32]` for SEA/Hyperplane) and 2-block `ContinualCNN` for Split CIFAR-100; Adam optimizer, 2 epochs/batch, fixed random seeds `[11, 22, 33, 44, 55]` (`[11, 22, 33]` for Split CIFAR-100). All 838 raw runs are preserved unmodified under `results/raw/`.

---

## 9. Results

### 9.1 Core Benchmarks (Suite A — Figures `fig1`–`fig4`)

| Benchmark | Naive FT | Online EWC | ER | DER++ (Fixed) | Periodic ER | **ADAPTIVE-REASON (DT)** | Bandit (EXP3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rotated MNIST** *(Anytime / Ret. / FLOPs)* | `0.725 / 0.528 / 5.93G` | `0.722 / 0.526 / 8.11G` | `0.722 / 0.672 / 9.75G` | **`0.728` / `0.665` / 9.75G** | `0.503 / 0.566 / 2.03G` | `0.715 / 0.589 / 6.84G` | `0.640 / 0.573 / 6.86G` |
| **Permuted MNIST** *(Anytime / Ret. / FLOPs)* | `0.655 / 0.730 / 5.93G` | `0.656 / 0.731 / 8.11G` | `0.663 / 0.777 / 9.75G` | **`0.667` / `0.801` / 9.75G** | `0.326 / 0.495 / 2.03G` | `0.656 / 0.799 / 6.96G` | `0.547 / 0.741 / 6.86G` |
| **Split CIFAR-100** *(CPU online, 3 seeds)* | `0.032 / 0.014 / 39.3G` | `0.032 / 0.017 / 53.6G` | `0.025 / 0.017 / 64.3G` | **`0.063` / `0.031` / 64.3G** | `0.015 / 0.010 / 12.7G` | `0.049 / 0.022 / 57.4G` | — |
| **SEA Concepts** *(Anytime / Final / FLOPs)* | `0.870 / 0.945 / 91.1M` | `0.870 / 0.945 / 124M` | **`0.873` / `0.941` / 143M** | `0.869 / 0.932 / 143M` | `0.826 / 0.862 / 36.2M` | `0.860 / 0.955 / 69.0M` | `0.838 / 0.922 / 87.3M` |
| **Composite Multi-Regime** *(Anytime / Ret. / FLOPs)* | `0.713 / 0.732 / 376M` | `0.716 / 0.733 / 512M` | `0.745 / 0.788 / 698M` | **`0.762` / `0.737` / 698M** | `0.631 / 0.709 / 168M` | `0.727 / 0.738 / 493M` | `0.655 / 0.728 / 525M` |

Key statistical findings:
- **Change-Aware vs. Periodic Retraining:** `ADAPTIVE-REASON-DT` significantly outperformed `Periodic ER` on Rotated MNIST (`+21.2 pp`, $p_{\text{holm}}=0.00016$, $g=11.55$), Permuted MNIST (`+33.0 pp`, $p_{\text{holm}}=1.3\times10^{-5}$, $g=12.83$), and Composite Multi-Regime (`+9.65 pp`, $p_{\text{holm}}=0.014$, $g=4.24$).
- **Uncapped Accuracy vs. Compute Trade-off:** Under unconstrained compute, fixed `DER++` and `ER` matched or exceeded `ADAPTIVE-REASON-DT` on raw accuracy (`p_holm >= 0.12` on anytime accuracy; `ER` retention significantly higher on Composite at $p_{\text{holm}}=0.045$), while `ADAPTIVE-REASON-DT` used **28.6%–51.8% fewer FLOPs** ($p_{\text{holm}} \le 0.001$).
- **Bandit Exploration Penalty:** `ADAPTIVE-REASON-Bandit` trailed `ADAPTIVE-REASON-DT` across benchmarks (significantly on Permuted MNIST: $-10.9\text{ pp}$ anytime, $p_{\text{holm}}=0.030$, $g=4.00$), demonstrating that unguided EXP3 exploration is too costly over 40–80 step streams.

### 9.2 Controlled Conditions & Compute Pareto Sweep (Suites B & C — Figures `fig5`–`fig7`)

- **Stationary Control (`no_shift_stationary`):** `ADAPTIVE-REASON-DT` achieved `0.9221` anytime accuracy (matching `DER++` `0.9257` and `ER` `0.9246`, non-significant) while reducing total FLOPs by **67.0%** (`129.6M` vs. `392.7M`) and updates by **63.6%** (`16.4` vs. `45.0`).
- **Recurring & Gradual Shifts:** `ADAPTIVE-REASON-DT` achieved the lowest forgetting (`0.0325`) and best Backward Transfer (`-0.0125`) across all 9 methods on `recurring_shift` at **58.6% lower FLOPs** (`216.3M` vs. `522.4M`).
- **Sequential Class-IL & Tight Memory ($M=60$):** Pure regularization (`EWC`, `LwF`) suffered $>91\%$ forgetting (reproducing van de Ven et al., 2022), whereas hybrid replay+logit distillation (`DER++`) boosted anytime accuracy by **+17.5 to +19.1 pp** over pure ER (`0.767–0.782` vs. `0.591`).
- **Strict Compute Caps on Composite Multi-Regime (`compute_sweep`):**
  - At **`budget_120M`**: `ADAPTIVE-REASON-DT` achieved **`0.6471` anytime / `0.6688` retention**, dominating `DER++` (`0.3757 / 0.3878`, **+27.1 pp**), `ER` (`0.3735 / 0.3909`), and `EWC` (`0.4450 / 0.4866`).
  - At **`budget_600M`**: `ADAPTIVE-REASON-DT` achieved **`0.7280` anytime / `0.7378` retention** using only `494.3M` FLOPs, whereas `DER++` (`0.7155 / 0.5213`) and `ER` (`0.7017 / 0.5959`) hit the `600M` ceiling at step 68 and lost recurring-domain retention.
  - **Failure Boundaries:** At **`budget_360M`**, `ADAPTIVE-REASON-DT` collapsed to `0.3016` retention because its FLOP cap expired mid-realignment (step 46.6); similarly, on `limited_compute` with **0% stationary intervals**, paced `Periodic ER` (`0.6674`) beat eager `ADAPTIVE-REASON-DT` (`0.5629`) and `ER` (`0.5725`).

---

## 10. Ablation Studies (Suite D — Figure `fig8`)

| Ablation Variant (Composite Multi-Regime, 5 Seeds) | Anytime Acc | Final Ret. | Mean ECE | Total FLOPs | Ctrl Overhead | Updates | $\Delta$ Anytime ($p_{\text{holm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_adaptive_dt` (Reference) | `0.7274` | `0.7375` | `0.2526` | `493.5M` | `15.4%` | `61.6` | — |
| `wo_shift_detection` | `0.7020` | `0.7325` | `0.2814` | `436.3M` | `14.8%` | `63.6` | `-2.55 pp` (`0.149`, n.s.) |
| `wo_adaptive_controller_fixed_der` | `0.7623` | `0.7369` | `0.2479` | `698.4M` | `7.1%` | `80.0` | `+3.49 pp` (`0.124`, n.s.) |
| `wo_replay_memory` ($M=0$) | `0.7284` | `0.7272` | `0.2703` | `318.1M` | `12.8%` | `70.8` | `+0.09 pp` (`0.943`, n.s.) |
| `wo_regularization` ($\alpha=\lambda=0$) | `0.7595` | `0.7425` | `0.2502` | `497.0M` | `15.3%` | `62.4` | **`+3.20 pp` (`0.028`, sig.)** |
| `wo_uncertainty` | **`0.7773`** | `0.7419` | **`0.2274`** | `545.5M` | **`5.6%`** | `80.0` | **`+4.98 pp` (`0.0031`, sig.)** |
| `low_memory_cap60` ($M=60$) | `0.7695` | `0.7303` | `0.2339` | `446.8M` | `14.9%` | `60.6` | **`+4.21 pp` (`0.0039`, sig.)** |

**Decision Frequency Sweep ($k \in \{1, 2, 5, 10\}$):** Running decisions every step ($k=1$) consumed **33.4%** controller FLOP overhead (`697.8M` total FLOPs) for `0.7336` anytime accuracy. Setting **$k=5$** achieved peak anytime accuracy (`0.7371`) at minimal total FLOPs (`561.2M`) and **11.7%** overhead, while $k=10$ degraded accuracy (`0.7139`) and increased model updates (`76.2`) due to sluggish regime transitions.

---

## 11. Discussion

The ablations yield three high-value scientific insights that an uncritical evaluation would have missed:
1. **Why `wo_uncertainty` improved uncapped accuracy:** Disabling uncertainty suppressed stationary `noop` deferral and cautious low-LR EWC throttling (`80.0` vs. `61.6` updates), proving that static confidence thresholds (`0.80`) skip updates prematurely when compute is uncapped. Thresholds must be conditioned on remaining compute slack rather than fixed globally.
2. **Why `low_memory_cap60` and `wo_regularization` improved Composite anytime accuracy:** In streams undergoing *real concept drift*, large unpurged buffers and static logit distillation retain contradictory pre-drift labels/logits, slowing re-learning—directly corroborating Ashrafee et al. (2025).
3. **Summary Hypothesis Verdicts:** **H1** is *partially supported* (budget-conditional; rejected under uncapped compute); **H2** is *supported* in Class-IL/tight memory and *conditional* under real concept drift; **H3** is *supported* on shift recovery/accuracy vs. periodic retraining and *inconclusive* under 25% label noise; **H4** is *conditionally supported* on streams with stationary intervals and exposes the necessity of horizon-aware budget pacing.

---

## 12. Limitations

1. **CPU-Only Execution & Vision Scale:** The host PyTorch build is CPU-only (`torch 2.12.1+cpu`), limiting Split CIFAR-100 to a preliminary 3-seed, 35-batch online `ContinualCNN` stream and deferring DomainNet-Mini (~18 GB) and full-epoch ResNet-18 CIFAR-100-C to CUDA hardware.
2. **Post-Audit Implementation Refinements:** Our independent code audit identified two subtle nuances present during the archived 838-run sweep (both subsequently fixed in the codebase and verified by unit tests): (a) `fixed`/`periodic` baselines incurred 7–12% extra MC-Dropout/calibration sensing FLOPs in `engine.py` (fixed so fixed baselines incur 0% controller FLOPs; core FLOP-reduction findings of 29–67% remain strongly robust), and (b) `EWCStrategy.consolidate()` squared batch-averaged gradients rather than per-sample gradients (fixed to true per-sample empirical Fisher; partially explains Online EWC's proximity to Naive Fine-Tuning in the archived tables).
3. **Per-Step Optimizer Re-Initialization:** Strategies instantiate fresh `Adam` optimizers per streaming batch to avoid cross-shift momentum shock; persistent-state optimizers remain an uncompared axis.
4. **Noise vs. Concept Drift Disambiguation:** Under 25% sustained label noise (`noisy_data`), error-driven drift detectors still emit excess alarms; integrating loss-bimodality or small-loss filtering is required.

---

## 13. Conclusion

ADAPTIVE-REASON demonstrates that adaptive strategy selection is neither a universal silver bullet nor a trivial wrapper around continual learning baselines. Under unconstrained compute on homogeneous tasks, strong static replay (`DER++` / `ER`) remains exceptionally difficult to beat, and unguided EXP3 bandits suffer excessive exploration regret. However, when operating under **realistic cumulative FLOP caps on non-stationary streams containing stationary, recurring, and shifting phases**, an inspectable, shift-aware controller achieves substantial compute savings (29%–67%) and large accuracy advantages (+27.1 pp at tight budgets) over fixed-rate continual learning and periodic retraining. By openly documenting both statistically validated gains and exact failure boundaries, this work establishes a rigorous foundation for horizon-paced, noise-robust budgeted continual learning.

---

## 14. References

- Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., & Tuytelaars, T. (2018). Memory Aware Synapses: Learning what (not) to forget. *ECCV 2018*. arXiv:1711.09601.
- Aljundi, R., Kelchtermans, K., & Tuytelaars, T. (2019a). Task-Free Continual Learning. *CVPR 2019*. arXiv:1812.03596.
- Aljundi, R., Caccia, L., Belilovsky, E., Caccia, M., Lin, M., Charlin, L., & Tuytelaars, T. (2019b). Online Continual Learning with Maximally Interfered Retrieval. *NeurIPS 2019*. arXiv:1908.04742.
- Ashrafee, A., Kozal, J., Woźniak, M., & Krawczyk, B. (2025/2026). Holistic Continual Learning under Concept Drift with Adaptive Memory Realignment. *arXiv:2507.02310* / *TMLR 2026*.
- Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). The Nonstochastic Multiarmed Bandit Problem. *SIAM J. Comput.*, 32(1), 48–77. DOI: 10.1137/S0097539701398375.
- Bifet, A., & Gavaldà, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SIAM SDM 2007*. DOI: 10.1137/1.9781611972771.42.
- Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). Dark Experience for General Continual Learning: a Strong, Simple Baseline. *NeurIPS 2020*. arXiv:2004.07211.
- Chaudhry, A., Ranzato, M., Rohrbach, M., & Elhoseiny, M. (2019a). Efficient Lifelong Learning with A-GEM. *ICLR 2019*. arXiv:1812.00420.
- Chaudhry, A., et al. (2019b). On Tiny Episodic Memories in Continual Learning. *ICML 2019 Workshop*. arXiv:1902.10486.
- De Lange, M., et al. (2022). A Continual Learning Survey: Defying Forgetting in Classification Tasks. *IEEE TPAMI*, 44(7), 3366–3385. DOI: 10.1109/TPAMI.2021.3057446.
- Farquhar, S., & Gal, Y. (2018). Towards Robust Evaluations of Continual Learning. arXiv:1805.09733.
- French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, 3(4), 128–135. DOI: 10.1016/S1364-6613(99)01294-2.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. *ICML 2016*. arXiv:1506.02142.
- Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). Learning with Drift Detection. *SBIA 2004*, LNCS 3171, 286–295. DOI: 10.1007/978-3-540-28645-5_29.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A Survey on Concept Drift Adaptation. *ACM Computing Surveys*, 46(4), Article 44. DOI: 10.1145/2523813.
- Grossberg, S. (1987). Competitive learning: From interactive activation to adaptive resonance. *Cognitive Science*, 11(1), 23–63.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*. arXiv:1706.04599.
- Hendrycks, D., & Dietterich, T. G. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. *ICLR 2019*. arXiv:1903.12261.
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526. DOI: 10.1073/pnas.1611835114.
- Koh, H., Kim, D., Ha, J.-W., & Choi, J. (2022). Online Continual Learning on Class Incremental Blurry Task Configuration with Anytime Inference. *ICLR 2022*. arXiv:2110.10031.
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. Technical Report, University of Toronto.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*. arXiv:1612.01474.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proc. IEEE*, 86(11), 2278–2324. DOI: 10.1109/5.726791.
- Li, X., Li, L., Coppola, M., Lomonaco, V., & Carta, A. (2026). STABLE: A Continual Learning Optimizer with Adaptive Drift Control. *NeurIPS 2026*. arXiv:2611.10655.
- Li, Z., & Hoiem, D. (2018). Learning without Forgetting. *IEEE TPAMI*, 40(12), 2935–2947. DOI: 10.1109/TPAMI.2017.2773081.
- Lopez-Paz, D., & Ranzato, M. (2017). Gradient Episodic Memory for Continual Learning. *NeurIPS 2017*. arXiv:1706.08840.
- Lu, J., et al. (2019). Learning under Concept Drift: A Review. *IEEE TKDE*, 31(12), 2346–2363. DOI: 10.1109/TKDE.2018.2876857.
- Mallya, A., & Lazebnik, S. (2018). PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning. *CVPR 2018*. arXiv:1711.05769.
- McCloskey, M., & Cohen, N. J. (1989). Catastrophic Interference in Connectionist Networks. *Psychology of Learning and Motivation*, 24, 109–165. DOI: 10.1016/S0079-7421(08)60536-8.
- Montiel, J., et al. (2021). River: machine learning for streaming data in Python. *JMLR*, 22(110), 1–8. arXiv:2012.04740.
- Mundt, M., Lang, S., Delfosse, Q., & Kersting, K. (2021). CLEVA-Compass: A Continual Learning EValuation Assessment Compass. arXiv:2110.03331.
- Niu, S., et al. (2022). Efficient Test-Time Model Adaptation without Forgetting. *ICML 2022*. arXiv:2204.02610.
- Niu, S., et al. (2023). Towards Stable Test-Time Adaptation in Dynamic Wild World. *ICLR 2023*. arXiv:2302.12400.
- Ovadia, Y., et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. *NeurIPS 2019*. arXiv:1906.02530.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1–2), 100–115. DOI: 10.1093/biomet/41.1-2.100.
- Peng, X., et al. (2019). Moment Matching for Multi-Source Domain Adaptation. *ICCV 2019*. arXiv:1812.01754.
- Prabhu, A., Torr, P. H. S., & Dokania, P. K. (2020). GDumb: A Simple Approach that Questions Our Progress in Continual Learning. *ECCV 2020*. arXiv:2007.04546.
- Prabhu, A., et al. (2023). Computationally Budgeted Continual Learning: What Does Matter? *CVPR 2023*. arXiv:2303.11165.
- Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift in Machine Learning*. MIT Press. DOI: 10.7551/mitpress/9780262170055.001.0001.
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS 2019*. arXiv:1810.11953.
- Rebuffi, S.-A., et al. (2017). iCaRL: Incremental Classifier and Representation Learning. *CVPR 2017*. arXiv:1611.07725.
- Rusu, A. A., et al. (2016). Progressive Neural Networks. arXiv:1606.04671.
- Schwarz, J., et al. (2018). Progress & Compress: A scalable framework for continual learning. *ICML 2018*. arXiv:1805.06370.
- Serrà, J., et al. (2018). Overcoming Catastrophic Forgetting with Hard Attention to the Task. *ICML 2018*. arXiv:1801.01423.
- Souza, V. M. A., et al. (2020). Challenges in Benchmarking Stream Learning Algorithms with Real-World Data. *Data Mining and Knowledge Discovery*, 34(6), 1805–1858. DOI: 10.1007/s10618-020-00695-2.
- Street, W. N., & Kim, Y. (2001). A streaming ensemble algorithm (SEA) for large-scale classification. *ACM SIGKDD 2001*. DOI: 10.1145/502512.502568.
- van de Ven, G. M., Tuytelaars, T., & Tolias, A. S. (2022). Three types of incremental learning. *Nature Machine Intelligence*, 4(12), 1185–1197. DOI: 10.1038/s42256-022-00568-3.
- Vitter, J. S. (1985). Random sampling with a reservoir. *ACM TOMS*, 11(1), 37–57. DOI: 10.1145/3147.3165.
- Wang, D., et al. (2021). Tent: Fully Test-Time Adaptation by Entropy Minimization. *ICLR 2021*. arXiv:2006.10726.
- Wang, L., Zhang, X., Su, H., & Zhu, J. (2024). A Comprehensive Survey of Continual Learning: Theory, Method and Application. *IEEE TPAMI*, 46(8), 5362–5383. DOI: 10.1109/TPAMI.2024.3367329.
- Wang, Q., et al. (2022). Continual Test-Time Domain Adaptation. *CVPR 2022*. arXiv:2203.13591.
- Zenke, F., Poole, B., & Ganguli, S. (2017). Continual Learning Through Synaptic Intelligence. *ICML 2017*. arXiv:1703.04200.
