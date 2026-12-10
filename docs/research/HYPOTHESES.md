# ADAPTIVE-REASON: Refined Research Hypotheses and Falsification Plan

This document refines the four initial research hypotheses (H1–H4) in light of verified continual learning, concept drift, uncertainty estimation, and budgeted learning literature. Each hypothesis is formulated with **explicit scope conditions, operational metrics, null hypotheses ($H_0$), and falsification criteria**.

---

## 1. Literature-Driven Refinement Overview

Prior literature imposes four critical constraints that reshape naive versions of H1–H4 into scientifically defensible claims:

1. **Homogeneous vs. Heterogeneous Streams (van de Ven et al., 2022; Mai et al., 2022):** On a purely homogeneous Class-IL benchmark (e.g., standard Split CIFAR-100 with fixed compute per step), a well-tuned single strategy like DER++ or ER may already be near-optimal; any controller overhead could slightly *reduce* final accuracy. Therefore, **H1** must distinguish *multi-regime non-stationary streams* (where adaptive switching is hypothesized to win) from *single-regime negative controls* (where overhead must remain tightly bounded).
2. **Negative Interference Under Real Concept Drift (Ashrafee et al., 2025):** Static coupling of replay + regularization (e.g., fixed-weight DER++ or ER+EWC) reduces forgetting on stationary-concept Class-IL/Domain-IL, but *harms* plasticity when $P_t(Y \mid X)$ shifts. Therefore, **H2** refines hybrid replay+regularization to be **shift-modulated** rather than static.
3. **False Alarms Under Label Noise & Benign Shift (Rabanser et al., 2019; Niu et al., 2023):** Error-only drift detectors trigger excessive false adaptations during label-noise bursts, whereas naive entropy-based TTA collapses under small/imbalanced batches. Therefore, **H3** specifies **dual-signal change awareness** (feature shift + uncertainty/loss drift) and tests recovery *alongside* false-alarm rate and calibration error.
4. **Strict Total-FLOP Parity (Prabhu et al., 2023):** Budgeted continual learning showed that complex algorithms lose to uniform ER when compute is equalized. Therefore, **H4** mandates charging **100% of controller sensing, probing, and selection FLOPs** against the same cumulative budget $C_{\text{total}}$ granted to fixed baselines.

---

## 2. Formalized Hypotheses (H1–H4)

---

### Hypothesis H1: Regime-Aware Adaptive Strategy Selection

- **Refined Statement:**  
  *Across heterogeneous non-stationary streams containing transitions between stationary intervals, covariate shifts, class-incremental expansions, recurring domains, and real concept drift, a shift- and uncertainty-conditioned adaptive strategy controller (ADAPTIVE-REASON) achieves significantly higher Anytime Average Accuracy ($\text{AUC}_{\text{acc}}$) and higher Worst-Regime Accuracy than every individual fixed strategy in its portfolio (EWC, LwF, ER, A-GEM, DER++, TTA/Tent, Fine-Tuning) under equalized memory ($M$) and cumulative compute ($C_{\text{total}}$) budgets—while incurring no more than a minor bounded accuracy penalty ($\le 1.5\%$ absolute) on homogeneous single-regime control streams.*

- **Null Hypothesis ($H_{0,1}$):**  
  Across multi-regime non-stationary streams under matched $(M, C_{\text{total}})$, the adaptive controller's $\text{AUC}_{\text{acc}}$ and Worst-Regime Accuracy are less than or equal to the best single fixed baseline (specifically compute-matched ER or DER++).

- **Theoretical Rationale:**  
  No single inductive bias is minimax-optimal across conflicting distributional regimes (van de Ven et al., 2022; Niu et al., 2023; Ashrafee et al., 2025). Dynamic selection allows the learner to match mechanism inductive bias to the active regime (e.g., TTA under mild covariate shift, hybrid replay+regularization under Class-IL, buffer realignment under real concept drift, and `No-Op` during stationary phases).

- **Key Independent Variables:** Controller type (`Fixed baselines` vs. `ADAPTIVE-REASON-DT` vs. `ADAPTIVE-REASON-Bandit` vs. `Oracle-Switch` upper bound); Stream composition (`Multi-regime` vs. `Single-regime negative controls`).
- **Primary Metrics:** $\text{AUC}_{\text{acc}}$ (Anytime Prequential Accuracy), Worst-Regime Accuracy, Final Retention Accuracy ($A_T$), Regret relative to Oracle-Switch.
- **Falsification Criterion:** H1 is **refuted** if, across $\ge 5$ random seeds on multi-regime benchmarks, ADAPTIVE-REASON fails to beat the strongest single fixed baseline with statistical significance ($p < 0.05$, Holm–Bonferroni corrected), OR if controller mis-selections cause worse worst-regime collapse than static DER++/ER.

---

### Hypothesis H2: Shift-Modulated Coupling of Replay and Regularization

- **Refined Statement:**  
  *Conditionally coupling episodic replay with functional/parameter regularization (logit distillation as in DER++ or Online EWC/MAS importance penalties)—where regularization weight $\lambda_t$ is scaled down upon detected real concept drift and up during stationary, covariate-shift, or class-incremental regimes—significantly reduces Average Forgetting ($F$) and improves Backward Transfer ($BWT$) compared with standalone replay (ER) and standalone regularization (Online EWC, LwF) under small-to-moderate memory budgets ($M \in \{200, 500\}$), without suffering the post-drift plasticity collapse exhibited by unmodulated static-weight hybrids.*

- **Null Hypothesis ($H_{0,2}$):**  
  Shift-modulated replay+regularization yields no statistically significant improvement in the joint $(F, \text{Post-Drift Plasticity})$ trade-off over either standalone ER or static-weight DER++ / ER+EWC at matched $(M, C_{\text{total}})$.

- **Theoretical Rationale:**  
  Tiny episodic buffers suffer from overfitting to stored exemplars (Chaudhry et al., 2019b), which functional logit distillation (Buzzega et al., 2020) and synaptic consolidation (Kirkpatrick et al., 2017; Aljundi et al., 2018) stabilize. However, when $P_t(Y \mid X)$ undergoes real concept drift, preserving old logits or Fisher-locked parameters enforces *obsolete* decision boundaries. Modulating $\lambda_t$ via shift diagnostics resolves this conflict.

- **Key Ablations:**
  1. Pure Regularization (Online EWC, LwF)
  2. Pure Replay (ER, A-GEM)
  3. Static Hybrid (DER++ with fixed $\alpha, \beta$; ER + fixed Online EWC)
  4. Shift-Modulated Hybrid (adaptive $\lambda_t$ + selective stale-exemplar down-weighting)
- **Primary Metrics:** Average Forgetting ($F$), Backward Transfer ($BWT$), Forward Transfer / New-Task Plasticity ($FWT$ / post-drift accuracy), and Buffer-Size Sensitivity across $M \in \{100, 200, 500, 2000\}$.
- **Falsification Criterion:** H2 is **refuted** if static DER++ matches or dominates shift-modulated coupling on both retention ($F$) and real-drift plasticity, or if modulating regularization induces higher forgetting on recurring regimes than static replay.

---

### Hypothesis H3: Change-Aware Triggered Adaptation vs. Periodic Retraining

- **Refined Statement:**  
  *Triggering adaptation via a dual-signal change detector (combining unsupervised BBSD feature/logit shift with supervised ADWIN/Page-Hinkley error drift and epistemic uncertainty gating) achieves significantly shorter Post-Shift Recovery Time ($\tau_{\text{rec}}$) and higher cumulative prequential accuracy after abrupt and gradual shifts than fixed-interval periodic retraining at equalized total update FLOPs, while maintaining a bounded False Alarm Rate ($\text{FPR} \le 5\%$) on stationary and label-noisy control streams.*

- **Null Hypothesis ($H_{0,3}$):**  
  Dual-signal change-aware triggering does not achieve faster $\tau_{\text{rec}}$ or higher post-shift accuracy than periodic retraining at matched cumulative FLOPs, OR it achieves faster recovery only by incurring an unacceptably high False Alarm Rate ($\text{FPR} > 5\%$) under stationary or noisy streams.

- **Theoretical Rationale:**  
  Periodic retraining with period $P$ suffers an irreducible expected detection lag of $P/2$ batches after an abrupt shift, while wasting full retraining compute when the stream is stationary. Conversely, single-signal error detectors suffer false triggers under transient label noise. Dual-signal gating exploits the asymmetry between representation shift ($d_{\text{feat}}$), epistemic uncertainty ($u_t$), and label error ($d_{\text{pred}}$) (Rabanser et al., 2019; Ovadia et al., 2019; Bifet & Gavaldà, 2007).

- **Key Comparisons:**
  1. Periodic retraining / periodic replay sweeps at matched total FLOPs (periods $P \in \{5, 10, 25, 50\}$ batches)
  2. Single-signal error trigger (ADWIN only; Page-Hinkley only)
  3. Single-signal unsupervised trigger (BBSD only; Entropy only)
  4. Dual-signal uncertainty-gated trigger (ADAPTIVE-REASON)
- **Primary Metrics:** Detection Delay ($\Delta t_{\text{det}}$), Post-Shift Recovery Time ($\tau_{\text{rec}}$ to recover within $2\%$ of oracle accuracy), False Alarm Rate ($\text{FPR}$ on stationary and noisy streams), Expected Calibration Error ($\text{ECE}$), and Total Update FLOPs.
- **Falsification Criterion:** H3 is **refuted** if periodic retraining matches $\tau_{\text{rec}}$ at the same cumulative FLOPs, OR if dual-signal detection fails to outperform single-signal ADWIN on noisy streams ($\eta \in \{10\%, 20\%\}$), OR if $\text{FPR} > 5\%$ on stationary controls.

---

### Hypothesis H4: Resource-Constrained Pareto Efficiency Under Strict Budget Parity

- **Refined Statement:**  
  *Under strict simultaneous memory ($M$) and cumulative compute ($C_{\text{total}}$) constraints—explicitly charging all detector, uncertainty, probe, and controller FLOPs to $C_{\text{total}}$—budget-aware temporal compute reallocation (deferring updates via `No-Op`/lightweight TTA during verified stationary phases and investing saved FLOPs into replay/consolidation during shift transitions) strictly dominates fixed-rate compute-matched baselines (ER, A-GEM, DER++, GDumb) along the multi-objective (Anytime Accuracy, Retention, Cumulative FLOPs) Pareto frontier on streams containing $\ge 30\%$ stationary or mildly shifted intervals.*

- **Null Hypothesis ($H_{0,4}$):**  
  Once controller overhead $c_{\text{ctrl}}$ is charged against $C_{\text{total}}$, budget-aware adaptive allocation is Pareto-dominated by or statistically indistinguishable from uniform-rate compute-budgeted ER (Prabhu et al., 2023) or DER++.

- **Theoretical Rationale:**  
  Prabhu et al. (2023) demonstrated that compute is often the true binding constraint in continual learning. When streams are not perpetually shifting at every single batch, uniform-rate replay misallocates scarce gradient steps to redundant stationary data. Temporal budget reallocation converts idle stationary compute into deeper recovery updates during high-surprise shift windows—provided $c_{\text{ctrl}}$ stays strictly below the compute saved by skipping stationary updates.

- **Key Budget Sweeps:**
  - Memory cap $M \in \{0, 200, 500, 2000\}$ exemplars (with auxiliary state memory explicitly counted in MB)
  - Compute cap $C_{\text{total}} \in \{0.25\times, 0.5\times, 1.0\times, 2.0\times\}$ relative to single-pass online SGD baseline FLOPs
  - Stationary-fraction sensitivity sweep: $\{0\%, 30\%, 60\%\}$ stationary duration within the stream (explicitly identifying the break-even threshold where H4 ceases to hold!)
- **Primary Metrics:** Pareto Hypervolume Indicator over $(\text{AUC}_{\text{acc}}, A_T, -C_{\text{used}})$, Accuracy per GFLOP, Peak RAM/VRAM footprint (MB), and Controller Overhead Ratio $\sum c_{\text{ctrl}} / C_{\text{total}}$.
- **Falsification Criterion:** H4 is **refuted** if controller overhead exceeds compute saved (yielding $\sum c_{\text{ctrl}} / C_{\text{total}} > 15\%$ without commensurate accuracy gains), OR if compute-equalized uniform ER / DER++ achieves higher or equal Pareto hypervolume across the tested budget grid.

---

## 3. Statistical Verification and Reporting Standards

To ensure academic rigor suitable for top-tier ML venues and MSc thesis evaluation:

1. **Multi-Seed Replication:** Every experiment runs across **$N \ge 5$ independent random seeds** (controlling data ordering, initialization, reservoir sampling, and synthetic drift generation). Results report **mean $\pm$ 95% confidence interval** (or median and IQR for skewed latency metrics like $\tau_{\text{rec}}$).
2. **Hypothesis Testing:** Pairwise comparisons against the strongest baseline use the **two-sided Wilcoxon signed-rank test** (or paired $t$-test when normality holds via Shapiro–Wilk) with **Holm–Bonferroni correction** across multiple comparisons ($\alpha = 0.05$).
3. **Hyperparameter Fairness:** Following Chaudhry et al. (2019a), hyperparameters for **both** baselines and ADAPTIVE-REASON are tuned strictly on a small, disjoint validation stream (or validation task prefix) and frozen before evaluating on test streams—preventing data leakage and unfair baseline under-tuning.
4. **Negative-Result Commitment:** If any hypothesis is falsified in specific regimes (for instance, if H1 or H4 fails on 0%-stationary streams or tiny $T$), that boundary condition will be reported transparently as a primary scientific finding rather than hidden via post-hoc tuning.
