# ADAPTIVE-REASON: Core System Architecture & Mathematical Formulations

This document specifies the implemented software architecture, causal data-flow invariants, mathematical formulations of every continual learning strategy and evaluation metric, and known limitations of the Phase 2 core engine.

---

## 1. High-Level Architectural Flow

```
DataStreamEngine (Stationary | Abrupt | Gradual | Recurring | Class-IL | Domain-IL | Task-IL | Composite)
       │
       ├──► StreamAuditMetadata (PRIVATE — routed strictly to EvaluationEngine)
       │
       └──► LearnerBatch ──► Leakage Firewall (sanitize_batch_for_learner)
                                  │
                                  ▼
                 [1] Prequential Inference & UncertaintyEstimator
                     (Raw MSP vs. MC-Dropout / Ensemble Epistemic MI + Temperature Scaling)
                                  │
                                  ▼
                 [2] CompositeShiftDetector
                     (Feature KS+MMD | Label JS+NovelClass | Page-Hinkley | River ADWIN | Entropy Z-Score)
                                  │
                                  ▼
                 [3] Causal Retention Probe (Stratified Slice of Bounded Replay Buffer)
                                  │
                                  ▼
                 [4] Adaptive Strategy Controller (Rule-Based DT | Budgeted EXP3 Bandit | Fixed | Periodic)
                     Observes strictly causal ControllerState -> Logs ControllerDecision + Justification
                                  │
                                  ▼
                 [5] Selected Continual Learning Strategy
                     (No-Op | Fine-Tune | ER | Online EWC | LwF | DER++ | A-GEM | Tent/EATA | Buffer Realignment)
                                  │
                                  ▼
                 [6] Bounded ExperienceReplayBuffer + ResourceMonitor + EvaluationEngine
```

---

## 2. Causality & Anti-Leakage Invariants

1. **Task-Label Isolation (`streams/leakage.py`):** Every step emitted by `DataStreamEngine` wraps the learner-visible `LearnerBatch` separately from `StreamAuditMetadata`. In all task-free regimes (`stationary`, `abrupt`, `gradual`, `recurring`, `class_il`, `domain_il`, `composite`), `sanitize_batch_for_learner(..., allow_task_id=False)` verifies `task_id is None` and raises `TaskLeakageError` upon violation.
2. **Prequential Order (`adaptation/engine.py`):** Inference, predictive uncertainty, and shift detection always execute *before* calling `strategy.update(...)` on batch $B_t$.
3. **Causal Controller State (`controller/base.py`):** The controller receives only `ControllerState` constructed from past/current batch telemetry and an internal stratified probe of the episodic replay buffer—never future batches or held-out `EvaluationProbe` test sets.
4. **Honest Compute Accounting (`monitoring/profiler.py`):** Extra MC-Dropout / Ensemble forward passes, retention probe passes, and post-hoc temperature calibration passes are explicitly accumulated into `controller_flops` and charged against `BudgetConfig.max_total_flops`. Following the Prompt 05 algorithm audit (`v0.2.1`), MC-Dropout passes and periodic temperature calibration are strictly gated to adaptive controllers (`rule_based`, `bandit`) so that `fixed` and `periodic` baselines incur exactly `0` controller FLOPs.
5. **Optimizer State Isolation (`continual_learning/strategies.py`):** Each strategy update step instantiates a clean Adam optimizer over the active parameters so that dynamic strategy switches do not inherit corrupted momentum/variance moments from a previous strategy; for parity, fixed baselines follow the same per-step optimizer convention (see `docs/LIMITATIONS.md`).

---

## 3. Mathematical Formulations of Implemented Strategies

Let $f_\theta(x)$ denote network logits, $p_\theta(y \mid x) = \text{softmax}(f_\theta(x))$, incoming batch $B_t = \{(x_i, y_i)\}$, and replay batch $B_{\mathcal{M}} = \{(x'_j, y'_j, z'_j)\}$ sampled from bounded memory $\mathcal{M}$.

1. **No-Op (`noop`):** $\theta_t = \theta_{t-1}$, zero FLOPs.
2. **Naive Fine-Tuning (`naive_finetune`):**
   $$\mathcal{L}_{\text{FT}}(\theta) = \frac{1}{|B_t|} \sum_{(x,y) \in B_t} \ell_{\text{CE}}(f_\theta(x), y)$$
3. **Experience Replay (`experience_replay`, Chaudhry et al., 2019b):**
   $$\mathcal{L}_{\text{ER}}(\theta) = \frac{1}{|B_t| + |B_{\mathcal{M}}|} \sum_{(x,y) \in B_t \cup B_{\mathcal{M}}} \ell_{\text{CE}}(f_\theta(x), y)$$
4. **Online Elastic Weight Consolidation (`ewc`, Kirkpatrick et al., 2017; Schwarz et al., 2018):**
   $$\mathcal{L}_{\text{EWC}}(\theta) = \mathcal{L}_{\text{FT}}(\theta) + \frac{\lambda}{2} \sum_i F^*_{t-1, i} (\theta_i - \theta^*_{t-1, i})^2, \quad F^*_t = \gamma F^*_{t-1} + \hat{F}_t$$
   where $\hat{F}_t = \frac{1}{N}\sum_{n=1}^N (\nabla_\theta \log p_\theta(y_n \mid x_n))^2$ is the per-sample empirical squared log-likelihood gradient diagonal (upgraded from batch-averaged gradients in the Prompt 05 audit; see `docs/FINAL_RESEARCH_AUDIT.md` for pre-/post-audit provenance).
   *Assumption:* Diagonal Fisher Laplace approximation; assumes parameter-space proximity preserves past task loss.
5. **Learning without Forgetting (`lwf`, Li & Hoiem, 2018):**
   $$\mathcal{L}_{\text{LwF}}(\theta) = \mathcal{L}_{\text{FT}}(\theta) + \alpha \tau^2 \, \text{KL}\!\left(\text{softmax}\!\left(\frac{f_{\theta_{\text{old}}}(x)}{\tau}\right) \,\Big\|\, \text{softmax}\!\left(\frac{f_\theta(x)}{\tau}\right)\right)$$
   *Assumption:* Frozen snapshot teacher $f_{\theta_{\text{old}}}$; degrades under extreme covariate divergence.
6. **Dark Experience Replay++ (`der_pp`, Buzzega et al., 2020):**
   $$\mathcal{L}_{\text{DER++}}(\theta) = \mathcal{L}_{\text{FT}}(\theta) + \alpha \, \frac{1}{|B_{\mathcal{M}}|} \sum_{(x', z') \in B_{\mathcal{M}}} \|f_\theta(x') - z'\|_2^2 + \beta \, \frac{1}{|B_{\mathcal{M}}|} \sum_{(x', y') \in B_{\mathcal{M}}} \ell_{\text{CE}}(f_\theta(x'), y')$$
   Supports dynamic controller modulation of $(\alpha, \beta)$ to relax historical-logit stiffness during real concept drift.
7. **Averaged Gradient Episodic Memory (`agem`, Chaudhry et al., 2019a):**
   Let $g = \nabla_\theta \mathcal{L}_{\text{FT}}(\theta)$ and $g_{\text{ref}} = \nabla_\theta \mathcal{L}_{\text{CE}}(B_{\mathcal{M}}; \theta)$. If $g^\top g_{\text{ref}} < 0$, update with projected gradient:
   $$\tilde{g} = g - \frac{g^\top g_{\text{ref}}}{g_{\text{ref}}^\top g_{\text{ref}} + \epsilon} g_{\text{ref}}$$
8. **Entropy-Filtered Test-Time Adaptation (`tta_tent`, Wang et al., 2021; Niu et al., 2022):**
   Updates *only* normalization affine parameters $\phi_{\text{norm}} = \{\gamma, \beta\}$ without labels on low-entropy samples $S_{\text{rel}} = \{x \in B_t : H(p_\theta(\cdot \mid x)) < \tau_H\}$:
   $$\mathcal{L}_{\text{TTA}}(\phi_{\text{norm}}) = \frac{1}{|S_{\text{rel}}|} \sum_{x \in S_{\text{rel}}} H\!\left(p_\theta(\cdot \mid x)\right)$$
9. **Drift-Triggered Buffer Realignment (`buffer_realignment`, motivated by AMR, Ashrafee et al., 2025):**
   Scores buffered exemplars by age-weighted cross-entropy discrepancy $\ell_{\text{CE}}(f_\theta(x'), y') \cdot (1 + 0.05 (t - t'))$, purges the top fraction $p_{\text{purge}}$, and performs a high-plasticity update with reduced replay stiffness.

---

## 4. Distribution Shift Detection & Identifiability Caveats

`CompositeShiftDetector` fuses five complementary detectors:
- **Feature Shift (`FeatureShiftDetector`):** Bonferroni-corrected per-dimension two-sample KS test + unbiased RBF $\text{MMD}^2$ (Rabanser et al., 2019). Sensitive to $P(X)$ covariate shift.
- **Label Shift (`LabelShiftDetector`):** Jensen–Shannon divergence over class marginals + explicit novel-class emergence check $\mathcal{Y}_t \setminus \mathcal{Y}_{<t}$.
- **Error-Rate Drift (`PageHinkleyErrorDetector` & `ADWINDriftDetector`):** Sequential error-rate monitoring via Page-Hinkley (Page, 1954) and `river.drift.ADWIN` (Bifet & Gavaldà, 2007).
- **Confidence Shift (`ConfidenceDriftDetector`):** Unsupervised Z-score test on streaming predictive entropy.

**Explicit Scientific Caveat:** No single detector identifies all shifts. Pure real concept drift ($P(Y \mid X)$ shift with stationary $P(X)$) is indistinguishable from sudden label-noise injection using error rate alone; consequently, `RuleBasedAdaptiveController` combines shift severity, accuracy drop magnitude, and cooldown hysteresis to avoid destructive resets on transient noise bursts.

---

## 5. Uncertainty Decomposition & Calibration

`UncertaintyEstimator` separates:
- **Raw Confidence:** Uncalibrated Maximum Softmax Probability $\max_c p_{\text{raw}}(y=c \mid x)$.
- **Calibrated Confidence:** Post-hoc Temperature Scaled probability $p_T(y \mid x) = \text{softmax}(f_\theta(x) / T)$ where $T > 0$ minimizes NLL on a causal calibration probe (Guo et al., 2017).
- **Epistemic Uncertainty (Mutual Information / BALD):** Across $M$ MC-Dropout passes or Deep Ensemble members:
  $$I(y; \omega \mid x) = H\!\left(\frac{1}{M}\sum_{m=1}^M p_m(y \mid x)\right) - \frac{1}{M}\sum_{m=1}^M H\!\left(p_m(y \mid x)\right)$$
- **Calibration Metrics:** Expected Calibration Error ($\text{ECE}$) and multi-class Brier score.

---

## 6. Adaptive Controller Justification: Rule-Based vs. Learned (Bandit)

1. **`RuleBasedAdaptiveController` (`rule_based`):** Primary baseline controller. Every switch is deterministic, auditable, zero-exploration-regret, and grounded directly in shift-type identifiability and budget thresholds.
2. **`BudgetedBanditController` (`bandit`):** Discounted non-stationary EXP3 controller (Auer et al., 2002) included to **scientifically test** whether a learned strategy selector justifies its exploration overhead on finite streams—directly evaluating Open Risk #3 in `docs/research/RESEARCH_GAP.md`.
