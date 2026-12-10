# ADAPTIVE-REASON: Mathematical Metric Definitions & Calculation Audit

This document defines every evaluation metric reported across the ADAPTIVE-REASON experimental laboratory, specifies its exact mathematical formula, documents how it is calculated in [`src/adaptive_reason/evaluation/metrics.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/evaluation/metrics.py) and [`src/adaptive_reason/monitoring/profiler.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/monitoring/profiler.py), and records statistical aggregation procedures.

---

## 1. Learning Performance Metrics

Let $B_t = \{(x_{t,i}, y_{t,i})\}_{i=1}^{n_t}$ be the incoming batch at streaming step $t \in \{1, \dots, T\}$, and let $\hat{y}_{t,i} = \arg\max_c p_{\theta_{t-1}}(y = c \mid x_{t,i})$ be the **prequential prediction** produced *before* updating parameters on $B_t$.

### 1.1 Step Prequential Accuracy (Learning Curve)
$$\text{Acc}_t = \frac{1}{|B_t|} \sum_{i=1}^{|B_t|} \mathbb{I}\!\left[\hat{y}_{t,i} = y_{t,i}\right]$$
- **Calculation:** Logged at every step $t$ in `results/raw/<suite>/<run>/steps.csv` to plot complete online learning curves and adaptation trajectories.

### 1.2 Average Incremental / Anytime Accuracy ($\text{AUC}_{\text{acc}}$)
$$\text{AUC}_{\text{acc}} = \frac{1}{T} \sum_{t=1}^{T} \text{Acc}_t$$
- **Interpretation:** Measures continuous anytime online accuracy across the full stream (Koh et al., 2022). Unlike final-only accuracy, $\text{AUC}_{\text{acc}}$ penalizes slow recovery and transient mid-stream collapse.

### 1.3 Per-Task / Per-Regime Accuracy & Final Average Accuracy ($A_T$)
Let $\mathcal{P} = \{P_1, \dots, P_K\}$ denote the held-out clean evaluation probes for each distinct task/domain/concept encountered during the stream, partitioned into **non-obsolete probes** $\mathcal{P}_{\text{valid}}$ (whose conditional distribution $P(Y \mid X)$ remains valid at step $T$) and **obsolete probes** $\mathcal{P}_{\text{obs}}$ (whose conditional label mapping was superseded by real concept drift). Let $a_{t,k}$ denote accuracy of model $\theta_t$ on probe $P_k$.

- **Per-Task Final Accuracy:** $a_{T, k}$ for each $k \in \{1, \dots, K\}$.
- **Final Average Retention Accuracy ($A_T$):**
  $$A_T = \frac{1}{|\mathcal{P}_{\text{valid}}|} \sum_{k \in \mathcal{P}_{\text{valid}}} a_{T, k}$$
- **Worst-Regime Accuracy:** $\min_{r \in \mathcal{R}} \frac{1}{|S_r|} \sum_{t \in S_r} \text{Acc}_t$, exposing localized collapse masked by stream-wide averages.

---

## 2. Knowledge Retention & Transfer Metrics

Let $\mathcal{P}_{\text{prev}} = \mathcal{P}_{\text{valid}} \setminus \{k_{\text{last}}\}$ denote all previously learned non-obsolete tasks/domains excluding the final active regime (when $|\mathcal{P}_{\text{valid}}| > 1$).

### 2.1 Previous-Task Retention
$$\text{Ret}_{\text{prev}} = \frac{1}{|\mathcal{P}_{\text{prev}}|} \sum_{k \in \mathcal{P}_{\text{prev}}} a_{T, k}$$

### 2.2 Forgetting Measure ($F_T$; Chaudhry et al., 2019a)
$$F_T = \frac{1}{|\mathcal{P}_{\text{prev}}|} \sum_{k \in \mathcal{P}_{\text{prev}}} \max\!\left(0,\; \max_{j \in [t_k, T]} a_{j, k} - a_{T, k}\right)$$
- **Calculation:** `EvaluationEngine` tracks the running peak accuracy $\max_j a_{j,k}$ achieved on each seen probe $k$ across evaluation checkpoints and compares it against final accuracy $a_{T,k}$. Lower is better ($F_T = 0$ indicates zero forgetting).

### 2.3 Backward Transfer ($BWT$; Lopez-Paz & Ranzato, 2017)
$$BWT = \frac{1}{|\mathcal{P}_{\text{prev}}|} \sum_{k \in \mathcal{P}_{\text{prev}}} \left(a_{T, k} - a_{t_k^{\text{end}}, k}\right)$$
- **Interpretation:** Negative $BWT$ quantifies catastrophic forgetting; positive $BWT$ indicates that subsequent learning retroactively improved performance on earlier tasks.

### 2.4 Forward Transfer ($FWT$; Lopez-Paz & Ranzato, 2017)
$$FWT = \frac{1}{K - 1} \sum_{k=2}^{K} \left(a_{\text{pre}(k), k} - a_{\text{init}, k}\right)$$
where $a_{\text{init}, k}$ is the untrained random-initialization accuracy on probe $k$ recorded before step $0$, and $a_{\text{pre}(k), k}$ is the zero-shot accuracy on probe $k$ recorded immediately before the first gradient update on task $k$.

---

## 3. Distribution Shift Detection & Adaptation Metrics

Let $\mathcal{T}^* = \{t^*_1, \dots, t^*_S\}$ denote ground-truth shift timestamps from private `StreamAuditMetadata` (never revealed to learners or controllers), and let $\mathcal{T}_{\text{det}}$ be timestamps where `CompositeShiftDetector` raised `detected=True`.

### 3.1 Drift Detection Delay ($\Delta t_{\text{det}}$)
For each shift $t^*_s$ with next-shift boundary $t^*_{s+1}$ (or $T$):
$$\Delta t_{\text{det}}^{(s)} = \min \{ t \in \mathcal{T}_{\text{det}} : t^*_s \le t < t^*_{s+1} \} - t^*_s$$
Reported as the mean across detected shift windows ($\Delta t_{\text{det}} = 0$ means detected on the exact shift batch).

### 3.2 Adaptation Delay ($\Delta t_{\text{adapt}}$)
$$\Delta t_{\text{adapt}}^{(s)} = \min \{ t \in [t^*_s, t^*_{s+1}) : \text{num\_gradient\_steps}_t > 0 \} - t^*_s$$
Measures steps elapsed from true shift onset until the controller executes an active parameter update (distinguishing immediate vs. periodic-interval or deferred responses).

### 3.3 Performance Before and Immediately After a Shift
- **Pre-Shift Accuracy:** Mean $\text{Acc}_t$ over the 3 steps immediately preceding $t^*_s$: $t \in [\max(0, t^*_s - 3), t^*_s - 1]$.
- **Immediate Post-Shift Accuracy:** Mean $\text{Acc}_t$ over the shift onset and subsequent 2 steps: $t \in [t^*_s, \min(t^*_{s+1}-1, t^*_s + 2)]$.

### 3.4 Post-Shift Recovery Time ($\tau_{\text{rec}}$)
Let $\bar{a}_{\text{steady}}^{(s)}$ be the mean prequential accuracy across the final 30% of post-shift segment $[t^*_s, t^*_{s+1})$, and let $\delta = 0.05$ be the recovery tolerance. Then:
$$\tau_{\text{rec}}^{(s)} = \min \{ \Delta \ge 0 : \text{Acc}_{t^*_s + \Delta} \ge \bar{a}_{\text{steady}}^{(s)} - \delta \}$$

### 3.5 False Alarm Rate ($\text{FPR}$)
Fraction of stationary/noisy control steps outside a 4-step post-shift grace window on which the shift detector raised `detected=True`.

### 3.6 Calibration Reliability (ECE & Brier Score)
- **Expected Calibration Error (Guo et al., 2017):**
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|, \quad M = 10 \text{ uniform bins}$$
- **Multi-Class Brier Score:**
  $$\text{Brier} = \frac{1}{n} \sum_{i=1}^{n} \sum_{c=1}^{C} \left(p_{i,c} - \mathbb{I}[y_i = c]\right)^2$$

---

## 4. Efficiency & Resource Accounting Metrics

1. **Training Time (s):** Cumulative wall-clock duration of `strategy.update(...)` across all steps (`time.perf_counter`).
2. **Inference Latency (ms/batch):** Mean per-step wall-clock latency of prequential forward inference + feature extraction + uncertainty estimation.
3. **Number of Model Updates:** Total stream steps where `num_gradient_steps > 0` (explicitly capturing compute savings from `noop` deferral).
4. **Memory Usage (Peak MB):** Peak combined byte footprint of model parameters, bounded episodic replay buffer (exemplars + stored logits), and auxiliary strategy state (Fisher matrices / teacher snapshots).
5. **Total Charged FLOPs ($C_{\text{total}}$) & Controller Overhead Ratio:**
   $$C_{\text{total}} = \sum_{t=1}^{T} \left(C_{\text{model}}(t) + C_{\text{ctrl}}(t)\right), \qquad \text{Overhead Ratio} = \frac{\sum_{t=1}^T C_{\text{ctrl}}(t)}{C_{\text{total}}}$$
   where $C_{\text{ctrl}}(t)$ charges 100% of extra MC-Dropout/Ensemble forward passes, internal retention probe evaluations, and post-hoc temperature calibration passes.

---

## 5. Statistical Aggregation & Significance Testing

Implemented in [`src/adaptive_reason/evaluation/statistics.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/evaluation/statistics.py):
- **Point & Interval Estimates:** Across $N$ independent seeds (`[11, 22, 33, 44, 55]` for 5-seed suites; `[11, 22, 33]` for 3-seed CIFAR-100), we report sample mean $\bar{x}$, sample standard deviation $s$, median, IQR, and exact Student-$t$ 95% confidence half-width $t_{0.975, N-1} \cdot s / \sqrt{N}$.
- **Hypothesis Testing:** Paired two-sided $t$-test and non-parametric two-sided Wilcoxon signed-rank test on seed-matched pairs $(a_i, b_i)$, adjusted across multiple comparators per benchmark/condition via step-down **Holm–Bonferroni correction** ($\alpha = 0.05$).
- **Effect Sizes:** Paired Cohen's $d_z = \bar{d} / s_d$ and small-sample bias-corrected **Hedges' $g$**. Differences with $p_{\text{adj}} \ge 0.05$ are explicitly classified as **not statistically significant**.
