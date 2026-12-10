# ADAPTIVE-REASON: Problem Statement and Formal Scientific Design

**Project Title:** ADAPTIVE-REASON — Continual Learning and Adaptive Intelligence Under Distribution Shift  
**Document Type:** Research Foundation & Problem Formulation  
**Target Standard:** Independent MSc AI/ML Research Portfolio (aligned with European research standards, e.g., TU Darmstadt and Saarland University)

---

## 1. Motivation: Beyond Static Machine Learning

Conventional supervised machine learning relies on the independent and identically distributed (i.i.d.) assumption: training data $\mathcal{D}_{\text{train}}$ and test data $\mathcal{D}_{\text{test}}$ are drawn from a single stationary joint distribution $P(X, Y)$. Under this paradigm, learning occurs once offline, weights are frozen, and the resulting model is deployed into production.

In realistic operating environments, this assumption fails systematically (Quiñonero-Candela et al., 2009; Gama et al., 2014; Wang et al., 2024):

1. **Covariate and Domain Shifts:** Sensor degradation, weather changes, lighting variation, or demographic shifts alter $P_t(X)$ while the underlying conditional mapping $P_t(Y \mid X)$ remains stable.
2. **Real Concept Drift:** The semantic relationship $P_t(Y \mid X)$ itself evolves over time due to changing user behavior, market dynamics, or environment rules (Gama et al., 2014; Lu et al., 2019).
3. **Open-World and Class-Incremental Expansion:** Previously unseen classes $\mathcal{Y}_t \setminus \mathcal{Y}_{<t}$ emerge sequentially without explicit task boundary signals (van de Ven et al., 2022; Koh et al., 2022).
4. **Silent Failure and Overconfidence:** Deep neural networks often maintain high softmax confidence even when operating far outside their training distribution, failing silently rather than signaling epistemic uncertainty (Guo et al., 2017; Ovadia et al., 2019; Rabanser et al., 2019).
5. **Catastrophic Forgetting:** Naively updating neural network parameters on newly arriving data overwrites representations supporting prior knowledge, causing abrupt performance collapse on earlier tasks or recurring regimes (McCloskey & Cohen, 1989; French, 1999; Kirkpatrick et al., 2017).

Conversely, overly aggressive stabilization—such as strong parameter regularization or freezing weights—induces **rigidity (intransigence)**, preventing the model from adapting rapidly when the environment undergoes genuine shift or concept drift. This fundamental tension is the **stability–plasticity dilemma** (Grossberg, 1987).

---

## 2. Central Research Question

> **Central Research Question (CRQ):**  
> *Can an intelligent learning system detect changes in its operating environment, diagnose the nature of those changes, select appropriate adaptation strategies under explicit memory and computational constraints, acquire new knowledge, and preserve previously learned capabilities without catastrophic forgetting?*

To render this overarching question scientifically testable, ADAPTIVE-REASON decomposes it into four operational sub-questions:

- **RQ1 (Environmental Change Sensing & Typing):** How reliably can a continual learner detect distribution changes online—and distinguish structural shifts (covariate shift, real concept drift, class emergence) from transient input or label noise—without oracle task boundaries?
- **RQ2 (Adaptive Strategy Selection):** Can an explicit, inspectable adaptive controller outperform any single fixed continual learning strategy (e.g., pure regularization, pure replay, pure test-time adaptation) across heterogeneous, multi-regime non-stationary data streams?
- **RQ3 (Context-Sensitive Consolidation):** How should episodic memory replay and parameter/functional regularization be coupled and modulated so that retention improves in recurring or class-incremental regimes without obstructing rapid plasticity under real concept drift?
- **RQ4 (Budgeted Adaptation Efficiency):** Under strict, equalized memory ($M$) and cumulative compute ($C$) budgets—explicitly accounting for controller and detection overhead—can change-aware, compute-deferred adaptation dominate fixed-rate continual learning and periodic retraining on the accuracy–forgetting–FLOPs Pareto frontier?

---

## 3. Formal Problem Formulation: Budgeted Non-Stationary Continual Learning (B-NSCL)

### 3.1 Streaming Environment

Consider an online learner parameterized by $\theta_t \in \Theta$ implementing a predictive distribution $f_{\theta_t}(y \mid x)$ over input space $\mathcal{X}$ and evolving label space $\mathcal{Y}_{\le t} = \bigcup_{\tau=1}^t \mathcal{Y}_\tau$. At discrete time steps $t = 1, 2, \dots, T$, the learner observes a mini-batch $B_t = \{(x_{t,i}, \tilde{y}_{t,i})\}_{i=1}^{n_t}$ drawn from a potentially non-stationary joint distribution $P_t(X, Y)$, where observed labels $\tilde{y}_{t,i}$ may be subject to label corruption with noise rate $\eta_t \in [0, 1)$, or temporarily delayed/unlabeled during inference before supervision arrives (prequential *test-then-train* protocol; Gama et al., 2014).

Crucially, **no oracle task identifier $k_t$ and no explicit task-boundary signal are provided** to the learner at training or test time (task-free / general continual learning; Aljundi et al., 2019; Buzzega et al., 2020; van de Ven et al., 2022).

### 3.2 Taxonomy of Distributional Regimes

Between consecutive windows $t-1$ and $t$, the environment may exhibit one of the following regimes:

| Regime | Statistical Condition | Learning Requirement |
| :--- | :--- | :--- |
| **Stationary** | $P_t(X, Y) = P_{t-1}(X, Y)$ | Preserve performance; conserve compute; avoid false-alarm updates |
| **Covariate / Virtual Shift (Domain-IL)** | $P_t(X) \neq P_{t-1}(X),\; P_t(Y \mid X) = P_{t-1}(Y \mid X)$ | Align features/normalization statistics; retain prior domain capability |
| **Real Concept Drift** | $P_t(Y \mid X) \neq P_{t-1}(Y \mid X)$ | Increase plasticity; selectively discount or realign stale exemplars |
| **Class-Incremental Shift (Class-IL)** | $\mathcal{Y}_t \setminus \mathcal{Y}_{<t} \neq \emptyset$ | Expand decision boundaries; replay prior classes to prevent forgetting |
| **Recurring Regime** | $P_t(X, Y) \approx P_{\tau}(X, Y)$ for some $\tau \ll t$ | Recover prior accuracy rapidly via retained representations/memory |
| **Noisy Stream** | Clean $P_t(X, Y)$ unchanged, but $\tilde{y}$ or $x$ corrupted | Suppress spurious adaptation and prevent buffer poisoning |

Transitions between regimes may be **abrupt** (step change at $t^*$), **gradual** (probabilistic mixture shifting over window $W$), **incremental** (continuous parameter drift such as rotation angle), or **recurring** (cyclical return to prior distributions; Gama et al., 2014).

### 3.3 Budgeted Strategy-Selection Formulation

Let $\mathcal{S} = \{s_1, s_2, \dots, s_K\}$ denote a finite portfolio of modular adaptation strategies spanning the stability–plasticity–compute spectrum (for example: `No-Op / Freeze`, `Lightweight TTA / Normalization Adaptation`, `Regularization-Dominant Update`, `Experience Replay`, `Hybrid Replay + Logit/Fisher Regularization`, and `Drift-Triggered Buffer Realignment + Fast Adaptation`).

At each step $t$, the learner extracts a compact diagnostic state vector $z_t \in \mathcal{Z}$ from observable telemetry:

$$z_t = \phi\big(d_{\text{feat}}(B_t),\, d_{\text{pred}}(B_t),\, u_t,\, \ell_t,\, r_t,\, \beta_t^{\text{mem}},\, \beta_t^{\text{comp}}\big)$$

where:
- $d_{\text{feat}}(B_t)$ measures input/latent representation shift (e.g., Black-Box Shift Detection / MMD or feature-moment divergence; Rabanser et al., 2019),
- $d_{\text{pred}}(B_t)$ tracks streaming prediction error or loss-change statistics (e.g., ADWIN / Page-Hinkley; Bifet & Gavaldà, 2007; Page, 1954),
- $u_t$ estimates predictive uncertainty and calibration signals (e.g., predictive entropy, margin, or lightweight ensemble/MC-dropout disagreement; Gal & Ghahramani, 2016; Lakshminarayanan et al., 2017; Ovadia et al., 2019),
- $\ell_t$ captures recent loss trajectory and gradient-norm statistics,
- $r_t$ monitors estimated knowledge retention on a small validation/probe subset of the episodic buffer,
- $\beta_t^{\text{mem}} \le M$ and $\beta_t^{\text{comp}} \le C_{\text{rem}}$ represent remaining memory capacity and cumulative computational budget.

An **adaptive controller** $\pi: \mathcal{Z} \to \Delta(\mathcal{S})$ selects strategy $s_t \in \mathcal{S}$ and executes update $\theta_t \leftarrow \mathcal{U}_{s_t}(\theta_{t-1}, B_t, \mathcal{M}_{t-1})$, updating episodic memory $\mathcal{M}_t$ subject to $|\mathcal{M}_t| \le M$ and incurring measured computational cost $c(s_t) + c_{\text{ctrl}}(t)$, where $c_{\text{ctrl}}(t)$ explicitly includes the controller's own sensing and decision overhead.

### 3.4 Multi-Objective Optimization Goal

The objective of ADAPTIVE-REASON is to maximize streaming and continual performance subject to explicit resource constraints:

$$\max_{\pi} \; \mathbb{E}\left[ \frac{1}{T} \sum_{t=1}^T \text{Acc}_{\text{preq}}(f_{\theta_{t-1}}, B_t) + \lambda_{\text{ret}} \cdot \text{Acc}_{\text{seen}}(f_{\theta_T}, \mathcal{D}_{\text{eval}}^{\le T}) - \lambda_{\text{cal}} \cdot \text{ECE}_T \right]$$

subject to:

$$\text{Mem}(\mathcal{M}_t, \Psi_t) \le M \quad \forall t \in \{1,\dots,T\}, \qquad \sum_{t=1}^T \big(c(s_t) + c_{\text{ctrl}}(t)\big) \le C_{\text{total}}$$

where $\Psi_t$ denotes auxiliary parameter states (e.g., Fisher diagonal or reference weights), $\text{Acc}_{\text{preq}}$ measures immediate prequential adaptability on incoming data, $\text{Acc}_{\text{seen}}$ measures retention across all previously encountered non-obsolete tasks/domains, and $\text{ECE}_T$ quantifies predictive calibration reliability (Guo et al., 2017).

---

## 4. Scope Boundaries and Explicit Assumptions

To maintain strict scientific defensibility and avoid over-claiming:

1. **Modalities and Scale:** The initial experimental scope focuses on supervised classification over tabular concept-drift streams and image benchmarks (MNIST variants, Split CIFAR-100, CIFAR-100-C, and a compute-feasible DomainNet subset) using standard neural backbones (MLPs, ResNet-18). Large foundation models and open-ended generative language modeling are explicitly out of scope for Phase 1.
2. **Supervision Model:** Primary experiments assume online *test-then-train* supervision (labels arrive after prediction on each batch $B_t$), supplemented by an unlabeled/delayed-label sub-protocol for evaluating unsupervised shift detection and test-time adaptation modules.
3. **Budget Accounting:** Every FLOP and byte consumed by shift detection, uncertainty estimation, replay buffers, and saved parameter snapshots is charged against the learner's total budget $(M, C_{\text{total}})$, preventing unfair comparisons against simpler baselines (Prabhu et al., 2023).
4. **No Fabricated Novelty:** The scientific question is not whether a complex composite pipeline *can* be engineered, but whether adaptive strategy selection empirically outperforms well-tuned fixed baselines under strict, matched budgets—and under which specific distributional regimes it fails or adds unjustified overhead.

---

## 5. Verified References Cited in This Document

- Aljundi, R., Kelchtermans, K., & Tuytelaars, T. (2019). Task-Free Continual Learning. *CVPR 2019*. [arXiv:1812.03596](https://arxiv.org/abs/1812.03596).
- Bifet, A., & Gavaldà, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SIAM SDM 2007*. DOI: [10.1137/1.9781611972771.42](https://doi.org/10.1137/1.9781611972771.42).
- Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). Dark Experience for General Continual Learning: a Strong, Simple Baseline. *NeurIPS 2020*. [arXiv:2004.07211](https://arxiv.org/abs/2004.07211).
- French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, 3(4), 128–135. DOI: [10.1016/S1364-6613(99)01294-2](https://doi.org/10.1016/s1364-6613(99)01294-2).
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *ICML 2016*. [arXiv:1506.02142](https://arxiv.org/abs/1506.02142).
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A Survey on Concept Drift Adaptation. *ACM Computing Surveys*, 46(4), Article 44. DOI: [10.1145/2523813](https://doi.org/10.1145/2523813).
- Grossberg, S. (1987). Competitive learning: From interactive activation to adaptive resonance. *Cognitive Science*, 11(1), 23–63.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526. DOI: [10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114); [arXiv:1612.00796](https://arxiv.org/abs/1612.00796).
- Koh, H., Kim, D., Ha, J.-W., & Choi, J. (2022). Online Continual Learning on Class Incremental Blurry Task Configuration with Anytime Inference. *ICLR 2022*. [arXiv:2110.10031](https://arxiv.org/abs/2110.10031).
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*. [arXiv:1612.01474](https://arxiv.org/abs/1612.01474).
- Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2019). Learning under Concept Drift: A Review. *IEEE TKDE*, 31(12), 2346–2363. DOI: [10.1109/TKDE.2018.2876857](https://doi.org/10.1109/TKDE.2018.2876857).
- McCloskey, M., & Cohen, N. J. (1989). Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem. *Psychology of Learning and Motivation*, 24, 109–165. DOI: [10.1016/S0079-7421(08)60536-8](https://doi.org/10.1016/S0079-7421(08)60536-8).
- Ovadia, Y., et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. *NeurIPS 2019*. [arXiv:1906.02530](https://arxiv.org/abs/1906.02530).
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1–2), 100–115. DOI: [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).
- Prabhu, A., Hammoud, H. A. A. K., Dokania, P. K., Torr, P. H. S., Lim, S.-N., Ghanem, B., & Bibi, A. (2023). Computationally Budgeted Continual Learning: What Does Matter? *CVPR 2023*. [arXiv:2303.11165](https://arxiv.org/abs/2303.11165).
- Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift in Machine Learning*. MIT Press. DOI: [10.7551/mitpress/9780262170055.001.0001](https://doi.org/10.7551/mitpress/9780262170055.001.0001).
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS 2019*. [arXiv:1810.11953](https://arxiv.org/abs/1810.11953).
- van de Ven, G. M., Tuytelaars, T., & Tolias, A. S. (2022). Three types of incremental learning. *Nature Machine Intelligence*, 4(12), 1185–1197. DOI: [10.1038/s42256-022-00568-3](https://doi.org/10.1038/s42256-022-00568-3); preprint [arXiv:1904.07734](https://arxiv.org/abs/1904.07734).
- Wang, L., Zhang, X., Su, H., & Zhu, J. (2024). A Comprehensive Survey of Continual Learning: Theory, Method and Application. *IEEE TPAMI*, 46(8), 5362–5383. DOI: [10.1109/TPAMI.2024.3367329](https://doi.org/10.1109/TPAMI.2024.3367329); [arXiv:2302.00487](https://arxiv.org/abs/2302.00487).
