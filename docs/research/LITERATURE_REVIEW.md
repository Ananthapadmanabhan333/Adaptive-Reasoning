# ADAPTIVE-REASON: Deep Literature Review

**Scope:** Continual learning, online learning, incremental learning scenarios, concept drift, distribution shift, catastrophic forgetting, experience replay, regularization, parameter isolation, test-time adaptation, uncertainty estimation, adaptive model selection, and resource-efficient continual learning.  
**Verification Policy:** Every publication, author list, venue, year, DOI, arXiv identifier, and software repository cited below has been verified against primary academic records.

---

## 1. Foundations of Continual Learning and Catastrophic Forgetting

### 1.1 The Stability–Plasticity Dilemma and Catastrophic Interference
Sequential learning in connectionist architectures exposes a structural trade-off first formalized as the **stability–plasticity dilemma** by Grossberg (1987): a learning system must remain sufficiently plastic to integrate novel patterns while remaining sufficiently stable to avoid destroying prior internal representations. McCloskey & Cohen (1989) empirically demonstrated **catastrophic interference** in backpropagation-trained multilayer perceptrons, showing that learning a second arithmetic task abruptly erased performance on the first. French (1999) synthesized a decade of cognitive and computational findings, attributing catastrophic forgetting to overlapping distributed representations and highlighting dual-memory consolidation (inspired by complementary learning systems in the hippocampus and neocortex) and representational orthogonality as primary mitigation axes.

### 1.2 Standardization of Continual Learning Scenarios
Early continual learning evaluations frequently confounded algorithmic capability with evaluation protocol assumptions (Farquhar & Gal, 2018; De Lange et al., 2022; Mundt et al., 2021). van de Ven & Tolias (2019) and van de Ven, Tuytelaars, & Tolias (2022) resolved this ambiguity by categorizing incremental learning into three canonical scenarios based on whether task identity is provided at inference time:

1. **Task-Incremental Learning (Task-IL):** Task identity is given at test time, enabling task-specific output heads or masks. It represents the easiest regime, where regularization and parameter-isolation methods perform strongly.
2. **Domain-Incremental Learning (Domain-IL):** Task identity is unavailable at test time, but the output space remains fixed while input distributions shift across contexts (e.g., Rotated MNIST, Permuted MNIST, corrupted visual domains).
3. **Class-Incremental Learning (Class-IL):** Task identity is unavailable at test time and must be implicitly inferred across an expanding label space (e.g., Split CIFAR-100). van de Ven et al. (2022) demonstrated that pure parameter-regularization methods suffer severe degradation in Class-IL, whereas replay-based approaches remain essential to prevent cross-task decision-boundary collapse.

Beyond discrete task-boundary assumptions, subsequent research introduced more realistic streaming protocols:
- **Task-Free Continual Learning (TFCL):** Aljundi et al. (2019a) eliminated explicit task boundaries, proposing online update triggers based on loss plateaus.
- **General Continual Learning (GCL):** Buzzega et al. (2020) formalized streams with blurred task transitions, no test-time task oracle, and constant memory budgets.
- **Online Continual Learning (OCL) & Blurry Task Boundaries:** Chaudhry et al. (2019a) advocated single-pass streaming evaluation with strict validation-task separation; Mai et al. (2022) surveyed empirical OCL benchmarks; Koh et al. (2022) introduced the **i-Blurry** setting with overlapping class distributions and *anytime inference*.
- **Fast Adaptation and Knowledge Accumulation (OSAKA):** Caccia et al. (2020) united meta-continual learning and continual-meta learning to evaluate both rapid out-of-distribution adaptation and long-term retention.
- **Evaluation Transparency (CLEVA-Compass):** Mundt et al. (2021) argued that continual learning benchmarks are frequently incomparable across papers due to hidden assumptions (task boundaries, memory sizes, pretraining, compute), proposing a structured evaluation compass for transparent reporting.

Comprehensive taxonomies of theory, methods, and applications are provided by De Lange et al. (2022) and Wang et al. (2024).

---

## 2. Core Continual Learning Method Families

### 2.1 Regularization-Based Continual Learning

Regularization methods protect prior knowledge without storing raw past data by penalizing changes to parameters or input-output mappings deemed important for earlier tasks.

- **Elastic Weight Consolidation (EWC)** (Kirkpatrick et al., 2017): Approximates the posterior over weights after task $A$ using a Laplace approximation with the diagonal Fisher Information Matrix $F_i$, adding a quadratic penalty when learning task $B$:
  $$\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \sum_{i} \frac{\lambda}{2} F_i (\theta_i - \theta_{A,i}^*)^2$$
  While effective in Task-IL and Domain-IL (e.g., Permuted MNIST), standard EWC scales linearly in stored reference snapshots with the number of tasks and degrades sharply in Class-IL (van de Ven et al., 2022). **Online EWC** (introduced within *Progress & Compress* by Schwarz et al., 2018) resolves linear memory growth by maintaining a single exponentially decayed running Fisher matrix $F_t^* = \gamma F_{t-1}^* + F_t$.
- **Synaptic Intelligence (SI)** (Zenke et al., 2017): Estimates parameter importance online along the entire optimization trajectory by accumulating each parameter's path integral contribution to loss reduction, avoiding separate post-task Fisher passes.
- **Memory Aware Synapses (MAS)** (Aljundi et al., 2018): Measures parameter importance in an *unsupervised, online* manner via sensitivity of the learned function output $f_\theta(x)$ (specifically the gradient of the squared $\ell_2$ norm of the output vector) to parameter perturbations. Its unsupervised nature makes MAS naturally compatible with task-free and unlabeled streams (Aljundi et al., 2019a).
- **Learning without Forgetting (LwF)** (Li & Hoiem, 2018): Operates in *function space* rather than parameter space by applying knowledge distillation—preserving the previous model's soft response logits on newly arriving inputs while optimizing cross-entropy on the new task. LwF avoids storing old data, though performance degrades when the new task's input distribution diverges sharply from prior domains (distribution mismatch undermines distillation fidelity).

**Critical Limitation of Regularization:** Farquhar & Gal (2018) and van de Ven et al. (2022) demonstrated that prior-focused parameter regularization fails to separate classes learned in distinct tasks under Class-IL because it never jointly calibrates inter-task decision boundaries. Furthermore, rigid regularization suppresses plasticity under real concept drift where prior mappings become obsolete.

### 2.2 Replay-Based Continual Learning

Replay (rehearsal) methods store a bounded subset of past observations—or generative approximations thereof—in an episodic memory buffer $\mathcal{M}$ and interleave them with incoming data.

- **Experience Replay (ER) with Tiny Episodic Memories** (Chaudhry et al., 2019b): Demonstrated that simple joint training over incoming mini-batches and randomly sampled exemplars from a very small reservoir-sampled buffer (Vitter, 1985) serves as a remarkably strong baseline, frequently outperforming far more elaborate continual learning methods.
- **iCaRL (Incremental Classifier and Representation Learning)** (Rebuffi et al., 2017): Combined herding-based exemplar selection, knowledge distillation on old classes, and a Nearest-Mean-of-Exemplars (NME) classifier to mitigate recency bias in Class-IL.
- **Gradient Episodic Memory (GEM)** (Lopez-Paz & Ranzato, 2017): Formulated continual learning as constrained optimization using episodic memory. Rather than merely mixing replay losses, GEM enforces inequality constraints $\langle g, g_k \rangle \ge 0$ for all past tasks $k < t$ via Quadratic Programming (QP), ensuring updates do not increase past-task loss and enabling positive backward transfer. However, per-task QP solving incurs prohibitive computational cost as task count grows.
- **Averaged GEM (A-GEM)** (Chaudhry et al., 2019a): Replaced GEM's per-task constraints with a single averaged constraint against a random sample from episodic memory, projecting gradient $g$ onto the half-space $\langle \tilde{g}, g_{\text{ref}} \rangle \ge 0$ in closed form:
  $$\tilde{g} = g - \frac{g^\top g_{\text{ref}}}{g_{\text{ref}}^\top g_{\text{ref}}} g_{\text{ref}} \quad \text{when } g^\top g_{\text{ref}} < 0$$
  This achieves near-EWC computational efficiency while preserving gradient-projection semantics.
- **Maximally Interfered Retrieval (MIR)** (Aljundi et al., 2019b): Improves replay sampling in online CL by retrieving stored exemplars whose loss would increase *most* under a virtual gradient step on the incoming batch, focusing limited replay capacity on maximally threatened memories.
- **Dark Experience Replay (DER / DER++)** (Buzzega et al., 2020): Bridges replay and functional regularization in General Continual Learning by storing past inputs alongside their *historical logits* sampled along the optimization trajectory. DER++ combines standard cross-entropy on incoming data, Euclidean logit-matching on buffered samples, and ground-truth cross-entropy replay on buffered samples, yielding strong, boundary-free performance across Domain-IL and Class-IL.
- **GDumb (Greedy Sampler and Dumb Learner)** (Prabhu et al., 2020): A sobering baseline that greedily balances a class-stratified buffer during streaming and trains a model *from scratch* solely on the buffer at evaluation time. Its strong performance exposed weaknesses in many complex continual learning algorithms and motivated stricter compute-budgeted evaluation.

**Critical Limitation of Replay:** Under *real concept drift* ($P_t(Y \mid X) \neq P_{t-1}(Y \mid X)$) or heavy label noise, retaining outdated or corrupted exemplars in $\mathcal{M}$ actively poisons updates and slows adaptation unless memory is explicitly audited and realigned (Ashrafee et al., 2025).

### 2.3 Parameter Isolation and Modular Architectures

Architectural approaches assign dedicated sub-networks or parameter subsets to distinct tasks to reduce or eliminate interference.

- **Progressive Neural Networks (PNN)** (Rusu et al., 2016): Instantiates a fresh neural column per task with frozen prior columns connected via lateral adapters, guaranteeing zero catastrophic forgetting and enabling forward transfer. Its primary drawback is linear parameter and compute growth with task count and dependence on task identity.
- **PackNet** (Mallya & Lazebnik, 2018): Exploits over-parameterization within a fixed-capacity network via iterative magnitude pruning, freezing task-specific binary masks and allocating remaining capacity to new tasks.
- **Hard Attention to the Task (HAT)** (Serrà et al., 2018): Learns differentiable hard-attention unit masks per task via stochastic gradient descent, explicitly trading off stability and capacity compactness.

**Critical Limitation of Parameter Isolation:** Most isolation methods require known task boundaries at training time and task identity at test time (Task-IL), or face capacity exhaustion in long task-free streams. Consequently, they are less directly applicable as standalone solutions in task-free non-stationary streaming unless paired with an accurate task/domain inference mechanism.

---

## 3. Distribution Shift, Concept Drift, and Online Detection

### 3.1 Statistical Taxonomy of Shift and Drift
Quiñonero-Candela et al. (2009) formalized dataset shift into covariate shift ($P(X)$ changes), prior probability shift ($P(Y)$ changes), and concept shift ($P(Y \mid X)$ changes). Within data stream mining, Gama et al. (2014) and Lu et al. (2019) systematized **concept drift** along two dimensions:
- **Probabilistic source:** *Virtual drift* (changes in $P(X)$ without altering decision boundaries) vs. *Real drift* (changes in $P(Y \mid X)$ altering optimal decision boundaries).
- **Temporal dynamics:** *Abrupt (sudden)*, *gradual*, *incremental*, and *recurring* drifts.

### 3.2 Change and Shift Detection Algorithms
Detection mechanisms divide into **supervised (error-rate driven)** and **unsupervised (data/representation driven)** families:

1. **Sequential Error/Loss Change Detectors:**
   - **CUSUM / Page-Hinkley Test** (Page, 1954): Accumulates deviations of a monitored scalar statistic (e.g., online loss or error rate) from its running mean to detect abrupt upward shifts.
   - **Drift Detection Method (DDM)** (Gama et al., 2004): Models online classification error as a binomial process, issuing *warning* and *drift* alarms when error plus standard deviation exceeds historical minimum thresholds.
   - **ADWIN (Adaptive Windowing)** (Bifet & Gavaldà, 2007): Maintains a variable-length sliding window of recent observations and automatically drops older sub-windows whenever two sub-window means differ beyond a Hoeffding-derived confidence bound $\epsilon_{\text{cut}}$, offering theoretical false-positive guarantees and sensitivity to both abrupt and gradual drift.
2. **Unsupervised High-Dimensional Dataset Shift Detection:**
   - **Failing Loudly / Black-Box Shift Detection (BBSD)** (Rabanser et al., 2019): Demonstrated that running statistical two-sample tests (e.g., Kolmogorov–Smirnov tests with Bonferroni correction or Maximum Mean Discrepancy) on low-dimensional classifier outputs (softmax probabilities or penultimate latent features) detects high-dimensional image shifts far more reliably than pixel-space tests, even without labels.

Standard streaming implementations and benchmarks are consolidated in **River** (Montiel et al., 2021) and real-world drift benchmark suites such as **INSECTS** (Souza et al., 2020), alongside classic streams like **SEA Concepts** (Street & Kim, 2001) and **Electricity** (Harries, 1999).

---

## 4. Test-Time Adaptation (TTA) Under Non-Stationary Shifts

When labels are unavailable or delayed during covariate shift, **Test-Time Adaptation (TTA)** updates a deployed model online using unlabeled target batches:

- **Tent** (Wang et al., 2021): Minimizes Shannon entropy of test predictions by updating only Batch Normalization (BN) affine parameters ($\gamma, \beta$) and batch statistics—modifying $<1\%$ of weights for fast, lightweight covariate-shift adaptation.
- **CoTTA (Continual Test-Time Domain Adaptation)** (Wang et al., 2022): Addressed continual non-stationary shifts where Tent suffers error accumulation and forgetting, combining weight-averaged teacher predictions, augmentation-averaged pseudo-labels, and stochastic weight restoration to source parameters.
- **EATA (Efficient Test-Time Model Adaptation without Forgetting)** (Niu et al., 2022): Introduced active sample filtering (skipping high-entropy and redundant test samples to cut backpropagation compute) combined with Fisher importance regularization to prevent forgetting of original in-distribution accuracy.
- **SAR (Sharpness-Aware and Reliable Entropy Minimization)** (Niu et al., 2023): Identified severe TTA collapse under "wild" streaming conditions (small batch sizes, online label imbalance, mixed shifts) and mitigated instability via batch-agnostic normalization, gradient-based unreliable-sample filtering, and sharpness-aware minimization.

**Relevance to ADAPTIVE-REASON:** TTA methods offer a crucial *low-cost, unlabeled covariate-shift arm* within an adaptive strategy portfolio, but their documented collapse under label shift, class emergence, and heavy noise (Niu et al., 2023) proves they cannot serve as a universal fixed strategy.

---

## 5. Uncertainty Estimation and Calibration Under Shift

Reliable adaptation requires knowing *when* a model's predictions can be trusted:
- **Calibration Mismatch:** Guo et al. (2017) established that modern deep networks are systematically overconfident and introduced **Expected Calibration Error (ECE)** and **Temperature Scaling** as standard diagnostics and post-hoc calibration tools.
- **Epistemic Uncertainty Estimation:** Gal & Ghahramani (2016) interpreted dropout at test time (**MC Dropout**) as approximate Bayesian variational inference; Lakshminarayanan et al. (2017) introduced **Deep Ensembles**, demonstrating superior calibration and out-of-distribution uncertainty awareness using proper scoring rules.
- **Degradation Under Dataset Shift:** Ovadia et al. (2019) conducted a landmark benchmark showing that post-hoc calibration (including temperature scaling) degrades sharply under distribution shift (e.g., corrupted images from Hendrycks & Dietterich, 2019), whereas model marginalization (Deep Ensembles) retains comparatively reliable uncertainty ordering under shift.

For ADAPTIVE-REASON, calibrated epistemic uncertainty serves two roles: (i) an unsupervised trigger signal alongside feature-shift statistics, and (ii) a reliability metric ($\text{ECE}$) that must not be silently degraded by aggressive online adaptation.

---

## 6. Resource-Efficient Learning, Adaptive Model Selection, and Emerging Drift-Aware CL

### 6.1 Computationally Budgeted Continual Learning
A pivotal methodological turning point is **Prabhu et al. (2023)** (*Computationally Budgeted Continual Learning: What Does Matter?*), which showed that historical continual learning evaluations constrained *memory* while leaving *compute* unconstrained. When total training FLOPs are strictly equalized across methods, many intricate continual learning algorithms fail to outperform simple uniform replay utilizing the full compute budget. This establishes a mandatory discipline for ADAPTIVE-REASON: **any adaptive controller must justify its own sensing and selection compute within an equalized total FLOP budget.**

### 6.2 Online Adaptive Model Selection and Control
Selecting among competing learners or adaptation strategies online connects directly to non-stochastic multi-armed bandits—such as **EXP3** (Auer et al., 2002), which provides adversarial regret bounds without assuming stationary reward distributions—and contextual/regime-aware control. In streaming data mining, ensembles and dynamic classifier selection are well-studied (Gama et al., 2014), whereas in deep continual learning, most methods still commit to a single static update rule.

### 6.3 Recent Convergence: Continual Learning Under Concept Drift
Very recent literature has begun confronting the split between continual learning and concept drift:
- **Adaptive Memory Realignment (AMR)** (Ashrafee et al., 2025 / TMLR 2026) explicitly tackles continual learning under concept drift by detecting distribution evolution and selectively purging/realigning stale exemplars in the rehearsal buffer rather than treating stored memory as permanently valid.
- **STABLE** (Li et al., 2026, NeurIPS 2026) introduces a primal-dual continual learning optimizer with adaptive drift control, enforcing a dynamic "drift budget" via a dual variable to modulate stability–plasticity online without explicit task boundaries.

These developments confirm that uniting concept drift detection with continual learning is a live, high-impact frontier—while leaving open the core question investigated by ADAPTIVE-REASON: **budget-constrained, shift-typed selection across distinct adaptation mechanisms (rather than tuning a single optimizer or single memory policy).**

---

## 7. Official Benchmarks and Open-Source Research Infrastructure

- **Avalanche** (Lomonaco et al., 2021): Standardized PyTorch continual learning library (`ContinualAI/avalanche`) providing reproducible benchmarks, strategies, and evaluation plugins.
- **River** (Montiel et al., 2021): Standardized Python streaming machine learning library (`online-ml/river`) providing verified implementations of ADWIN, Page-Hinkley, DDM, and concept-drift stream generators.
- **Mammoth** (Buzzega et al., 2020): Reference PyTorch continual learning codebase (`aimagelab/mammoth`) originating DER/DER++ and General Continual Learning benchmarks.

---

## 8. Verified Bibliography

1. Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., & Tuytelaars, T. (2018). Memory Aware Synapses: Learning what (not) to forget. *ECCV 2018*. [arXiv:1711.09601](https://arxiv.org/abs/1711.09601).
2. Aljundi, R., Kelchtermans, K., & Tuytelaars, T. (2019a). Task-Free Continual Learning. *CVPR 2019*. [arXiv:1812.03596](https://arxiv.org/abs/1812.03596).
3. Aljundi, R., Caccia, L., Belilovsky, E., Caccia, M., Lin, M., Charlin, L., & Tuytelaars, T. (2019b). Online Continual Learning with Maximally Interfered Retrieval. *NeurIPS 2019*. [arXiv:1908.04742](https://arxiv.org/abs/1908.04742).
4. Ashrafee, A., Kozal, J., Woźniak, M., & Krawczyk, B. (2025/2026). Holistic Continual Learning under Concept Drift with Adaptive Memory Realignment. *arXiv preprint* [arXiv:2507.02310](https://arxiv.org/abs/2507.02310) / *TMLR 2026*.
5. Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). The Nonstochastic Multiarmed Bandit Problem. *SIAM Journal on Computing*, 32(1), 48–77. DOI: [10.1137/S0097539701398375](https://doi.org/10.1137/S0097539701398375).
6. Bifet, A., & Gavaldà, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SIAM SDM 2007*. DOI: [10.1137/1.9781611972771.42](https://doi.org/10.1137/1.9781611972771.42).
7. Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). Dark Experience for General Continual Learning: a Strong, Simple Baseline. *NeurIPS 2020*. [arXiv:2004.07211](https://arxiv.org/abs/2004.07211).
8. Caccia, M., et al. (2020). Online Fast Adaptation and Knowledge Accumulation (OSAKA): a New Approach to Continual Learning. *NeurIPS 2020*. [arXiv:2003.05856](https://arxiv.org/abs/2003.05856).
9. Chaudhry, A., Ranzato, M., Rohrbach, M., & Elhoseiny, M. (2019a). Efficient Lifelong Learning with A-GEM. *ICLR 2019*. [arXiv:1812.00420](https://arxiv.org/abs/1812.00420).
10. Chaudhry, A., Rohrbach, M., Elhoseiny, M., Ajanthan, T., Dokania, P. K., Torr, P. H. S., & Ranzato, M. (2019b). On Tiny Episodic Memories in Continual Learning. *ICML 2019 Workshop / arXiv*. [arXiv:1902.10486](https://arxiv.org/abs/1902.10486).
11. De Lange, M., Aljundi, R., Masana, M., Parisot, S., Jia, X., Leonardis, A., Slabaugh, G., & Tuytelaars, T. (2022). A Continual Learning Survey: Defying Forgetting in Classification Tasks. *IEEE TPAMI*, 44(7), 3366–3385. DOI: [10.1109/TPAMI.2021.3057446](https://doi.org/10.1109/TPAMI.2021.3057446); [arXiv:1909.08383](https://arxiv.org/abs/1909.08383).
12. Farquhar, S., & Gal, Y. (2018). Towards Robust Evaluations of Continual Learning. *arXiv preprint* [arXiv:1805.09733](https://arxiv.org/abs/1805.09733).
13. French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, 3(4), 128–135. DOI: [10.1016/S1364-6613(99)01294-2](https://doi.org/10.1016/s1364-6613(99)01294-2).
14. Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *ICML 2016*. [arXiv:1506.02142](https://arxiv.org/abs/1506.02142).
15. Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). Learning with Drift Detection. *SBIA 2004*, LNCS 3171, 286–295. DOI: [10.1007/978-3-540-28645-5_29](https://doi.org/10.1007/978-3-540-28645-5_29).
16. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A Survey on Concept Drift Adaptation. *ACM Computing Surveys*, 46(4), Article 44. DOI: [10.1145/2523813](https://doi.org/10.1145/2523813).
17. Grossberg, S. (1987). Competitive learning: From interactive activation to adaptive resonance. *Cognitive Science*, 11(1), 23–63.
18. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).
19. Harries, M. (1999). Splice-2 Comparative Evaluation: Electricity Pricing. Technical Report, University of New South Wales.
20. Hendrycks, D., & Dietterich, T. G. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. *ICLR 2019*. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261).
21. Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526. DOI: [10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114); [arXiv:1612.00796](https://arxiv.org/abs/1612.00796).
22. Koh, H., Kim, D., Ha, J.-W., & Choi, J. (2022). Online Continual Learning on Class Incremental Blurry Task Configuration with Anytime Inference. *ICLR 2022*. [arXiv:2110.10031](https://arxiv.org/abs/2110.10031).
23. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*. [arXiv:1612.01474](https://arxiv.org/abs/1612.01474).
24. Li, X., Li, L., Coppola, M., Lomonaco, V., & Carta, A. (2026). STABLE: A Continual Learning Optimizer with Adaptive Drift Control. *NeurIPS 2026*. [arXiv:2611.10655](https://arxiv.org/abs/2611.10655).
25. Li, Z., & Hoiem, D. (2018). Learning without Forgetting. *IEEE TPAMI*, 40(12), 2935–2947 (earlier version ECCV 2016). DOI: [10.1109/TPAMI.2017.2773081](https://doi.org/10.1109/TPAMI.2017.2773081); [arXiv:1606.09282](https://arxiv.org/abs/1606.09282).
26. Lomonaco, V., et al. (2021). Avalanche: an End-to-End Library for Continual Learning. *CVPR Workshops 2021*. [arXiv:2104.00405](https://arxiv.org/abs/2104.00405).
27. Lopez-Paz, D., & Ranzato, M. (2017). Gradient Episodic Memory for Continual Learning. *NeurIPS 2017*. [arXiv:1706.08840](https://arxiv.org/abs/1706.08840).
28. Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2019). Learning under Concept Drift: A Review. *IEEE TKDE*, 31(12), 2346–2363. DOI: [10.1109/TKDE.2018.2876857](https://doi.org/10.1109/TKDE.2018.2876857).
29. Mai, Z., Li, R., Jeong, J., Quispe, D., Kim, H., & Sanner, S. (2022). Online Continual Learning in Image Classification: An Empirical Survey. *Neurocomputing*, 469, 28–51.
30. Mallya, A., & Lazebnik, S. (2018). PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning. *CVPR 2018*. [arXiv:1711.05769](https://arxiv.org/abs/1711.05769).
31. McCloskey, M., & Cohen, N. J. (1989). Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem. *Psychology of Learning and Motivation*, 24, 109–165. DOI: [10.1016/S0079-7421(08)60536-8](https://doi.org/10.1016/S0079-7421(08)60536-8).
32. Montiel, J., et al. (2021). River: machine learning for streaming data in Python. *JMLR*, 22(110), 1–8. [arXiv:2012.04740](https://arxiv.org/abs/2012.04740).
33. Mundt, M., Lang, S., Delfosse, Q., & Kersting, K. (2021). CLEVA-Compass: A Continual Learning EValuation Assessment Compass to Promote Research Transparency and Comparability. [arXiv:2110.03331](https://arxiv.org/abs/2110.03331).
34. Niu, S., Wu, J., Zhang, Y., Chen, Y., Zheng, S., Zhao, P., & Tan, M. (2022). Efficient Test-Time Model Adaptation without Forgetting. *ICML 2022*. [arXiv:2204.02610](https://arxiv.org/abs/2204.02610).
35. Niu, S., Wu, J., Zhang, Y., Wen, Z., Chen, Y., Zhao, P., & Tan, M. (2023). Towards Stable Test-Time Adaptation in Dynamic Wild World. *ICLR 2023*. [arXiv:2302.12400](https://arxiv.org/abs/2302.12400).
36. Ovadia, Y., et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. *NeurIPS 2019*. [arXiv:1906.02530](https://arxiv.org/abs/1906.02530).
37. Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1–2), 100–115. DOI: [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).
38. Prabhu, A., Torr, P. H. S., & Dokania, P. K. (2020). GDumb: A Simple Approach that Questions Our Progress in Continual Learning. *ECCV 2020*. [arXiv:2007.04546](https://arxiv.org/abs/2007.04546).
39. Prabhu, A., Hammoud, H. A. A. K., Dokania, P. K., Torr, P. H. S., Lim, S.-N., Ghanem, B., & Bibi, A. (2023). Computationally Budgeted Continual Learning: What Does Matter? *CVPR 2023*. [arXiv:2303.11165](https://arxiv.org/abs/2303.11165).
40. Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift in Machine Learning*. MIT Press. DOI: [10.7551/mitpress/9780262170055.001.0001](https://doi.org/10.7551/mitpress/9780262170055.001.0001).
41. Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS 2019*. [arXiv:1810.11953](https://arxiv.org/abs/1810.11953).
42. Rebuffi, S.-A., Kolesnikov, A., Sperl, G., & Lampert, C. H. (2017). iCaRL: Incremental Classifier and Representation Learning. *CVPR 2017*. [arXiv:1611.07725](https://arxiv.org/abs/1611.07725).
43. Rusu, A. A., et al. (2016). Progressive Neural Networks. *arXiv preprint* [arXiv:1606.04671](https://arxiv.org/abs/1606.04671).
44. Schwarz, J., Luketina, J., Czarnecki, W. M., Grabska-Barwinska, A., Teh, Y. W., Pascanu, R., & Hadsell, R. (2018). Progress & Compress: A scalable framework for continual learning. *ICML 2018*. [arXiv:1805.06370](https://arxiv.org/abs/1805.06370).
45. Serrà, J., Surís, D., Miron, M., & Karatzoglou, A. (2018). Overcoming Catastrophic Forgetting with Hard Attention to the Task. *ICML 2018*. [arXiv:1801.01423](https://arxiv.org/abs/1801.01423).
46. Souza, V. M. A., dos Reis, D. M., Maletzke, A. G., & Batista, G. E. A. P. A. (2020). Challenges in Benchmarking Stream Learning Algorithms with Real-World Data. *Data Mining and Knowledge Discovery*, 34(6), 1805–1858. DOI: [10.1007/s10618-020-00695-2](https://doi.org/10.1007/s10618-020-00695-2); [arXiv:2005.00113](https://arxiv.org/abs/2005.00113).
47. Street, W. N., & Kim, Y. (2001). A streaming ensemble algorithm (SEA) for large-scale classification. *ACM SIGKDD 2001*. DOI: [10.1145/502512.502568](https://doi.org/10.1145/502512.502568).
48. van de Ven, G. M., & Tolias, A. S. (2019). Three scenarios for continual learning. *arXiv preprint* [arXiv:1904.07734](https://arxiv.org/abs/1904.07734).
49. van de Ven, G. M., Tuytelaars, T., & Tolias, A. S. (2022). Three types of incremental learning. *Nature Machine Intelligence*, 4(12), 1185–1197. DOI: [10.1038/s42256-022-00568-3](https://doi.org/10.1038/s42256-022-00568-3).
50. Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software*, 11(1), 37–57. DOI: [10.1145/3147.3165](https://doi.org/10.1145/3147.3165).
51. Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). Tent: Fully Test-Time Adaptation by Entropy Minimization. *ICLR 2021*. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726).
52. Wang, L., Zhang, X., Su, H., & Zhu, J. (2024). A Comprehensive Survey of Continual Learning: Theory, Method and Application. *IEEE TPAMI*, 46(8), 5362–5383. DOI: [10.1109/TPAMI.2024.3367329](https://doi.org/10.1109/TPAMI.2024.3367329); [arXiv:2302.00487](https://arxiv.org/abs/2302.00487).
53. Wang, Q., Fink, O., Van Gool, L., & Dai, D. (2022). Continual Test-Time Domain Adaptation. *CVPR 2022*. [arXiv:2203.13591](https://arxiv.org/abs/2203.13591).
54. Zenke, F., Poole, B., & Ganguli, S. (2017). Continual Learning Through Synaptic Intelligence. *ICML 2017*. [arXiv:1703.04200](https://arxiv.org/abs/1703.04200).
