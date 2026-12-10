# ADAPTIVE-REASON: University Research Alignment (TU Darmstadt & Saarland University)

> **Independence & Attribution Notice:**  
> **ADAPTIVE-REASON** is a strictly independent MSc AI/ML research portfolio project conducted by the author. This document analyzes publicly documented research themes, degree curricula, and research groups at **TU Darmstadt** and **Saarland University (Saarland Informatics Campus)** solely to position the project's scientific relevance and methodological rigor. **No affiliation, collaboration, supervision, or endorsement by either university or any named faculty member is claimed or implied.**

---

## 1. Strategic Research Positioning

Top European research-oriented MSc programs in AI and Machine Learning evaluate independent research portfolios not by software feature count, but by:
1. **Scientific precision** (clear problem formulation, falsifiable hypotheses, and honest epistemic boundaries),
2. **Methodological hygiene** (transparent reporting, strong baselines, statistical significance, and reproducibility), and
3. **Thematic depth** in active core research pillars: continual and adaptive learning, distribution shift robustness, uncertainty quantification, and trustworthy/inspectable AI decision-making.

Both **TU Darmstadt** and **Saarland University** are major European hubs in these exact areas, with complementary emphases that ADAPTIVE-REASON directly reflects.

---

## 2. Alignment with TU Darmstadt

### 2.1 Target Degree Program & Ecosystem
- **Degree Program:** **M.Sc. Artificial Intelligence and Machine Learning (AIM)**, Department of Computer Science, TU Darmstadt (4 semesters, 120 CP, taught in English; covers Foundations of AI, AI Models & Methods, AI Systems, AI Domains & Applications, Seminars/Labs, and a 30 CP Master's Thesis).
- **Research Ecosystem:** **hessian.AI** (The Hessian Center for Artificial Intelligence, anchored at TU Darmstadt and connecting 13 Hessian universities) and the **Centre for Cognitive Science**, advancing foundational and reliable "Third Wave of AI" systems capable of adaptive reasoning and learning.
- **Dedicated Curricular Link:** TU Darmstadt's Department of Computer Science offers specialized Master's coursework in ***Continual Machine Learning*** (covering catastrophic forgetting mitigation, dynamic architectures, active data selection, and domain transfer).

### 2.2 Verified Research Groups & Thematic Resonance

| TU Darmstadt Group / Lab | Verified Leadership | Publicly Documented Research Themes | How ADAPTIVE-REASON Aligns |
| :--- | :--- | :--- | :--- |
| **Artificial Intelligence and Machine Learning Lab (AIML)** | Prof. Dr. Kristian Kersting | Statistical relational AI, probabilistic reasoning, neuro-symbolic AI, trustworthy human-centered AI, Never-Ending Reasoning and Learning (NERL), and continual learning evaluation methodology (**CLEVA-Compass**, Mundt, Lang, Delfosse, & Kersting, 2021) | ADAPTIVE-REASON directly adopts **CLEVA-Compass** evaluation transparency standards and investigates combining continuous data-driven learning with explicit, inspectable decision-level adaptation control (bridging learning and reasoning under non-stationarity). |
| **Adaptive Bayesian Intelligence (ABI) Team** | Prof. Mohammad Emtiyaz Khan, Ph.D. | Adaptive Bayesian methods bridging optimization and Bayesian inference, principled uncertainty estimation, and continual adaptation without catastrophic forgetting | Directly resonates with ADAPTIVE-REASON's use of epistemic uncertainty estimation to gate online updates, protect prior knowledge (Laplace/Fisher-style regularization), and maintain calibrated predictions under distribution shift. |
| **Visual Inference Lab (VisInf)** & **Multimodal AI Lab (MAI)** | Prof. Dr. Stefan Roth (VisInf); Prof. Dr. Marcus Rohrbach, Prof. Anna Rohrbach, Prof. Dr. Simone Schaub-Meyer (MAI / VisInf) | Computer vision, learning with limited supervision, visual continual learning, reliable AI, distribution shift robustness, and multimodal grounded learning | Aligns with ADAPTIVE-REASON's visual continual learning benchmarks (Split CIFAR-100, CIFAR-100-C, DomainNet-Mini) and its emphasis on reliability and calibration under visual domain shifts. |
| **Intelligent Autonomous Systems (IAS)** | Prof. Ph.D. Jan Peters | Robot learning, reinforcement learning, imitation learning, and sample-efficient adaptive control in non-stationary physical environments | Aligns with ADAPTIVE-REASON's formulation of sequential, budget-constrained adaptation and bandit/decision-theoretic control under shifting environment dynamics. |

### 2.3 Portfolio Signal for TU Darmstadt Admissions
By explicitly incorporating **CLEVA-Compass** reporting dimensions (Mundt et al., 2021), confronting the **budgeted continual learning** critique (Prabhu et al., 2023), and emphasizing **inspectable, uncertainty-aware adaptive control**, ADAPTIVE-REASON demonstrates direct readiness for TU Darmstadt's M.Sc. AIM research culture.

---

## 3. Alignment with Saarland University (Saarland Informatics Campus)

### 3.1 Target Degree Programs & Ecosystem
- **Degree Programs:** **M.Sc. Data Science and Artificial Intelligence (DSAI)** and **M.Sc. Computer Science**, hosted on the **Saarland Informatics Campus (SIC)** in Saarbrücken.
- **Research Ecosystem:** Uniquely dense colocation of **Saarland University's Department of Computer Science**, the **Max Planck Institute for Informatics (MPI-INF)**, the **Max Planck Institute for Software Systems (MPI-SWS)**, the **CISPA Helmholtz Center for Information Security**, and the **German Research Center for Artificial Intelligence (DFKI)**.
- **Interdisciplinary Initiative:** DFG Research Training Group (RTG) ***"Neuroexplicit Models of Language, Vision, and Action"*** (Spokesperson: Prof. Dr. Alexander Koller, uniting Saarland University, DFKI, MPI-INF, MPI-SWS, and CISPA) — focusing on combining neural learning with explicit, inspectable models for safer and more reliable AI.

### 3.2 Verified Research Groups & Thematic Resonance

| Saarland Informatics Campus Group / Institution | Verified Leadership | Publicly Documented Research Themes | How ADAPTIVE-REASON Aligns |
| :--- | :--- | :--- | :--- |
| **Machine Learning Group** (Saarland University) | Prof. Dr. Isabel Valera | Trustworthy, fair, interpretable, and robust machine learning for high-stakes decision-making; probabilistic modeling on complex real-world data | Aligns with ADAPTIVE-REASON's focus on **trustworthy adaptation**: tracking Expected Calibration Error ($\text{ECE}$), Worst-Regime Accuracy, and transparent decision-theoretic strategy selection rather than opaque black-box heuristics. |
| **Causal Machine Learning Group** (Saarland University) | Prof. Dr. Sara Magliacane | Causal representation learning, causal discovery across heterogeneous environments, and causality-inspired ML for handling distribution shifts, domain adaptation, and non-stationary environments | Directly resonates with ADAPTIVE-REASON's central problem of distinguishing *covariate shift* ($P(X)$ changes) from *real concept drift* ($P(Y \mid X)$ changes) and adapting reliably across heterogeneous non-stationary regimes. |
| **Computer Vision and Machine Learning** (MPI-INF / Saarland University) | Prof. Dr. Bernt Schiele | Computer vision, pattern recognition, robust visual generalization, out-of-distribution robustness, and continual/open-world visual learning | Aligns with ADAPTIVE-REASON's systematic evaluation on corrupted, rotated, class-incremental, and multi-domain visual streams (CIFAR-100-C, Split CIFAR-100, DomainNet-Mini). |
| **Trustworthy Machine Learning / Scalable Learning & Perception** (CISPA / Saarland University) | Prof. Dr. Mario Fritz | Trustworthy AI, robustness, safety, and resilience of machine learning models under adversarial or shifted operating conditions | Aligns with ADAPTIVE-REASON's noise-robust adaptation suite (Regime E8: symmetric/asymmetric label noise and corruption bursts) and failure-mode auditing ("failing loudly" under shift). |
| **Exploratory Data Analysis Group** (CISPA / Saarland University) | Prof. Dr. Jilles Vreeken | Pattern discovery, causal inference, anomaly/distribution-change detection, and robust data-driven analysis | Resonates with ADAPTIVE-REASON's statistical change detection and shift-type characterization across streaming tabular and representation spaces. |
| **Foundations of Artificial Intelligence (FAI)** (Saarland University) | Prof. Dr. Jörg Hoffmann | Automated planning, structured decision-making, neuro-symbolic/neuroexplicit AI, and formal reliability/safety guarantees | Resonates conceptually with designing an **explicit, auditable controller** that reasons over observable reliability telemetry and explicit resource constraints to govern neural adaptation. |

### 3.3 Portfolio Signal for Saarland University Admissions
Saarland's ecosystem strongly prizes **mathematical clarity, statistical rigor, causal/distributional thinking, and trustworthy/neuroexplicit AI**. ADAPTIVE-REASON positions itself directly at this intersection by formalizing Budgeted Non-Stationary Continual Learning (B-NSCL), enforcing rigorous hypothesis falsification and statistical testing, and evaluating calibration and worst-regime safety alongside accuracy.

---

## 4. Official Sources Consulted (Verified Public Institutional Pages)

- TU Darmstadt Department of Computer Science & M.Sc. Artificial Intelligence and Machine Learning: [tu-darmstadt.de](https://www.tu-darmstadt.de/)
- hessian.AI (The Hessian Center for Artificial Intelligence): [hessian.ai](https://hessian.ai/)
- Saarland University & Saarland Informatics Campus (M.Sc. DSAI / Faculty Directory): [saarland-informatics-campus.de](https://www.saarland-informatics-campus.de/) and [uni-saarland.de](https://www.uni-saarland.de/)
- CISPA Helmholtz Center for Information Security: [cispa.de](https://cispa.de/)
- Max Planck Institute for Informatics (MPI-INF): [mpi-inf.mpg.de](https://www.mpi-inf.mpg.de/)
- Mundt, M., Lang, S., Delfosse, Q., & Kersting, K. (2021). CLEVA-Compass: A Continual Learning EValuation Assessment Compass to Promote Research Transparency and Comparability. [arXiv:2110.03331](https://arxiv.org/abs/2110.03331).
