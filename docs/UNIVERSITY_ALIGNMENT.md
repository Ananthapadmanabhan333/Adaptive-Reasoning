# ADAPTIVE-REASON: University Research Alignment (TU Darmstadt & Saarland University)

> **Independence & Non-Endorsement Notice:**  
> **ADAPTIVE-REASON** is a strictly independent MSc AI/ML research portfolio project. All institutional themes and research groups referenced below are drawn exclusively from publicly available official university sources. **No affiliation, supervision, collaboration, or endorsement by TU Darmstadt, Saarland University, hessian.AI, MPI-INF, CISPA, DFKI, or any named faculty member is claimed or implied.**

---

## 1. Relevance to TU Darmstadt

### Target Program & Institutional Ecosystem
- **M.Sc. Artificial Intelligence and Machine Learning (AIM)**, Department of Computer Science, TU Darmstadt (4 semesters, 120 CP, English-taught, research-oriented; includes dedicated Master's coursework in ***Continual Machine Learning***).
- Anchored within **hessian.AI** (The Hessian Center for Artificial Intelligence) and the **Centre for Cognitive Science**.

### Thematic Alignment with Verified TU Darmstadt Research Pillars

| TU Darmstadt Pillar / Verified Group | Publicly Documented Focus | Concrete Evidence Demonstrated in ADAPTIVE-REASON |
| :--- | :--- | :--- |
| **Machine Learning & Reliable AI** — *Artificial Intelligence and Machine Learning Lab (AIML)*, Prof. Dr. Kristian Kersting | Statistical relational AI, neuro-symbolic learning & reasoning, trustworthy AI, Never-Ending Reasoning and Learning (NERL), and **CLEVA-Compass** continual learning evaluation standards (Mundt, Lang, Delfosse, & Kersting, 2021) | Direct adoption of **CLEVA-Compass** reporting transparency (`METHODOLOGY.md`, `REPRODUCIBILITY_CHECKLIST.md`), explicit separation of data-driven representation learning from an inspectable decision-theoretic adaptation controller, and 838 raw archived runs with zero omitted failures. |
| **Adaptive Intelligent Systems** — *Adaptive Bayesian Intelligence (ABI) Team*, Prof. Mohammad Emtiyaz Khan, Ph.D. | Adaptive Bayesian methods unifying optimization and uncertainty estimation to enable continual learning without catastrophic forgetting | Explicit decomposition of raw softmax confidence vs. MC-Dropout / Deep Ensemble epistemic mutual information and post-hoc Temperature Scaling (ECE), alongside Laplace/Fisher EWC consolidation and empirical audit of per-sample vs. batch-averaged empirical Fisher estimation. |
| **Visual Perception & Reliable Multimodal AI** — *Visual Inference Lab (VisInf)* & *Multimodal AI Lab (MAI)* (Prof. Dr. Stefan Roth, Prof. Dr. Marcus Rohrbach, Prof. Anna Rohrbach, Prof. Dr. Simone Schaub-Meyer) | Visual learning with limited supervision, robustness under distribution shift, reliable AI, and open-world/continual visual adaptation | Multi-seed evaluation on visual domain/class-incremental benchmarks (Rotated MNIST, Permuted MNIST, CPU-scoped Split CIFAR-100) and candid engineering preparation for GPU-scaled ResNet-18 CIFAR-100-C and DomainNet-Mini. |
| **Data-Driven Decision & Adaptive Control Systems** — *Intelligent Autonomous Systems (IAS)*, Prof. Ph.D. Jan Peters | Sample-efficient sequential adaptation, reinforcement learning, and control in non-stationary environments | Direct empirical comparison of an inspectable decision-theoretic controller (`ADAPTIVE-REASON-DT`) against a non-stationary discounted EXP3 bandit (`ADAPTIVE-REASON-Bandit`) under explicit cumulative compute constraints. |

---

## 2. Relevance to Saarland University (Saarland Informatics Campus)

### Target Programs & Institutional Ecosystem
- **M.Sc. Data Science and Artificial Intelligence (DSAI)** and **M.Sc. Computer Science** on the **Saarland Informatics Campus (SIC)**, uniting Saarland University with **MPI-INF**, **MPI-SWS**, **CISPA Helmholtz Center for Information Security**, and **DFKI**, plus the DFG Research Training Group ***"Neuroexplicit Models of Language, Vision, and Action"*** (Spokesperson: Prof. Dr. Alexander Koller).

### Thematic Alignment with Verified Saarland University Research Pillars

| Saarland Informatics Campus Pillar / Verified Group | Publicly Documented Focus | Concrete Evidence Demonstrated in ADAPTIVE-REASON |
| :--- | :--- | :--- |
| **Trustworthy & Interpretable Machine Learning** — *Machine Learning Group* (Saarland University), Prof. Dr. Isabel Valera | Trustworthy, interpretable, fair, and robust machine learning for high-stakes decision-making | Every strategy selection decision is auditable via logged causal telemetry (`decisions.json` + interactive Decision Inspector), accompanied by Worst-Regime Accuracy, Expected Calibration Error ($\text{ECE}$), and transparent reporting of failure boundaries. |
| **Distribution Shift & Non-Stationary Environments** — *Causal Machine Learning Group* (Saarland University), Prof. Dr. Sara Magliacane | Causality-inspired ML, causal discovery across heterogeneous environments, and principled generalization under distribution shift | Formal separation of **covariate shift** ($P(X)$ changes), **label shift** ($P(Y)$ changes / novel classes), and **real concept drift** ($P(Y \mid X)$ changes), empirically demonstrating via ablations why static historical-logit preservation fails under real $P(Y \mid X)$ drift. |
| **Continual & Robust Visual Learning** — *Computer Vision and Machine Learning* (MPI-INF / Saarland University), Prof. Dr. Bernt Schiele | Out-of-distribution generalization, robust visual perception, and open-world/continual recognition | Reproducible vision continual learning benchmark suite with held-out clean regime probes tracking Forward Transfer, Backward Transfer, and Forgetting curves over time. |
| **Reliable Intelligent Systems & Security** — *Trustworthy Machine Learning* (Prof. Dr. Mario Fritz, CISPA/UdS) & *Exploratory Data Analysis* (Prof. Dr. Jilles Vreeken, CISPA/UdS) | Resilience under noisy/shifted/adversarial conditions, statistical anomaly & shift discovery, trustworthy AI | Dedicated 25% label-noise stress condition (`noisy_data`), multi-signal shift detection (`BBSD` KS+MMD + `ADWIN` + `Page-Hinkley`), and strict API security (Pydantic allowlists, zero arbitrary code execution). |
| **Explicit Reasoning & Decision Control** — *Foundations of Artificial Intelligence (FAI)* (Prof. Dr. Jörg Hoffmann, UdS) & *Neuroexplicit RTG* | Combining neural representations with explicit, inspectable structured decision mechanisms for reliable AI | `ADAPTIVE-REASON-DT` instantiates a neuroexplicit-inspired separation between neural representation learners and an explicit, auditable rule/state-machine controller governing adaptation under explicit resource invariants. |

---

## 3. Official Institutional Sources Verified

- TU Darmstadt & M.Sc. AIM: [tu-darmstadt.de](https://www.tu-darmstadt.de/) · [hessian.ai](https://hessian.ai/)
- Saarland University & Saarland Informatics Campus: [uni-saarland.de](https://www.uni-saarland.de/) · [saarland-informatics-campus.de](https://www.saarland-informatics-campus.de/)
- Affiliated SIC Institutes: [mpi-inf.mpg.de](https://www.mpi-inf.mpg.de/) · [cispa.de](https://cispa.de/)
- Detailed Phase 0 institutional notes: [`docs/research/UNIVERSITY_ALIGNMENT.md`](file:///e:/Adaptive%20Reason/docs/research/UNIVERSITY_ALIGNMENT.md)
