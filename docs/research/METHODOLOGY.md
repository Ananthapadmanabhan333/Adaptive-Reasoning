# ADAPTIVE-REASON: Experimental Methodology, Benchmarks, and Evaluation Protocol

This document defines the controlled experimental design, benchmark suite, dataset licensing and limitations, baseline specifications, evaluation metrics, and reproducibility standards required to rigorously test Hypotheses **H1–H4** without methodological bias.

---

## 1. Guiding Methodological Principles

The experimental protocol adheres to four established standards from continual learning and streaming evaluation literature:

1. **Prequential (Test-Then-Train) Streaming Protocol** (Gama et al., 2014): Every arriving batch $B_t$ is evaluated *before* model parameters are updated on $B_t$, measuring true online generalization without look-ahead leakage.
2. **CLEVA-Compass Transparency** (Mundt et al., 2021): Every experiment explicitly specifies task-boundary availability (none/task-free by default), test-time task identity (none for Domain-IL/Class-IL; explicit only for Task-IL reference runs), pretraining status (none/from-scratch by default; explicitly tagged if pretrained), memory footprint, and compute budget.
3. **Strict Compute & Memory Parity** (Prabhu et al., 2023): All methods—including controller sensing, uncertainty passes, shift tests, and retention probes—are profiled in exact **FLOPs** (or MACs) and **bytes** (exemplars + Fisher matrices + saved logits + reference weights) and constrained to equalized total budgets $(M, C_{\text{total}})$.
4. **Disjoint Validation Tuning** (Chaudhry et al., 2019a): Hyperparameters for all baselines and adaptive controllers are selected on disjoint validation streams/seeds and locked prior to test evaluation.

---

## 2. Controlled Experimental Regimes (8 Mandatory Suites)

Every proposed controller and baseline is evaluated across eight systematically designed regimes that isolate distinct failure modes:

| # | Regime | Experimental Design | Primary Hypotheses Tested | Key Failure Mode Exposed |
| :---: | :--- | :--- | :---: | :--- |
| **E1** | **Stationary Distribution** | i.i.d. single-distribution stream (no shift) over $T$ batches | H1 (negative control), H3 (FPR), H4 (compute saving) | False-alarm drift triggers; unjustified controller compute overhead |
| **E2** | **Abrupt Distribution Shifts** | Instantaneous step changes at known timestamps $t^*$ (sudden rotation jump, domain switch, or SEA hyperplane switch) | H1, H3 | Slow periodic retraining recovery; rigid regularization intransigence |
| **E3** | **Gradual Distribution Shifts** | Probabilistic mixture shifting smoothly from $P_A \to P_B$ over transition window $W$ (e.g., increasing corruption severity $1 \to 5$ or smooth angle sweep) | H1, H2, H3 | Threshold-based abrupt detectors missing slow drift; gradual representation collapse |
| **E4** | **Recurring Distributions** | Cyclical schedule $A \to B \to A \to C \to A$ (e.g., recurring domains, rotations, or SEA concepts) | H1, H2 | Catastrophic forgetting in drift-reset methods; benefits of selective retention |
| **E5** | **Sequential Learning Tasks** | Canonical **Task-IL**, **Domain-IL**, and **Class-IL** protocols (van de Ven et al., 2022) + **i-Blurry** task-free transitions (Koh et al., 2022) | H1, H2 | Regularization collapse in Class-IL; inter-task boundary interference |
| **E6** | **Memory-Constrained Learning** | Sweep total memory cap $M \in \{0, 200, 500, 2000\}$ exemplars (converting Fisher/reference states into equivalent byte budgets) | H2, H4 | Buffer overfitting at tiny $M$; collapse when $M = 0$ disables replay |
| **E7** | **Computationally Constrained Learning** | Strict total FLOPs cap $C_{\text{total}} \in \{0.25\times, 0.5\times, 1.0\times, 2.0\times\}$ of online SGD baseline (Prabhu et al., 2023), charging $c_{\text{ctrl}}$ | H1, H4 | Expensive projection/scoring overhead (GEM, MIR) or controller overhead losing to uniform ER |
| **E8** | **Noisy Incoming Data** | Inject symmetric/asymmetric label noise $\eta \in \{0\%, 10\%, 20\%, 30\%\}$ and transient input corruption bursts on both stationary and shifting streams | H2, H3 | Replay buffer poisoning; error-only drift detectors triggering destructive resets on noise |

### Composite Multi-Regime Stress Benchmark (Primary Testbed for H1 & H4)
In addition to isolated suites E1–E8, ADAPTIVE-REASON constructs **Multi-Regime Composite Streams** (e.g., `Stationary → Abrupt Covariate Shift → Stationary → Class-IL Expansion → Label Noise Burst → Real Concept Drift → Recurring Domain A`) where ground-truth regime transitions are logged solely for *offline evaluation* (never exposed to the learner). This directly tests whether dynamic strategy selection beats every fixed strategy when the operating environment itself changes character over time.

---

## 3. Benchmarks, Datasets, Feasibility, Licenses, and Limitations

| Benchmark | Source & Citation | Shift / Scenario Type | Feasibility & Proposed Scope | Verified License / Terms of Use | Known Scientific Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rotated MNIST** | Derived from MNIST (LeCun et al., 1998, DOI: `10.1109/5.726791`) | Domain-IL; abrupt, gradual, and recurring covariate shift (angles $0^\circ \dots 180^\circ$) | **High feasibility** (CPU/single GPU; fast prototyping & multi-seed sweeps; 60k train / 10k test, $28\times28$ grayscale) | **CC BY-SA 3.0** (attribution to LeCun, Cortes, Burges; ShareAlike for derivatives) | Low visual complexity; spatially simple; over-estimates effectiveness of lightweight regularizers compared to natural RGB images (Farquhar & Gal, 2018) |
| **Permuted MNIST** | MNIST + fixed pixel permutations (Kirkpatrick et al., 2017; LeCun et al., 1998) | Domain-IL; abrupt synthetic shift | **High feasibility** (fast sanity check & historical comparability with EWC/GEM/A-GEM papers) | **CC BY-SA 3.0** (derived from MNIST) | Widely criticized as an *unrealistic* benchmark (Farquhar & Gal, 2018; van de Ven et al., 2022) because pixel permutations destroy spatial structure and yield artificially orthogonal input subspaces. Included strictly for legacy comparability, **never** as sole proof of performance. |
| **Split CIFAR-100 (+ CIFAR-100-C)** | CIFAR-100 (Krizhevsky, 2009); Common Corruptions (Hendrycks & Dietterich, 2019, `arXiv:1903.12261`) | Class-IL & Task-IL (10 tasks × 10 classes or 20 tasks × 5 classes) + gradual/abrupt corruption covariate shift | **High feasibility** (single GPU, ResNet-18; 50k train / 10k test, $32\times32$ RGB, 100 classes) | CIFAR: academic research terms (commonly distributed under **CC BY 4.0** via modern dataset hubs; parent Tiny Images collection was retracted due to uncurated web data concerns—only curated CIFAR-100 subset is used). CIFAR-C code/corruptions: Apache 2.0 / research use. | Low resolution ($32\times32$) limits transferability to high-resolution perception; small per-class sample count (500 train/class) amplifies variance under tiny replay buffers. |
| **DomainNet (Feasibility-Scoped: DomainNet-Mini)** | Peng et al. (ICCV 2019, `arXiv:1812.01754`) — 6 domains (*Clipart, Infograph, Painting, Quickdraw, Real, Sketch*), 345 classes, ~0.6M images | Realistic high-resolution Domain-IL, recurring domains, and cross-domain Class-IL | **Conditional feasibility:** Full 0.6M-image DomainNet is compute-prohibitive for multi-seed budgeted sweeps on a single workstation GPU. **Scoped Protocol:** Use a deterministic, stratified **DomainNet-Mini** subset (e.g., 4 domains: *Real, Painting, Clipart, Sketch*; 50–100 balanced classes; $128\times128$ or $224\times224$ ResNet-18) executed as Phase 3 scalability validation once core results stabilize on CIFAR-100. | **Non-profit academic research & educational use only** (fair-use / web-aggregated image restrictions; must cite Peng et al., 2019; no commercial redistribution). | Contains known label noise (especially in *Quickdraw* and *Infograph*) and severe class imbalance across domains—requiring explicit subset stratification and clean documentation. |
| **SEA Concepts** | Street & Kim (KDD 2001, DOI: `10.1145/502512.502568`); via **River** (Montiel et al., 2021) | Tabular stream with abrupt and recurring **real concept drift** ($x_1 + x_2 \le \theta_k$) + tunable label noise | **High feasibility** (CPU; instant multi-seed runs; exact drift ground truth) | River library: **BSD-3-Clause**; synthetic generator is open mathematical specification | Low-dimensional (3 features, 2 informative) linear boundary; does not stress deep representation learning, so paired with visual benchmarks. |
| **Electricity (ELEC2)** | Harries (1999); widely distributed via OpenML / River | Real-world tabular stream (45,312 instances) with natural seasonality and shifting market demand | **High feasibility** (CPU; standard real-world drift benchmark) | Open academic benchmark distribution (OpenML / River; verify provenance metadata at download) | Known **temporal autocorrelation** (labels strongly correlated with previous timestamp); naïve persistence models can appear deceptively strong, so results must be interpreted alongside autocorrelation-free streams (Souza et al., 2020). |
| **INSECTS** | Souza et al. (DMKD 2020, DOI: `10.1007/s10618-020-00695-2`, `arXiv:2005.00113`) | Real-world optical sensor streams with **known ground-truth abrupt, gradual, incremental, and imbalanced concept drifts** induced by ambient temperature changes | **High feasibility** (CPU/GPU; tabular/spectral features; up to ~50k–350k instances across variants) | Open academic research repository (USP Data Stream Repository; cite Souza et al., 2020) | Tabular sensor features rather than raw images; serves as high-validity real-world bridge between synthetic drift streams and visual CL benchmarks. |
| **Controlled Synthetic Distribution Streams (CSDS)** | Custom parametric generator (ADAPTIVE-REASON) | Exact ground-truth control over: Stationary, Covariate Shift (mean/covariance shift), Real Concept Drift (rotating decision hyperplane), Class Emergence, Recurring Regimes, and Label Noise $\eta$ | **High feasibility** (CPU; deterministic seed control; exact ground-truth $t^*$, shift type, and Bayes-optimal error ceiling) | Original open-source research code (MIT / Apache-2.0) | Synthetic geometry cannot capture natural-image texture complexity; used specifically for **unit verification of shift-type identifiability, exact detection delay ($\Delta t_{\text{det}}$), false alarm rate ($\text{FPR}$), and oracle upper bounds**. |

---

## 4. Backbone Architectures and Baseline Specifications

### 4.1 Model Backbones
- **Tabular / Synthetic / MNIST Streams:** 2-layer MLP (256–400 hidden units, ReLU, optional Dropout $p=0.1$ for MC-Dropout uncertainty ablation).
- **CIFAR-100 / CIFAR-100-C / DomainNet-Mini:** Standard **ResNet-18** (with LayerNorm/GroupNorm ablation alongside BatchNorm to isolate BN-statistics instability identified by Niu et al., 2023).

### 4.2 Baseline Suite (All Evaluated Under Matched $(M, C_{\text{total}})$)
1. **Lower / Upper Reference Bounds:**
   - **Naive Online SGD (Fine-Tuning):** Plasticity reference (no forgetting protection).
   - **Joint / Cumulative Offline Oracle:** Upper bound with unrestricted access to all non-obsolete seen data.
   - **Oracle Regime-Switching Controller:** Selects the ground-truth optimal strategy per regime (measures controller regret).
2. **Fixed Continual Learning Baselines:**
   - **Online EWC** (Kirkpatrick et al., 2017; Schwarz et al., 2018) — parameter regularization.
   - **MAS** (Aljundi et al., 2018) — unsupervised parameter regularization.
   - **LwF** (Li & Hoiem, 2018) — functional distillation regularization.
   - **Experience Replay (ER)** with reservoir sampling (Chaudhry et al., 2019b; Vitter, 1985) — primary compute-budgeted strong baseline (Prabhu et al., 2023).
   - **A-GEM** (Chaudhry et al., 2019a) — averaged gradient projection replay.
   - **DER++** (Buzzega et al., 2020) — static hybrid replay + logit distillation.
   - **GDumb** (Prabhu et al., 2020) — memory-only reference baseline at checkpoints.
3. **Adaptation & Drift Baselines:**
   - **Periodic Retraining / Periodic Replay** (fixed interval $P$, matched total FLOPs) — direct comparator for H3.
   - **Tent / EATA-style TTA** (Wang et al., 2021; Niu et al., 2022) — lightweight covariate-shift baseline.
   - **ADWIN + Reset/Retrain** (Bifet & Gavaldà, 2007) — classical concept-drift baseline.
   - **AMR-inspired Drift-Realigned Replay** (Ashrafee et al., 2025) — strong drift-aware replay comparator.
4. **Proposed ADAPTIVE-REASON Variants:**
   - **ADAPTIVE-REASON-DT:** Inspectable decision-theoretic state-machine controller over strategy portfolio $\mathcal{S}$.
   - **ADAPTIVE-REASON-Bandit:** Budget-penalized non-stationary contextual/EXP3-style bandit controller over $\mathcal{S}$.

---

## 5. Evaluation Metrics

All experiments log a unified metric vector across four scientific dimensions:

### 5.1 Adaptation & Accuracy
- **Anytime Prequential Accuracy ($\text{AUC}_{\text{acc}}$):** $\frac{1}{T} \sum_{t=1}^T \text{Acc}(f_{\theta_{t-1}}, B_t)$ (captures continuous online adaptability; Koh et al., 2022).
- **Final Average Accuracy ($A_T$):** $\frac{1}{K} \sum_{k=1}^K a_{T,k}$, where $a_{T,k}$ is accuracy on non-obsolete task/domain $k$ after finishing the stream (Lopez-Paz & Ranzato, 2017).
- **Worst-Regime Accuracy:** $\min_{r \in \mathcal{R}} \text{Acc}_r$ (exposes catastrophic failure hidden by macro-averages).

### 5.2 Knowledge Retention & Transfer
- **Average Forgetting ($F_T$):** $\frac{1}{K-1} \sum_{k=1}^{K-1} \max_{j \in \{k,\dots,T-1\}} (a_{j,k} - a_{T,k})$ (Chaudhry et al., 2019a).
- **Backward Transfer ($BWT$):** $\frac{1}{K-1} \sum_{k=1}^{K-1} (a_{T,k} - a_{k,k})$ (positive indicates retroactive improvement; negative indicates forgetting; Lopez-Paz & Ranzato, 2017).
- **Forward Transfer ($FWT$):** Zero-shot or initial prequential gain on a newly introduced task relative to random initialization.

### 5.3 Change Detection, Recovery & Calibration Reliability
- **Detection Delay ($\Delta t_{\text{det}}$):** Number of batches between ground-truth shift $t^*$ and first valid alarm (on synthetic, rotated, corrupted, and INSECTS streams).
- **Post-Shift Recovery Time ($\tau_{\text{rec}}$):** Number of batches post-$t^*$ until prequential accuracy recovers within $2\%$ of the post-shift steady-state baseline.
- **False Alarm Rate ($\text{FPR}$):** Fraction of stationary or noise-only windows erroneously triggering structural shift alarms.
- **Expected Calibration Error ($\text{ECE}$)** (Guo et al., 2017) & **Negative Log-Likelihood ($\text{NLL}$)** (Ovadia et al., 2019): Quantifies whether adaptation preserves trustworthy probability calibration under shift.

### 5.4 Resource Efficiency & Accounting
- **Cumulative FLOPs ($C_{\text{used}}$):** Exact forward + backward FLOPs for model updates **plus** detector tests, uncertainty passes, retention probes, and controller logic ($c_{\text{ctrl}}$).
- **Controller Overhead Ratio:** $\frac{\sum_t c_{\text{ctrl}}(t)}{C_{\text{used}}}$.
- **Peak Memory Footprint (MB):** Raw episodic exemplars + stored logits + Fisher diagonal / reference snapshots + detector windows.
- **Pareto Hypervolume (HV):** Multi-objective dominance volume over $(\text{AUC}_{\text{acc}}, A_T, 1 - C_{\text{used}}/C_{\text{max}})$.

---

## 6. Reproducibility and Experimental Hygiene Protocol

1. **Deterministic Seed Control:** Fixed seeds across Python, NumPy, PyTorch, and CUDA deterministic kernels (with $\ge 5$ documented seeds per configuration).
2. **Configuration-as-Code:** Every experimental run is defined by an immutable YAML configuration and logged with git commit hash, PyTorch/Avalanche/River versions, GPU model, and exact FLOPs/wall-clock telemetry.
3. **Ablation Discipline:** Every component of ADAPTIVE-REASON (BBSD feature detector, ADWIN error detector, uncertainty gate, shift-modulated regularization, buffer realignment, temporal compute deferral) undergoes leave-one-out ablation to prove each component earns its FLOPs.
4. **Threats to Validity Documented Upfront:**
   - *Internal validity:* Unfair hyperparameter budgets across baselines (mitigated via disjoint validation tuning).
   - *Construct validity:* Measuring "forgetting" during real concept drift—where forgetting an *obsolete* $P(Y \mid X)$ mapping is desirable! Therefore, retention metrics ($A_T, F_T, BWT$) are strictly computed over *non-obsolete / recurring* evaluation distributions, while *obsolete* concept accuracy is tracked separately to confirm intentional unlearning.
   - *External validity:* Over-reliance on MNIST/synthetic benchmarks (mitigated via Split CIFAR-100, CIFAR-100-C, INSECTS, and DomainNet-Mini).
