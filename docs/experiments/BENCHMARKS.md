# ADAPTIVE-REASON: Benchmark Suite Documentation

This document details every benchmark dataset and controlled stream used in the ADAPTIVE-REASON experimental laboratory, including official provenance, verified licenses, preprocessing, train/test splits, scientific limitations, and hardware-execution status.

---

## 1. Benchmark Inventory & Execution Status

| Benchmark | Regime / Scenario | Dataset Size & Resolution | License / Terms | Execution Status |
| :--- | :--- | :--- | :--- | :--- |
| **Rotated MNIST** | Domain-IL (4 sequential domains, $0^\circ \to 30^\circ \to 60^\circ \to 90^\circ$) | 60,000 train / 10,000 test; $28\times28$ grayscale, 10 classes (~11 MB) | **CC BY-SA 3.0** (LeCun, Cortes, & Burges, 1998) | **Completed** (5 seeds, 9 methods) |
| **Permuted MNIST** | Domain-IL (4 sequential fixed pixel permutations) | 60,000 train / 10,000 test; $28\times28$ grayscale, 10 classes (~11 MB) | **CC BY-SA 3.0** (derived from MNIST; Kirkpatrick et al., 2017) | **Completed** (5 seeds, 9 methods) |
| **Split CIFAR-100** | Class-IL (5 sequential tasks × 20 disjoint classes, no task oracle) | 50,000 train / 10,000 test; $32\times32$ RGB, 100 classes (~169 MB) | Academic research terms / **CC BY 4.0** modern mirrors (Krizhevsky, 2009) | **Completed (CPU-Scoped)** (3 seeds, 6 core methods, `ContinualCNN`) |
| **SEA Concepts** | Abrupt real concept drift ($x_1 + x_2 \le \theta_c$, $\theta \in \{8, 9, 7, 9.5\}$) + 5% label noise | Streaming generator (3 features, 2 classes; 60 steps × 48 samples) | Open mathematical specification (Street & Kim, KDD 2001) | **Completed** (5 seeds, 9 methods) |
| **Rotating Hyperplane** | Gradual real concept drift (continuous decision boundary rotation) + 5% label noise | Streaming generator (10 features, 2 classes; 60 steps × 48 samples) | Open streaming benchmark (Gama et al., 2014) | **Completed** (5 seeds, 9 methods) |
| **Composite Multi-Regime Stream** | Heterogeneous 6-phase sequence: Stationary → Class-IL → Covariate Shift → 25% Label Noise Burst → Real Concept Drift → Recurring Domain 0 | Parametric Gaussian-world stream (16D, 6 classes; 80 steps × 32 samples) | Original open research generator (MIT / Apache-2.0) | **Completed** (5 seeds, 9 methods + all ablations & sweeps) |
| **8 Controlled Single-Condition Streams** | Isolated tests of: Stationary, Abrupt, Gradual, Recurring, Sequential Class-IL, Limited Memory ($M=60$), Limited Compute ($1.6\times10^8$ FLOPs), Noisy Data ($\eta=0.25, \sigma=0.25$) | Parametric Gaussian-world streams (16D, 6 classes; 45–60 steps × 32 samples) | Original open research generator | **Completed** (5 seeds, 9 methods each) |
| **DomainNet-Mini** | High-resolution multi-domain Domain-IL / Recurring Domains (4 domains × 50–100 classes) | Full DomainNet archives ~18 GB (0.6M images across 6 domains, 345 classes; Peng et al., ICCV 2019) | Non-profit academic research & educational use only | **Planned (Hardware-Gated)** — omitted from automated CPU run to avoid ~18 GB download and multi-hour CPU training without CUDA-enabled PyTorch |
| **Full-Epoch ResNet-18 Split CIFAR-100 & CIFAR-100-C** | Deep ResNet-18 10-task / 20-task Class-IL + 15 corruption severities (Hendrycks & Dietterich, ICLR 2019) | 50,000 train / 10,000 test + ~2.9 GB corruption archive | Academic research / Apache-2.0 corruptions | **Planned (Hardware-Gated)** — awaiting CUDA PyTorch wheel installation for RTX 4060 GPU |

---

## 2. Detailed Dataset Preprocessing, Splits, and Limitations

### 2.1 Rotated MNIST & Permuted MNIST
- **Source:** Official `torchvision.datasets.MNIST` staged via `scripts/prepare_datasets.py`.
- **Preprocessing:** Raw `uint8` pixels scaled linearly to `[0.0, 1.0]` as `[1, 28, 28]` float32 tensors. Rotated MNIST applies deterministic bilinear rotations ($0^\circ, 30^\circ, 60^\circ, 90^\circ$); Permuted MNIST applies deterministic seed-controlled pixel permutations per domain (`dom=0` identity).
- **Splits:** Online stream batches (`batch_size=64`) sampled from the official 60,000-image training split; clean held-out evaluation probes (`200` samples per domain) sampled strictly from the official 10,000-image test split.
- **Limitations:** Permuted MNIST destroys spatial locality and yields artificially orthogonal representations across tasks (Farquhar & Gal, 2018; van de Ven et al., 2022), making regularization methods appear stronger than on natural images. Both MNIST variants are low-resolution grayscale and cannot substitute for natural RGB Class-IL.

### 2.2 Split CIFAR-100 (CPU-Scoped Online Stream)
- **Source:** Official `torchvision.datasets.CIFAR100` staged via `scripts/prepare_datasets.py`.
- **Preprocessing:** Raw `uint8` RGB images converted to `[3, 32, 32]` float32 tensors in `[0.0, 1.0]`.
- **Splits:** 100 classes partitioned into **5 disjoint tasks of 20 classes each** (`[0..19]`, `[20..39]`, `[40..59]`, `[60..79]`, `[80..99]`), evaluated under **Class-IL** (no task identity provided at train or test time). Clean held-out probes (`120` samples per task) are drawn strictly from the 10,000-image official test split.
- **CPU Scope Disclosure:** Because the host PyTorch installation is CPU-only (`torch 2.12.1+cpu`), Split CIFAR-100 uses a compact `ContinualCNN` backbone (2 conv blocks + adaptive pool + 128-unit FC) over 35 streaming mini-batches (`batch_size=64`, 2 epochs/batch) across **3 seeds** (`[11, 22, 33]`) and 6 core methods (`naive_finetune`, `ewc`, `experience_replay`, `der_pp`, `periodic_er`, `adaptive_dt`). This is explicitly reported as a **preliminary CPU-scoped online Class-IL result**, distinct from full-pass ResNet-18 offline-epoch benchmarks.

### 2.3 SEA Concepts & Rotating Hyperplane
- **Source:** Exact mathematical implementations in [`src/adaptive_reason/data/datasets.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/data/datasets.py) following Street & Kim (KDD 2001) and Gama et al. (2014).
- **Preprocessing:** SEA features $x \in [0, 10]^3$ linearly normalized to $[-1, 1]^3$; Rotating Hyperplane features drawn from $\mathcal{N}(0, I_{10})$. Both include 5% symmetric label noise in the training stream and 0% noise in held-out evaluation probes.
- **Limitations:** Low-dimensional binary classification with linear decision boundaries; tests rapid real concept drift detection and recovery rather than high-dimensional representation retention.

### 2.4 Controlled Synthetic Gaussian Streams (8 Isolated Conditions + Composite Multi-Regime)
- **Source:** `ControlledSyntheticWorld` (`16`-dimensional Gaussian clusters around hypersphere prototypes, 6 classes, $\sigma = 0.65$).
- **Shift Controls:** Covariate shifts apply deterministic orthogonal Cayley rotations + norm-controlled translations; real concept drift applies cyclic class-label permutations over fixed input regions; class-incremental tasks activate disjoint class subsets; noisy streams inject controlled symmetric label noise ($\eta = 0.25$) and additive Gaussian input noise ($\sigma = 0.25$).
- **Limitations:** Synthetic geometry lacks natural image texture complexity; its scientific role is **exact ground-truth identifiability** of shift onset $t^*$, shift category, false-alarm rates, and controlled one-variable-at-a-time ablations.
