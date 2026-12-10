# ADAPTIVE-REASON: Explicit Scientific & Engineering Limitations

This document transparently catalogs every methodological, algorithmic, experimental, and hardware limitation identified during our independent research and code audit.

---

## 1. Hardware & Scale Limitations

1. **CPU-Only PyTorch Execution (`torch 2.12.1+cpu`):** Although an NVIDIA RTX 4060 Laptop GPU is present on the host hardware, the active host Python environment carried a CPU-only PyTorch wheel. Consequently:
   - **Split CIFAR-100** was executed as a **preliminary CPU-scoped online stream** (`ContinualCNN`, 35 mini-batches of 64 images across 5×20 classes, 3 seeds `[11, 22, 33]`), producing low absolute accuracy (`1.5%–6.3%`) due to minimal per-class sample exposure (~22 images/class from random init).
   - **DomainNet-Mini** (~18 GB full archive) and **full-epoch ResNet-18 Split CIFAR-100 / CIFAR-100-C** remain **planned / hardware-gated** pending CUDA PyTorch installation.
2. **Analytic Conv2d FLOP Approximation:** `BaseContinualModel.estimate_forward_flops()` computes exact MACs for `Linear` layers (`2 * in * out * B`), while `Conv2d` layers currently use a conservative constant spatial area heuristic (`64`). Hook-based exact spatial MAC profiling is required prior to deep ResNet-18 cross-architecture compute comparisons.

---

## 2. Algorithmic & Experimental Audit Nuances

1. **Baseline Sensing FLOP Nuance in Archived 838-Run Tables (Fixed Post-Audit):**
   - During the Suite A–D 838-run campaign, `AdaptiveLearningEngine` ran periodic MC-Dropout (`mc_passes=3` every 4 steps) and temperature calibration even for `fixed` and `periodic` baselines, adding ~7–12% `controller_flops` to fixed baselines (`ER`, `DER++`, `EWC`).
   - **Resolution:** Fixed in [`src/adaptive_reason/adaptation/engine.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/adaptation/engine.py) and locked by `test_fixed_baseline_incurs_zero_controller_overhead`. Note that even subtracting the full 7% overhead from archived fixed `DER++` (`698M -> ~648M`), `ADAPTIVE-REASON-DT`'s `29%–67%` FLOP savings and `+27.1 pp` tight-budget advantage remain directionally unchanged.
2. **Batch-Averaged vs. Per-Sample Empirical Fisher in Online EWC (Fixed Post-Audit):**
   - Archived 838-run tables computed `EWCStrategy.consolidate()` by squaring batch-averaged NLL gradients (`(mean_b g_b)^2`), underestimating diagonal Fisher variance by ~`1/B` and partially explaining why archived Online EWC tracked Naive Fine-Tuning closely.
   - **Resolution:** Updated [`src/adaptive_reason/continual_learning/strategies.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/continual_learning/strategies.py) to compute true per-sample mean squared gradients (`(1/N) sum_n g_n^2` over up to 16 samples/batch). Re-running the full 5-seed EWC comparison with per-sample Fisher is scheduled for the next CUDA-accelerated pass.
3. **Per-Step Optimizer Re-Instantiation:** Each `strategy.update()` call creates a fresh `Adam` optimizer instance, resetting exponential moving averages between streaming batches. While this prevents momentum shock across abrupt shifts, it differs from persistent-state streaming Adam.
4. **Single-Head Output Layer:** While `Task-IL` cleanly passes `task_id` through the model interface, dedicated multi-head masking or architectural isolation (PackNet / HAT) is not yet implemented on the backbones.

---

## 3. Empirical Failure Boundaries of the Current v1 Controller

1. **No Uncapped Accuracy Gain Over Static DER++/ER:** When total FLOPs are unconstrained, fixed `DER++` and `ER` matched or exceeded `ADAPTIVE-REASON-DT` in raw accuracy across Rotated MNIST, Permuted MNIST, and Composite Multi-Regime.
2. **Short-Horizon Bandit Exploration Regret:** `ADAPTIVE-REASON-Bandit` (discounted EXP3) consistently underperformed `ADAPTIVE-REASON-DT` over 40–80 step streams because uniform arm exploration wastes scarce early steps on suboptimal arms.
3. **Static Uncertainty Thresholds (`wo_uncertainty` Ablation):** Disabling uncertainty increased uncapped Composite accuracy (`+4.98 pp`, $p_{\text{holm}} = 0.0031$) because static thresholds (`0.80` / `0.90`) triggered premature `noop` skips and low-LR EWC throttling when compute was not scarce.
4. **Lack of Horizon-Aware Budget Pacing:** On `limited_compute` (`0%` stationary stream) and `budget_360M`, greedy budget consumption caused `ADAPTIVE-REASON-DT` to exhaust FLOPs mid-stream (even mid-realignment), underperforming paced `Periodic ER`.
5. **Sustained Label Noise Ambiguity (`noisy_data`, $\eta=25\%$):** Error-rate drift detectors cannot yet separate persistent symmetric label noise from real concept drift without loss-bimodality or small-loss filtering.
