# ADAPTIVE-REASON: Scientific Reproducibility Checklist (CLEVA-Compass & ML Reproducibility Standards)

This checklist verifies adherence to established machine learning and continual learning reproducibility standards (CLEVA-Compass; Mundt et al., 2021).

---

## 1. Problem Formulation & Evaluation Transparency (CLEVA-Compass)

- [x] **Continual learning scenario explicitly specified:** Task-free / boundary-uninformed Domain-IL, Class-IL, Concept Drift, and Composite Multi-Regime streams (`expose_task_id=False`); Task-IL explicitly separated (`expose_task_id=True`).
- [x] **Test-time task identity availability declared:** Unavailable (`None`) in all non-Task-IL runs, enforced at runtime by `sanitize_batch_for_learner()` (`TaskLeakageError`).
- [x] **Pretraining status declared:** All models trained from random initialization (no external pretrained weights used).
- [x] **Memory constraints explicitly bounded & measured:** Sample-count and byte caps enforced in `ExperienceReplayBuffer`; peak MB reported including model, exemplars, stored logits, and auxiliary strategy states (Fisher matrices / teacher snapshots).
- [x] **Computational budget explicitly tracked:** Total charged FLOPs (`model_flops + controller_flops`), training wall-clock time, inference latency, and model update count reported for every run.
- [x] **Obsolete vs. non-obsolete retention separated:** Probes superseded by real concept drift ($P(Y \mid X)$ change) are flagged `is_obsolete=True` and excluded from forgetting penalties while tracked separately.

## 2. Code, Environment & Dependency Provenance

- [x] **Pinned dependency manifest:** [`requirements.txt`](file:///e:/Adaptive%20Reason/requirements.txt) and [`pyproject.toml`](file:///e:/Adaptive%20Reason/pyproject.toml); frontend lockfile [`frontend/package-lock.json`](file:///e:/Adaptive%20Reason/frontend/package-lock.json).
- [x] **Exact hardware & software environment recorded:** [`results/processed/environment.json`](file:///e:/Adaptive%20Reason/results/processed/environment.json) (`Python 3.11.9`, `torch 2.12.1+cpu`, `river 0.21.2`, `numpy 1.26.4`, 16 CPUs / 8 PyTorch threads).
- [x] **Deterministic random seed control:** `set_global_seed(seed, deterministic=True)` seeds Python `random`, `numpy`, and `torch`, verified by exact reproducibility unit test (`test_engine_end_to_end_reproducibility_and_metrics`).
- [x] **Automated CI verification:** [`.github/workflows/ci.yml`](file:///e:/Adaptive%20Reason/.github/workflows/ci.yml) runs `pytest -v` and `npm ci && npm run build`.
- [x] **Security & privacy hygiene:** Zero credentials, API keys, or private user data; FastAPI endpoints strictly allowlisted (`extra="forbid"`, path-traversal guards).

## 3. Data, Raw Artifacts & Statistical Rigor

- [x] **Dataset licenses & provenance documented:** [`docs/experiments/BENCHMARKS.md`](file:///e:/Adaptive%20Reason/docs/experiments/BENCHMARKS.md) and [`datasets/dataset_manifest.json`](file:///e:/Adaptive%20Reason/datasets/dataset_manifest.json).
- [x] **Raw outputs separated from processed summaries:** 838 unmodified per-seed folders in `results/raw/`; aggregated tables and significance tests in `results/processed/`; 300-DPI figures in `results/figures/`.
- [x] **No selective omission of failed or unfavorable runs:** All 838 runs retained; refuted/negative results (uncapped DER++ dominance, Bandit exploration regret, `wo_uncertainty` +4.98 pp ablation, `budget_360M` exhaustion, 25% noise false alarms) reported prominently.
- [x] **Multi-seed uncertainty & multiple-comparison correction:** 5 seeds (`[11, 22, 33, 44, 55]`; 3 seeds on CPU Split CIFAR-100), Student-$t$ 95% CIs, paired $t$-tests & Wilcoxon signed-rank tests with Holm–Bonferroni correction and Hedges' $g$.

## 4. Open Discrepancies Transparently Disclosed

- [x] **Post-audit fixes vs. archived 838-run tables:** Two fixes applied during Prompt 05 audit (zeroing `fixed`/`periodic` baseline sensing FLOPs in `engine.py`, and upgrading `EWCStrategy.consolidate()` to per-sample empirical Fisher) are explicitly documented in `docs/FINAL_RESEARCH_AUDIT.md`, `docs/LIMITATIONS.md`, and `docs/RESEARCH_PAPER.md` rather than silently blended with archived CSVs.
- [x] **Hardware-gated experiments clearly separated from completed runs:** Full-epoch ResNet-18 Split CIFAR-100, CIFAR-100-C, and DomainNet-Mini are explicitly marked **Planned (Hardware-Gated)** pending CUDA PyTorch setup.
