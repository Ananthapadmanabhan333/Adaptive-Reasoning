# Contributing to ADAPTIVE-REASON

Thank you for your interest in contributing to **ADAPTIVE-REASON**. This repository follows strict scientific reproducibility and engineering hygiene standards.

## Scientific & Engineering Standards

1. **No Fabricated Metrics or Silent Mocking:** Experimental claims must be backed by deterministic, multi-seed PyTorch executions (`N >= 5` seeds where computationally feasible) with raw per-seed logs archived under `results/raw/`.
2. **Strict Anti-Leakage Discipline:** Continual learning strategies, shift detectors, and controllers must never access `StreamAuditMetadata`, future batches, or task IDs outside explicit Task-IL (`expose_task_id=True`).
3. **Honest Compute & Memory Accounting:** Any added sensing, uncertainty pass, or retention probe must charge its FLOPs to `controller_flops` and its auxiliary tensor state to `state_bytes()`.
4. **Statistical Rigor:** Report mean, standard deviation, 95% confidence intervals, paired significance tests with Holm–Bonferroni correction, and effect sizes (Hedges' $g$). Treat non-significant differences ($p_{\text{adj}} \ge 0.05$) as non-significant.

## Development Workflow

```powershell
# 1. Run backend & algorithm unit tests
.\.venv\Scripts\python -m pytest -v

# 2. Verify frontend TypeScript & Vite production build
npm --prefix frontend run build
```

## Pull Request Checklist

- [ ] Unit tests added for any new strategy, shift detector, controller, or API endpoint.
- [ ] All existing tests pass (`pytest -v`) and frontend builds cleanly (`npm --prefix frontend run build`).
- [ ] Mathematical formulation and implementation assumptions documented in `docs/ARCHITECTURE.md`.
- [ ] No credentials, API keys, private paths, or multi-gigabyte dataset binaries committed.
