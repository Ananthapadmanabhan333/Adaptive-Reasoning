"""Statistical validation utilities: CIs, paired hypothesis tests, effect sizes, Holm-Bonferroni."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SeedSummary:
    n: int
    mean: float
    std: float
    ci95_halfwidth: float
    ci95_low: float
    ci95_high: float
    median: float
    iqr: float


@dataclass(frozen=True)
class PairedTestResult:
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    std_diff: float
    ttest_p: float
    wilcoxon_p: float
    cohens_dz: float
    hedges_g: float
    adjusted_p: float | None = None
    significant_05: bool = False


def summarize_seeds(values: Sequence[float]) -> SeedSummary:
    """Compute mean, sample std, Student-t 95% CI, median, and IQR across seeds."""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return SeedSummary(0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        hw = t_crit * (std / math.sqrt(n))
    else:
        hw = 0.0
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return SeedSummary(
        n=n,
        mean=mean,
        std=std,
        ci95_halfwidth=hw,
        ci95_low=mean - hw,
        ci95_high=mean + hw,
        median=float(q50),
        iqr=float(q75 - q25),
    )


def paired_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> PairedTestResult:
    """Run paired t-test, Wilcoxon signed-rank test, Cohen's d_z, and Hedges' g."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired comparison requires equal lengths, got {a.shape} vs {b.shape}.")
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    n = int(a.size)
    if n < 2:
        return PairedTestResult(n, float(np.mean(a)) if n else float("nan"), float(np.mean(b)) if n else float("nan"), 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)

    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))

    if std_diff < 1e-12:
        t_p = 1.0 if abs(mean_diff) < 1e-12 else 0.0
        w_p = 1.0 if abs(mean_diff) < 1e-12 else 0.0
        d_z = 0.0 if abs(mean_diff) < 1e-12 else float(np.sign(mean_diff) * 1e6)
    else:
        _, t_p_raw = stats.ttest_rel(a, b)
        t_p = float(t_p_raw) if np.isfinite(t_p_raw) else 1.0
        try:
            _, w_p_raw = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            w_p = float(w_p_raw) if np.isfinite(w_p_raw) else 1.0
        except ValueError:
            w_p = 1.0
        d_z = mean_diff / std_diff

    # Pooled Hedges' g with small-sample correction J(df)
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_sd = math.sqrt(0.5 * (var_a + var_b))
    if pooled_sd < 1e-12:
        hedges_g = 0.0
    else:
        df = max(1, 2 * n - 2)
        j_corr = 1.0 - (3.0 / max(1.0, 4.0 * df - 1.0))
        hedges_g = (mean_diff / pooled_sd) * j_corr

    return PairedTestResult(
        n=n,
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        mean_diff=mean_diff,
        std_diff=std_diff,
        ttest_p=t_p,
        wilcoxon_p=w_p,
        cohens_dz=float(d_z),
        hedges_g=float(hedges_g),
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjustment for multiple hypothesis testing."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted
