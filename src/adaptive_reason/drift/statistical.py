"""Statistical distribution shift detectors (feature/BBSD and label-prior shift).

Implements:
1. FeatureShiftDetector: Black-Box Shift Detection (Rabanser et al., 2019) using
   Bonferroni-corrected two-sample Kolmogorov-Smirnov (KS) tests + unbiased RBF
   Maximum Mean Discrepancy (MMD^2) over latent features or input embeddings.
2. LabelShiftDetector: Monitors shifts in class marginal P(Y) via Jensen-Shannon
   divergence and explicitly flags novel-class emergence (Y_t not in Y_{<t}).

Limitation:
    Feature-space shift tests detect P(X) changes (covariate shift) and cannot by
    themselves detect pure real concept drift where P(X) is stationary while P(Y|X) changes.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy import stats

from adaptive_reason.drift.base import BaseShiftDetector, ShiftSignal


def compute_rbf_mmd2(x_ref: np.ndarray, x_cur: np.ndarray) -> float:
    """Compute biased-corrected non-negative RBF kernel MMD^2 with median heuristic."""
    if x_ref.shape[0] < 2 or x_cur.shape[0] < 2:
        return 0.0

    # Pairwise squared Euclidean distances.
    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = np.sum(a * a, axis=1, keepdims=True)
        b_norm = np.sum(b * b, axis=1, keepdims=True)
        return np.maximum(0.0, a_norm + b_norm.T - 2.0 * (a @ b.T))

    d_xx = _sq_dists(x_ref, x_ref)
    d_yy = _sq_dists(x_cur, x_cur)
    d_xy = _sq_dists(x_ref, x_cur)

    all_d = np.concatenate([d_xx.ravel(), d_yy.ravel(), d_xy.ravel()])
    positive = all_d[all_d > 1e-12]
    sigma2 = float(np.median(positive)) if positive.size > 0 else 1.0
    sigma2 = max(sigma2, 1e-6)

    k_xx = np.exp(-d_xx / (2.0 * sigma2))
    k_yy = np.exp(-d_yy / (2.0 * sigma2))
    k_xy = np.exp(-d_xy / (2.0 * sigma2))

    # Unbiased U-statistic estimate of MMD^2.
    m = x_ref.shape[0]
    n = x_cur.shape[0]
    term_xx = (np.sum(k_xx) - np.trace(k_xx)) / max(1, m * (m - 1))
    term_yy = (np.sum(k_yy) - np.trace(k_yy)) / max(1, n * (n - 1))
    term_xy = 2.0 * float(np.mean(k_xy))
    return float(max(0.0, term_xx + term_yy - term_xy))


class FeatureShiftDetector(BaseShiftDetector):
    """Detects covariate/representation shift using two-sample KS (Bonferroni) + RBF MMD^2."""

    def __init__(
        self,
        reference_window: int = 64,
        ks_alpha: float = 0.01,
        mmd_threshold: float = 0.15,
        max_dims_tested: int = 32,
        name: str = "feature_bbsd",
    ) -> None:
        super().__init__(name=name)
        self.reference_window = reference_window
        self.ks_alpha = ks_alpha
        self.mmd_threshold = mmd_threshold
        self.max_dims_tested = max_dims_tested
        self._ref_buffer: deque[np.ndarray] = deque(maxlen=reference_window)

    def reset(self) -> None:
        self._ref_buffer.clear()

    def update_reference(self, features: np.ndarray) -> None:
        for row in features:
            self._ref_buffer.append(row.astype(np.float64, copy=False))

    def update(self, features: np.ndarray, timestamp: int) -> ShiftSignal:
        """Compare incoming feature batch against the reference window."""
        feats = np.asarray(features, dtype=np.float64)
        if feats.ndim == 1:
            feats = feats[:, None]

        if len(self._ref_buffer) < max(16, self.reference_window // 2):
            self.update_reference(feats)
            return self._record(
                ShiftSignal(
                    detector_name=self.name,
                    detected=False,
                    confidence=0.0,
                    timestamp=timestamp,
                    severity=0.0,
                    estimated_shift_type="none",
                    details={"status": "warming_up", "ref_size": len(self._ref_buffer)},
                )
            )

        ref = np.stack(list(self._ref_buffer), axis=0)
        dims = min(feats.shape[1], self.max_dims_tested)
        ref_sub = ref[:, :dims]
        cur_sub = feats[:, :dims]

        # Multi-dimensional KS test with Bonferroni correction.
        p_values = []
        ks_stats = []
        for d in range(dims):
            res = stats.ks_2samp(ref_sub[:, d], cur_sub[:, d])
            p_values.append(float(res.pvalue))
            ks_stats.append(float(res.statistic))

        min_p = min(p_values)
        bonf_p = min(1.0, min_p * dims)
        max_ks = max(ks_stats)
        mmd2 = compute_rbf_mmd2(ref_sub, cur_sub)

        ks_triggered = bonf_p < self.ks_alpha
        mmd_triggered = mmd2 > self.mmd_threshold
        detected = ks_triggered and (mmd2 > 0.5 * self.mmd_threshold) or mmd_triggered

        confidence = float(np.clip(1.0 - bonf_p, 0.0, 1.0)) if detected else float(
            np.clip(mmd2 / max(self.mmd_threshold, 1e-6), 0.0, 0.49)
        )
        severity = float(np.clip(max(max_ks, mmd2 / max(self.mmd_threshold, 1e-6)), 0.0, 3.0))

        # Adapt reference gradually when stationary, or refresh partially after detection.
        if detected:
            # Refresh half the reference window to avoid infinite repeated alarms on a new plateau.
            keep = max(0, len(self._ref_buffer) // 2)
            kept = list(self._ref_buffer)[-keep:] if keep > 0 else []
            self._ref_buffer.clear()
            self._ref_buffer.extend(kept)
            self.update_reference(feats)
        else:
            self.update_reference(feats[: max(1, feats.shape[0] // 4)])

        return self._record(
            ShiftSignal(
                detector_name=self.name,
                detected=detected,
                confidence=confidence,
                timestamp=timestamp,
                severity=severity,
                estimated_shift_type="covariate" if detected else "none",
                details={
                    "bonferroni_p": bonf_p,
                    "min_p": min_p,
                    "max_ks": max_ks,
                    "mmd2": mmd2,
                },
            )
        )


class LabelShiftDetector(BaseShiftDetector):
    """Detects class-prior shift via Jensen-Shannon divergence and novel-class emergence."""

    def __init__(
        self,
        num_classes: int,
        js_threshold: float = 0.12,
        reference_decay: float = 0.9,
        name: str = "label_shift",
    ) -> None:
        super().__init__(name=name)
        self.num_classes = num_classes
        self.js_threshold = js_threshold
        self.reference_decay = reference_decay
        self._seen_classes: set[int] = set()
        self._ref_hist: np.ndarray | None = None

    def reset(self) -> None:
        self._seen_classes.clear()
        self._ref_hist = None

    @staticmethod
    def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        eps = 1e-12
        p_safe = np.clip(p, eps, 1.0)
        q_safe = np.clip(q, eps, 1.0)
        p_safe /= p_safe.sum()
        q_safe /= q_safe.sum()
        m = 0.5 * (p_safe + q_safe)
        kl_pm = float(np.sum(p_safe * np.log(p_safe / m)))
        kl_qm = float(np.sum(q_safe * np.log(q_safe / m)))
        return 0.5 * (kl_pm + kl_qm)

    def update(self, labels: np.ndarray, timestamp: int) -> ShiftSignal:
        """Observe batch labels (or predicted classes if unlabeled) and test prior shift."""
        y = np.asarray(labels, dtype=np.int64).ravel()
        counts = np.bincount(y, minlength=self.num_classes).astype(np.float64)
        cur_hist = counts / max(1.0, counts.sum())

        batch_classes = {int(c) for c in np.unique(y)}
        novel_classes = sorted(batch_classes - self._seen_classes) if self._seen_classes else []
        self._seen_classes.update(batch_classes)

        if self._ref_hist is None:
            self._ref_hist = cur_hist.copy()
            return self._record(
                ShiftSignal(
                    detector_name=self.name,
                    detected=False,
                    confidence=0.0,
                    timestamp=timestamp,
                    severity=0.0,
                    estimated_shift_type="none",
                    details={"status": "initialized", "seen_classes": sorted(self._seen_classes)},
                )
            )

        js_div = self._js_divergence(self._ref_hist, cur_hist)
        detected = len(novel_classes) > 0 or js_div > self.js_threshold
        confidence = (
            1.0
            if novel_classes
            else float(np.clip(js_div / max(self.js_threshold, 1e-6) * 0.6, 0.0, 1.0))
        )
        severity = float(np.clip(js_div / max(self.js_threshold, 1e-6), 0.0, 3.0))
        if novel_classes:
            severity = max(severity, 1.5)

        if detected:
            self._ref_hist = 0.5 * self._ref_hist + 0.5 * cur_hist
        else:
            self._ref_hist = self.reference_decay * self._ref_hist + (1.0 - self.reference_decay) * cur_hist

        return self._record(
            ShiftSignal(
                detector_name=self.name,
                detected=detected,
                confidence=confidence,
                timestamp=timestamp,
                severity=severity,
                estimated_shift_type="label" if detected else "none",
                details={
                    "js_divergence": js_div,
                    "novel_classes": novel_classes,
                    "seen_classes": sorted(self._seen_classes),
                },
            )
        )
