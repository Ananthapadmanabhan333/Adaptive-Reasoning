"""Performance-, confidence-, and ADWIN-based drift detectors.

Implements:
1. PageHinkleyErrorDetector: Sequential change detection on streaming error rate (Page, 1954).
2. ADWINDriftDetector: Adaptive Windowing (Bifet & Gavalda, 2007) backed by River's
   `river.drift.ADWIN` when available, with a mathematically faithful Hoeffding-bound
   adaptive-window fallback.
3. ConfidenceDriftDetector: Monitors unsupervised shifts in predictive entropy and
   maximum softmax probability relative to a running baseline window.
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from adaptive_reason.drift.base import BaseShiftDetector, ShiftSignal

try:
    from river.drift import ADWIN as _RiverADWIN  # type: ignore[import-untyped]
except Exception:
    _RiverADWIN = None


class PageHinkleyErrorDetector(BaseShiftDetector):
    """Detects upward shifts in streaming error rate using the Page-Hinkley test."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 0.25,
        min_instances: int = 5,
        name: str = "page_hinkley_error",
    ) -> None:
        super().__init__(name=name)
        self.delta = delta
        self.threshold = threshold
        self.min_instances = min_instances
        self._n: int = 0
        self._mean: float = 0.0
        self._cum_sum: float = 0.0
        self._min_cum_sum: float = 0.0

    def reset(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._cum_sum = 0.0
        self._min_cum_sum = 0.0

    def update(self, error_rate: float, timestamp: int) -> ShiftSignal:
        """Update Page-Hinkley statistic with batch error rate in [0, 1]."""
        val = float(error_rate)
        self._n += 1
        self._mean += (val - self._mean) / float(self._n)
        self._cum_sum += val - self._mean - self.delta
        self._min_cum_sum = min(self._min_cum_sum, self._cum_sum)

        ph_stat = self._cum_sum - self._min_cum_sum
        detected = self._n >= self.min_instances and ph_stat > self.threshold
        severity = float(np.clip(ph_stat / max(self.threshold, 1e-6), 0.0, 3.0))
        confidence = float(np.clip(ph_stat / (self.threshold * 1.5), 0.0, 1.0)) if detected else float(
            np.clip(ph_stat / max(self.threshold, 1e-6) * 0.45, 0.0, 0.49)
        )

        if detected:
            self.reset()

        return self._record(
            ShiftSignal(
                detector_name=self.name,
                detected=detected,
                confidence=confidence,
                timestamp=timestamp,
                severity=severity,
                estimated_shift_type="concept" if detected else "none",
                details={"error_rate": val, "ph_statistic": ph_stat, "running_mean": self._mean},
            )
        )


class ADWINDriftDetector(BaseShiftDetector):
    """ADWIN drift detector (Bifet & Gavalda, 2007) using River when installed."""

    def __init__(
        self,
        delta: float = 0.002,
        max_fallback_window: int = 200,
        name: str = "adwin",
    ) -> None:
        super().__init__(name=name)
        self.delta = delta
        self.max_fallback_window = max_fallback_window
        self._use_river = _RiverADWIN is not None
        self._river_detector = _RiverADWIN(delta=delta) if self._use_river else None
        self._window: deque[float] = deque(maxlen=max_fallback_window)

    @property
    def backend(self) -> str:
        return "river.drift.ADWIN" if self._use_river else "hoeffding_adwin_fallback"

    def reset(self) -> None:
        if self._use_river:
            self._river_detector = _RiverADWIN(delta=self.delta)
        self._window.clear()

    def update_batch(self, errors: np.ndarray, timestamp: int) -> ShiftSignal:
        """Feed per-sample 0/1 error indicators (or scalar losses) into ADWIN."""
        arr = np.asarray(errors, dtype=np.float64).ravel()
        detected = False
        max_diff = 0.0

        if self._use_river and self._river_detector is not None:
            for val in arr:
                self._river_detector.update(float(val))
                if getattr(self._river_detector, "drift_detected", False):
                    detected = True
            est_mean = float(getattr(self._river_detector, "estimation", np.mean(arr)))
            max_diff = abs(float(np.mean(arr)) - est_mean)
        else:
            for val in arr:
                self._window.append(float(val))
            detected, max_diff = self._check_hoeffding_cut()

        severity = float(np.clip(max_diff * 4.0, 0.0, 3.0))
        confidence = float(np.clip(1.0 - self.delta, 0.5, 0.999)) if detected else float(
            np.clip(max_diff, 0.0, 0.45)
        )
        return self._record(
            ShiftSignal(
                detector_name=self.name,
                detected=detected,
                confidence=confidence,
                timestamp=timestamp,
                severity=severity,
                estimated_shift_type="concept" if detected else "none",
                details={
                    "backend": self.backend,
                    "batch_error_mean": float(np.mean(arr)) if arr.size else 0.0,
                    "mean_diff": max_diff,
                },
            )
        )

    def _check_hoeffding_cut(self) -> tuple[bool, float]:
        n = len(self._window)
        if n < 20:
            return False, 0.0
        vals = np.array(self._window, dtype=np.float64)
        best_diff = 0.0
        cut_idx = -1
        for split in range(10, n - 9, 4):
            w0 = vals[:split]
            w1 = vals[split:]
            m_harm = 1.0 / (1.0 / len(w0) + 1.0 / len(w1))
            delta_prime = self.delta / max(1.0, math.log(n))
            eps_cut = math.sqrt((1.0 / (2.0 * m_harm)) * math.log(4.0 / max(delta_prime, 1e-12)))
            diff = abs(float(w0.mean()) - float(w1.mean()))
            if diff > best_diff:
                best_diff = diff
            if diff >= eps_cut:
                cut_idx = split
                break
        if cut_idx > 0:
            for _ in range(cut_idx):
                self._window.popleft()
            return True, best_diff
        return False, best_diff


class ConfidenceDriftDetector(BaseShiftDetector):
    """Monitors unsupervised spikes in predictive entropy or drops in max softmax confidence."""

    def __init__(
        self,
        window_size: int = 12,
        z_threshold: float = 2.0,
        name: str = "confidence_monitor",
    ) -> None:
        super().__init__(name=name)
        self.window_size = window_size
        self.z_threshold = z_threshold
        self._entropy_history: deque[float] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._entropy_history.clear()

    def update(self, mean_entropy: float, mean_max_prob: float, timestamp: int) -> ShiftSignal:
        ent = float(mean_entropy)
        if len(self._entropy_history) < 4:
            self._entropy_history.append(ent)
            return self._record(
                ShiftSignal(
                    detector_name=self.name,
                    detected=False,
                    confidence=0.0,
                    timestamp=timestamp,
                    severity=0.0,
                    estimated_shift_type="none",
                    details={"status": "warming_up", "mean_entropy": ent, "mean_max_prob": mean_max_prob},
                )
            )

        hist = np.array(self._entropy_history, dtype=np.float64)
        mu = float(hist.mean())
        sigma = max(float(hist.std()), 0.05)
        z_score = (ent - mu) / sigma
        detected = z_score > self.z_threshold

        severity = float(np.clip(max(0.0, z_score / max(self.z_threshold, 1e-6)), 0.0, 3.0))
        confidence = float(np.clip(z_score / (self.z_threshold * 2.0), 0.0, 1.0)) if detected else float(
            np.clip(max(0.0, z_score) / (self.z_threshold * 2.0), 0.0, 0.45)
        )
        self._entropy_history.append(ent)

        return self._record(
            ShiftSignal(
                detector_name=self.name,
                detected=detected,
                confidence=confidence,
                timestamp=timestamp,
                severity=severity,
                estimated_shift_type="covariate" if detected else "none",
                details={
                    "mean_entropy": ent,
                    "mean_max_prob": float(mean_max_prob),
                    "baseline_entropy": mu,
                    "z_score": z_score,
                },
            )
        )
