"""Unit tests for statistical, performance, ADWIN, confidence, and composite shift detectors."""

from __future__ import annotations

import numpy as np

from adaptive_reason.drift.composite import CompositeShiftDetector
from adaptive_reason.drift.performance import (
    ADWINDriftDetector,
    ConfidenceDriftDetector,
    PageHinkleyErrorDetector,
)
from adaptive_reason.drift.statistical import (
    FeatureShiftDetector,
    LabelShiftDetector,
    compute_rbf_mmd2,
)
from adaptive_reason.utils.config import DriftConfig


def test_feature_shift_detector_distinguishes_stationary_vs_covariate_shift() -> None:
    rng = np.random.default_rng(42)
    det = FeatureShiftDetector(reference_window=64, ks_alpha=0.01, mmd_threshold=0.12)

    # Warm-up and stationary batches
    stationary_hits = 0
    for step in range(8):
        feats = rng.normal(0.0, 1.0, size=(32, 8))
        sig = det.update(feats, timestamp=step)
        if step >= 2 and sig.detected:
            stationary_hits += 1
    assert stationary_hits <= 1

    # Strong covariate shift
    shifted_feats = rng.normal(3.5, 1.0, size=(32, 8))
    sig_shift = det.update(shifted_feats, timestamp=8)
    assert sig_shift.detected
    assert sig_shift.estimated_shift_type == "covariate"
    assert sig_shift.severity > 0.5
    assert sig_shift.confidence > 0.5
    assert compute_rbf_mmd2(rng.normal(0, 1, (32, 4)), rng.normal(3, 1, (32, 4))) > 0.1


def test_label_shift_detector_catches_novel_classes_and_prior_shift() -> None:
    det = LabelShiftDetector(num_classes=6, js_threshold=0.10)
    s0 = det.update(np.array([0, 1, 0, 1, 0, 1] * 4), timestamp=0)
    assert not s0.detected

    s1 = det.update(np.array([0, 1, 0, 1, 0, 1] * 4), timestamp=1)
    assert not s1.detected

    # Introduce novel classes 2 and 3
    s2 = det.update(np.array([2, 3, 2, 3, 2, 3] * 4), timestamp=2)
    assert s2.detected
    assert s2.estimated_shift_type == "label"
    assert s2.details["novel_classes"] == [2, 3]


def test_page_hinkley_and_adwin_detect_error_rate_jump() -> None:
    ph = PageHinkleyErrorDetector(delta=0.005, threshold=0.25, min_instances=4)
    adwin = ADWINDriftDetector(delta=0.002)

    # Low error stationary regime
    for t in range(10):
        ph.update(0.05, timestamp=t)
        adwin.update_batch(np.zeros(32, dtype=np.float64), timestamp=t)

    # Abrupt jump to 80% error
    ph_detected = False
    adwin_detected = False
    for t in range(10, 16):
        if ph.update(0.85, timestamp=t).detected:
            ph_detected = True
        if adwin.update_batch(np.ones(32, dtype=np.float64), timestamp=t).detected:
            adwin_detected = True

    assert ph_detected
    assert adwin_detected
    assert len(adwin.detected_timestamps()) >= 1


def test_confidence_monitor_and_composite_shift_diagnosis() -> None:
    conf_det = ConfidenceDriftDetector(window_size=10, z_threshold=2.0)
    for t in range(6):
        conf_det.update(mean_entropy=0.2 + 0.01 * (t % 2), mean_max_prob=0.92, timestamp=t)
    spike = conf_det.update(mean_entropy=1.45, mean_max_prob=0.35, timestamp=6)
    assert spike.detected

    # Composite detector distinguishes pure concept drift (error jump with stationary features & labels)
    rng = np.random.default_rng(7)
    comp = CompositeShiftDetector(DriftConfig(reference_window=32, adwin_delta=0.01), num_classes=4)
    labels = np.array([0, 1, 2, 3] * 8)
    for t in range(6):
        comp.update(
            timestamp=t,
            features=rng.normal(0.0, 1.0, size=(32, 6)),
            labels=labels,
            sample_errors=np.zeros(32),
            mean_entropy=0.2,
            mean_max_prob=0.9,
        )

    saw_concept = False
    for t in range(6, 12):
        rep = comp.update(
            timestamp=t,
            features=rng.normal(0.0, 1.0, size=(32, 6)),
            labels=labels,
            sample_errors=np.ones(32),
            mean_entropy=0.25,
            mean_max_prob=0.88,
        )
        if rep.detected and rep.estimated_shift_type == "concept":
            saw_concept = True
    assert saw_concept
    assert len(comp.history) == 12
