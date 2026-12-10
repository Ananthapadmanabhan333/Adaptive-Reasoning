"""Composite multi-signal distribution shift detector with explicit shift-type diagnosis.

Scientific Caveat:
    No single detector identifies every kind of distribution shift. This module fuses
    feature-distribution monitoring (KS + MMD), label-prior monitoring (JS + novel classes),
    prediction-confidence monitoring, and error-rate drift monitoring (ADWIN + Page-Hinkley)
    to diagnose covariate shift, label shift, and real concept drift where statistically
    identifiable, while flagging ambiguity explicitly as "mixed" or "unknown".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adaptive_reason.drift.base import ShiftCategory, ShiftSignal
from adaptive_reason.drift.performance import (
    ADWINDriftDetector,
    ConfidenceDriftDetector,
    PageHinkleyErrorDetector,
)
from adaptive_reason.drift.statistical import FeatureShiftDetector, LabelShiftDetector
from adaptive_reason.utils.config import DriftConfig


@dataclass(frozen=True)
class CompositeShiftReport:
    """Aggregated shift diagnosis exposing individual detector outputs and overall verdict."""

    timestamp: int
    detected: bool
    estimated_shift_type: ShiftCategory
    confidence: float
    severity: float
    novel_classes: tuple[int, ...]
    signals: dict[str, ShiftSignal] = field(default_factory=dict)
    diagnostic_note: str = ""


class CompositeShiftDetector:
    """Configurable ensemble of complementary distribution-shift detectors."""

    def __init__(self, config: DriftConfig, num_classes: int) -> None:
        self.config = config
        self.num_classes = num_classes
        self.feature_detector = (
            FeatureShiftDetector(
                reference_window=config.reference_window,
                ks_alpha=config.ks_alpha,
                mmd_threshold=config.mmd_threshold,
            )
            if config.enable_feature_shift
            else None
        )
        self.label_detector = (
            LabelShiftDetector(
                num_classes=num_classes,
                js_threshold=config.js_label_threshold,
            )
            if config.enable_label_shift
            else None
        )
        self.error_detector = (
            PageHinkleyErrorDetector(
                delta=config.page_hinkley_delta,
                threshold=config.page_hinkley_lambda,
            )
            if config.enable_error_drift
            else None
        )
        self.adwin_detector = (
            ADWINDriftDetector(delta=config.adwin_delta) if config.enable_adwin else None
        )
        self.confidence_detector = (
            ConfidenceDriftDetector(z_threshold=config.confidence_z_threshold)
            if config.enable_confidence_shift
            else None
        )
        self.history: list[CompositeShiftReport] = []

    def reset(self) -> None:
        for det in (
            self.feature_detector,
            self.label_detector,
            self.error_detector,
            self.adwin_detector,
            self.confidence_detector,
        ):
            if det is not None:
                det.reset()
        self.history.clear()

    def update(
        self,
        *,
        timestamp: int,
        features: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        sample_errors: np.ndarray | None = None,
        mean_entropy: float | None = None,
        mean_max_prob: float | None = None,
    ) -> CompositeShiftReport:
        """Run all enabled detectors on causally observed batch telemetry."""
        signals: dict[str, ShiftSignal] = {}
        novel_classes: tuple[int, ...] = ()

        if self.feature_detector is not None and features is not None:
            signals["feature"] = self.feature_detector.update(features, timestamp=timestamp)

        if self.label_detector is not None and labels is not None:
            lbl_sig = self.label_detector.update(labels, timestamp=timestamp)
            signals["label"] = lbl_sig
            novel_classes = tuple(lbl_sig.details.get("novel_classes", []))

        if self.error_detector is not None and sample_errors is not None:
            err_rate = float(np.mean(sample_errors))
            signals["page_hinkley"] = self.error_detector.update(err_rate, timestamp=timestamp)

        if self.adwin_detector is not None and sample_errors is not None:
            signals["adwin"] = self.adwin_detector.update_batch(sample_errors, timestamp=timestamp)

        if (
            self.confidence_detector is not None
            and mean_entropy is not None
            and mean_max_prob is not None
        ):
            signals["confidence"] = self.confidence_detector.update(
                mean_entropy, mean_max_prob, timestamp=timestamp
            )

        feat_hit = signals.get("feature") is not None and signals["feature"].detected
        label_hit = signals.get("label") is not None and signals["label"].detected
        err_hit = (
            (signals.get("page_hinkley") is not None and signals["page_hinkley"].detected)
            or (signals.get("adwin") is not None and signals["adwin"].detected)
        )
        conf_hit = signals.get("confidence") is not None and signals["confidence"].detected

        # Shift-type disambiguation grounded in Quiñonero-Candela et al. (2009) & Gama et al. (2014):
        shift_type: ShiftCategory = "none"
        note = "No statistically significant distribution shift detected."

        if novel_classes:
            shift_type = "label"
            note = f"Novel class emergence detected: {list(novel_classes)}."
        elif err_hit and not feat_hit and not label_hit:
            shift_type = "concept"
            note = "Error-rate drift without feature/prior shift indicates real concept drift (or elevated label noise)."
        elif feat_hit and not err_hit and not label_hit:
            shift_type = "covariate"
            note = "Feature-space shift detected without error collapse (covariate / virtual shift)."
        elif feat_hit and err_hit and not label_hit:
            shift_type = "covariate" if conf_hit else "mixed"
            note = (
                "Joint feature shift and uncertainty/error spike (strong covariate shift or mixed shift)."
            )
        elif label_hit and not feat_hit:
            shift_type = "label"
            note = "Class prior distribution shift detected."
        elif (feat_hit and label_hit) or (label_hit and err_hit):
            shift_type = "mixed"
            note = "Simultaneous label-prior and feature/error shift detected."
        elif conf_hit:
            shift_type = "covariate"
            note = "Unsupervised predictive-entropy spike detected."

        detected = shift_type != "none"
        triggered_signals = [s for s in signals.values() if s.detected]
        confidence = (
            float(max(s.confidence for s in triggered_signals))
            if triggered_signals
            else float(max((s.confidence for s in signals.values()), default=0.0))
        )
        severity = (
            float(max(s.severity for s in triggered_signals))
            if triggered_signals
            else float(max((s.severity for s in signals.values()), default=0.0))
        )

        report = CompositeShiftReport(
            timestamp=timestamp,
            detected=detected,
            estimated_shift_type=shift_type,
            confidence=confidence,
            severity=severity,
            novel_classes=novel_classes,
            signals=signals,
            diagnostic_note=note,
        )
        self.history.append(report)
        return report
