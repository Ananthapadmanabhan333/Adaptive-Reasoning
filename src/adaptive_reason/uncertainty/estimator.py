"""Uncertainty estimation and post-hoc calibration for ADAPTIVE-REASON.

Explicitly distinguishes:
1. Raw confidence proxies: Maximum Softmax Probability (MSP), top-2 margin, and
   single-pass predictive entropy (known to be overconfident under shift; Guo et al., 2017).
2. Epistemic uncertainty estimates: MC-Dropout (Gal & Ghahramani, 2016) and Deep Ensemble
   disagreement (Lakshminarayanan et al., 2017), decomposing total predictive entropy into
   expected aleatoric entropy and epistemic mutual information (BALD).
3. Calibrated probability estimates: Post-hoc Temperature Scaling optimizing NLL on a
   held-out calibration set, evaluated via Expected Calibration Error (ECE) and Brier score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_reason.models.backbones import DeepEnsembleModel
from adaptive_reason.utils.config import UncertaintyConfig


@dataclass(frozen=True)
class UncertaintyEstimate:
    """Distinguishes raw confidence from epistemic uncertainty and calibrated probabilities."""

    probs: torch.Tensor  # [B, C] calibrated probabilities (or raw if temperature == 1.0)
    raw_max_softmax_prob: float  # Raw confidence proxy (uncalibrated MSP)
    calibrated_max_prob: float  # Post-temperature-scaling MSP
    predictive_entropy: float  # Total uncertainty H[E[p(y|x, w)]]
    epistemic_uncertainty: float  # Mutual information I(y; w | x) = H_total - E[H_member]
    aleatoric_uncertainty: float  # Expected member entropy E[H[p(y|x, w)]]
    mean_margin: float  # Mean (p_top1 - p_top2)
    temperature: float  # Active temperature scalar (> 0)
    is_calibrated: bool  # True only if TemperatureScaler has been fitted
    extra_forward_passes: int  # Charged to controller FLOPs


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (Guo et al., 2017)."""
    if probs.shape[0] == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score (proper scoring rule)."""
    if probs.shape[0] == 0:
        return 0.0
    n, num_classes = probs.shape
    one_hot = np.zeros((n, num_classes), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


class TemperatureScaler:
    """Post-hoc temperature scaling optimizing negative log-likelihood (Guo et al., 2017)."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        self.temperature: float = float(initial_temperature)
        self.is_fitted: bool = False

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        """Fit scalar temperature T > 0 by minimizing NLL on a calibration batch."""
        if logits.shape[0] < 4:
            return self.temperature
        logits_np = logits.detach().cpu().numpy().astype(np.float64)
        labels_np = labels.detach().cpu().numpy().astype(np.int64)

        def _nll(temp: float) -> float:
            scaled = logits_np / max(temp, 1e-3)
            scaled -= np.max(scaled, axis=1, keepdims=True)
            log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
            return float(-np.mean(log_probs[np.arange(len(labels_np)), labels_np]))

        res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
        if res.success and np.isfinite(res.x):
            self.temperature = float(res.x)
            self.is_fitted = True
        return self.temperature

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / max(self.temperature, 1e-3)


class UncertaintyEstimator:
    """Unified predictive uncertainty & calibration module."""

    def __init__(self, config: UncertaintyConfig) -> None:
        self.config = config
        self.scaler = TemperatureScaler(initial_temperature=1.0)

    def calibrate(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        if not self.config.enable_temperature_scaling:
            return 1.0
        return self.scaler.fit(logits, labels)

    @staticmethod
    def _entropy(probs: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(probs, min=1e-12, max=1.0)
        return -torch.sum(p * torch.log(p), dim=-1)

    @staticmethod
    def _margin(probs: torch.Tensor) -> torch.Tensor:
        if probs.shape[-1] < 2:
            return probs.max(dim=-1).values
        top2 = torch.topk(probs, k=2, dim=-1).values
        return top2[:, 0] - top2[:, 1]

    def estimate(
        self,
        model: nn.Module,
        x: torch.Tensor,
        *,
        task_id: int | None = None,
    ) -> UncertaintyEstimate:
        """Estimate raw confidence, calibrated probabilities, and epistemic uncertainty."""
        was_training = model.training
        model.eval()
        extra_passes = 0

        with torch.no_grad():
            if isinstance(model, DeepEnsembleModel) and (
                self.config.method == "ensemble" or len(model.members) > 1
            ):
                member_logits = model.member_logits(x, task_id=task_id)  # [M, B, C]
                raw_probs = F.softmax(member_logits, dim=-1).mean(dim=0)
                cal_member_probs = F.softmax(self.scaler.apply(member_logits), dim=-1)
                mean_probs = cal_member_probs.mean(dim=0)
                total_ent = self._entropy(mean_probs)
                member_ents = self._entropy(cal_member_probs).mean(dim=0)
                epistemic = torch.clamp(total_ent - member_ents, min=0.0)
                extra_passes = max(0, len(model.members) - 1)
            elif self.config.method == "mc_dropout" and self._has_dropout(model):
                raw_logits = model(x, task_id=task_id)
                raw_probs = F.softmax(raw_logits, dim=-1)
                # Enable dropout layers only while keeping BatchNorm in eval mode.
                self._enable_dropout_only(model)
                passes = []
                for _ in range(self.config.mc_passes):
                    logits_k = model(x, task_id=task_id)
                    passes.append(F.softmax(self.scaler.apply(logits_k), dim=-1))
                model.eval()
                stacked = torch.stack(passes, dim=0)  # [K, B, C]
                mean_probs = stacked.mean(dim=0)
                total_ent = self._entropy(mean_probs)
                member_ents = self._entropy(stacked).mean(dim=0)
                epistemic = torch.clamp(total_ent - member_ents, min=0.0)
                extra_passes = self.config.mc_passes
            else:
                raw_logits = model(x, task_id=task_id)
                raw_probs = F.softmax(raw_logits, dim=-1)
                mean_probs = F.softmax(self.scaler.apply(raw_logits), dim=-1)
                total_ent = self._entropy(mean_probs)
                member_ents = total_ent
                epistemic = torch.zeros_like(total_ent)
                extra_passes = 0

        if was_training:
            model.train()

        return UncertaintyEstimate(
            probs=mean_probs,
            raw_max_softmax_prob=float(raw_probs.max(dim=-1).values.mean().item()),
            calibrated_max_prob=float(mean_probs.max(dim=-1).values.mean().item()),
            predictive_entropy=float(total_ent.mean().item()),
            epistemic_uncertainty=float(epistemic.mean().item()),
            aleatoric_uncertainty=float(member_ents.mean().item()),
            mean_margin=float(self._margin(mean_probs).mean().item()),
            temperature=self.scaler.temperature,
            is_calibrated=self.scaler.is_fitted,
            extra_forward_passes=extra_passes,
        )

    @staticmethod
    def _has_dropout(model: nn.Module) -> bool:
        return any(
            isinstance(m, (nn.Dropout, nn.Dropout2d)) and m.p > 0.0 for m in model.modules()
        )

    @staticmethod
    def _enable_dropout_only(model: nn.Module) -> None:
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()
