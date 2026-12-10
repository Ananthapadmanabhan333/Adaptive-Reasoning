"""Unit tests for bounded ExperienceReplayBuffer and UncertaintyEstimator."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from adaptive_reason.memory.buffer import ExperienceReplayBuffer
from adaptive_reason.models.backbones import ContinualMLP, build_model
from adaptive_reason.uncertainty.estimator import (
    TemperatureScaler,
    UncertaintyEstimator,
    compute_brier_score,
    compute_ece,
)
from adaptive_reason.utils.config import MemoryConfig, ModelConfig, UncertaintyConfig


@pytest.mark.parametrize(
    "policy",
    ["reservoir", "class_balanced", "ring", "importance_weighted"],
)
def test_replay_buffer_respects_capacity_and_sampling(policy: str) -> None:
    cfg = MemoryConfig(capacity=40, selection_strategy=policy, store_logits=True, probe_size=12)  # type: ignore[arg-type]
    buf = ExperienceReplayBuffer(cfg, seed=42)

    for step in range(5):
        x = torch.randn(20, 8)
        y = torch.arange(20) % 4
        logits = torch.randn(20, 4)
        imps = torch.linspace(0.1, 2.0, 20)
        buf.add_batch(x, y, step=step, logits=logits, importances=imps)

    assert len(buf) <= 40
    assert buf.memory_bytes() > 0
    assert 0.0 < buf.utilization() <= 1.0

    batch = buf.sample(16, device=torch.device("cpu"))
    assert batch is not None
    assert batch.x.shape == (16, 8)
    assert batch.logits is not None and batch.logits.shape == (16, 4)

    probe = buf.sample_probe(device=torch.device("cpu"))
    assert probe is not None
    assert probe.x.shape[0] <= 12


def test_replay_buffer_byte_budget_and_stale_purging() -> None:
    # Each sample: 8 float32 (32B) + 16B overhead + 4 float32 logits (16B) = 64B -> max 16 samples at 1024B
    cfg = MemoryConfig(capacity=100, max_bytes=1024, selection_strategy="reservoir", store_logits=True)
    buf = ExperienceReplayBuffer(cfg, seed=1)
    buf.add_batch(torch.randn(50, 8), torch.zeros(50, dtype=torch.long), step=0, logits=torch.randn(50, 4))
    assert len(buf) <= 16
    assert buf.memory_bytes() <= 1024

    model = ContinualMLP(input_dim=8, hidden_dims=[16], num_classes=4)
    purged = buf.purge_stale_samples(model, device=torch.device("cpu"), purge_fraction=0.5, current_step=5)
    assert purged >= 1
    assert buf.total_purged == purged


def test_uncertainty_distinguishes_confidence_epistemic_and_calibration() -> None:
    torch.manual_seed(0)
    # 1. MC-Dropout epistemic uncertainty
    mlp = ContinualMLP(input_dim=8, hidden_dims=[32], num_classes=4, dropout=0.25)
    est = UncertaintyEstimator(UncertaintyConfig(method="mc_dropout", mc_passes=6, enable_temperature_scaling=True))
    x = torch.randn(24, 8)
    out = est.estimate(mlp, x)
    assert out.probs.shape == (24, 4)
    assert out.extra_forward_passes == 6
    assert out.epistemic_uncertainty >= 0.0
    assert out.predictive_entropy >= out.aleatoric_uncertainty - 1e-6
    assert not out.is_calibrated

    # 2. Temperature scaling reduces overconfident NLL/ECE
    # Construct deliberately overconfident logits (high temperature needed)
    rng = np.random.default_rng(0)
    raw_logits = torch.tensor(rng.normal(0.0, 5.0, size=(200, 4)), dtype=torch.float32)
    # Labels partially correlated with argmax (~70% accuracy) while raw softmax confidence is ~98%
    y = raw_logits.argmax(dim=-1).clone()
    flip = torch.arange(200) % 3 == 0
    y[flip] = (y[flip] + 1) % 4

    raw_probs = torch.softmax(raw_logits, dim=-1).numpy()
    raw_ece = compute_ece(raw_probs, y.numpy())

    scaler = TemperatureScaler()
    fitted_t = scaler.fit(raw_logits, y)
    assert scaler.is_fitted
    assert fitted_t > 1.0
    cal_probs = torch.softmax(scaler.apply(raw_logits), dim=-1).numpy()
    cal_ece = compute_ece(cal_probs, y.numpy())
    assert cal_ece < raw_ece
    assert compute_brier_score(cal_probs, y.numpy()) < compute_brier_score(raw_probs, y.numpy())

    # 3. Deep Ensemble epistemic uncertainty
    ens_cfg = ModelConfig(architecture="mlp", input_dim=8, hidden_dims=[16], num_classes=4, ensemble_size=3, dropout=0.0)
    ens_model = build_model(ens_cfg, torch.device("cpu"))
    ens_est = UncertaintyEstimator(UncertaintyConfig(method="ensemble", enable_temperature_scaling=False))
    ens_out = ens_est.estimate(ens_model, x)
    assert ens_out.extra_forward_passes == 2
    assert ens_out.epistemic_uncertainty >= 0.0
