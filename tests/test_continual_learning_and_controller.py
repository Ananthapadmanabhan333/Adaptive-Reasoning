"""Unit tests for all continual learning strategies and adaptive controllers."""

from __future__ import annotations

import pytest
import torch

from adaptive_reason.continual_learning.strategies import (
    TTATentStrategy,
    build_strategy,
)
from adaptive_reason.controller.bandit import BudgetedBanditController
from adaptive_reason.controller.base import ControllerState
from adaptive_reason.controller.fixed import FixedStrategyController, PeriodicRetrainingController
from adaptive_reason.controller.rule_based import RuleBasedAdaptiveController
from adaptive_reason.drift.composite import CompositeShiftReport
from adaptive_reason.memory.buffer import ExperienceReplayBuffer
from adaptive_reason.models.backbones import ContinualMLP
from adaptive_reason.streams.base import LearnerBatch
from adaptive_reason.utils.config import (
    ContinualLearningConfig,
    ControllerConfig,
    MemoryConfig,
)


@pytest.mark.parametrize(
    "strategy_name",
    [
        "noop",
        "naive_finetune",
        "experience_replay",
        "ewc",
        "lwf",
        "der_pp",
        "agem",
        "tta_tent",
        "buffer_realignment",
    ],
)
def test_every_continual_strategy_is_independently_executable(strategy_name: str) -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = ContinualMLP(input_dim=8, hidden_dims=[32, 16], num_classes=4, norm_type="batch")
    mem = ExperienceReplayBuffer(MemoryConfig(capacity=64, store_logits=True), seed=42)

    # Seed memory with prior batch + logits
    x_prev = torch.randn(16, 8)
    y_prev = torch.randint(0, 4, (16,))
    with torch.no_grad():
        z_prev = model(x_prev)
    mem.add_batch(x_prev, y_prev, step=0, logits=z_prev)

    cfg = ContinualLearningConfig(epochs_per_batch=2, replay_batch_size=16)
    strat = build_strategy(strategy_name, cfg)
    batch = LearnerBatch(x=torch.randn(16, 8), y=torch.randint(0, 4, (16,)), step=2)

    # Run two updates to exercise consolidation state (Fisher in EWC, teacher in LwF)
    rep1 = strat.update(model, batch, mem, device)
    rep2 = strat.update(model, batch, mem, device)

    assert rep1.strategy_name == strategy_name
    assert rep2.strategy_name == strategy_name
    if strategy_name == "noop":
        assert rep1.num_gradient_steps == 0
        assert rep1.estimated_flops == 0.0
    else:
        assert rep1.estimated_flops > 0.0


def test_tta_tent_modifies_only_norm_parameters() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = ContinualMLP(input_dim=8, hidden_dims=[16], num_classes=4, norm_type="batch")
    linear_before = model.classifier.weight.detach().clone()

    strat = TTATentStrategy(ContinualLearningConfig(tta_lr=1e-2, tta_entropy_margin=10.0))
    batch = LearnerBatch(x=torch.randn(16, 8), y=torch.randint(0, 4, (16,)), step=1)
    strat.update(model, batch, None, device)

    # Classifier linear weights must remain bit-identical after TTA step.
    assert torch.equal(linear_before, model.classifier.weight.detach())


def _make_state(
    *,
    step: int = 10,
    detected: bool = False,
    shift_type: str = "none",
    severity: float = 0.0,
    novel: tuple[int, ...] = (),
    recent_acc: float = 0.90,
    cur_acc: float = 0.90,
    confidence: float = 0.88,
    entropy: float = 0.25,
    retention_drop: float = 0.0,
    memory_samples: int = 100,
    rem_flops: float | None = 0.8,
) -> ControllerState:
    report = CompositeShiftReport(
        timestamp=step,
        detected=detected,
        estimated_shift_type=shift_type,  # type: ignore[arg-type]
        confidence=0.9 if detected else 0.1,
        severity=severity,
        novel_classes=novel,
    )
    return ControllerState(
        step=step,
        shift_report=report,
        recent_prequential_accuracy=recent_acc,
        current_batch_accuracy=cur_acc,
        predictive_entropy=entropy,
        epistemic_uncertainty=0.05,
        calibrated_confidence=confidence,
        retention_probe_accuracy=0.85,
        retention_drop=retention_drop,
        memory_utilization=0.5,
        memory_mb=0.1,
        memory_samples=memory_samples,
        cumulative_flops=1e6,
        remaining_flops_ratio=rem_flops,
        recent_strategies=("der_pp",),
        steps_since_last_shift_action=5,
    )


def test_rule_based_controller_routes_by_shift_regime_and_budget() -> None:
    ctrl = RuleBasedAdaptiveController(ControllerConfig())

    # 1. High-confidence stationary -> noop (save compute)
    d_stat = ctrl.select(_make_state(detected=False, shift_type="none", recent_acc=0.92, confidence=0.90))
    assert d_stat.strategy_name == "noop"
    assert d_stat.justification

    # 2. Novel class emergence -> der_pp
    d_cls = ctrl.select(_make_state(detected=True, shift_type="label", severity=1.5, novel=(4, 5)))
    assert d_cls.strategy_name == "der_pp"

    # 3. Mild covariate shift -> lightweight tta_tent
    d_cov = ctrl.select(_make_state(detected=True, shift_type="covariate", severity=0.8))
    assert d_cov.strategy_name == "tta_tent"

    # 4. Severe real concept drift -> buffer_realignment
    d_con = ctrl.select(
        _make_state(detected=True, shift_type="concept", severity=1.4, recent_acc=0.88, cur_acc=0.40)
    )
    assert d_con.strategy_name == "buffer_realignment"

    # 5. Exhausted budget -> noop
    d_bud = ctrl.select(_make_state(detected=True, shift_type="label", novel=(4,), rem_flops=0.01))
    assert d_bud.strategy_name == "noop"
    assert len(ctrl.decision_history) == 5


def test_bandit_fixed_and_periodic_controllers() -> None:
    b_ctrl = BudgetedBanditController(ControllerConfig(), seed=7)
    st = _make_state()
    dec = b_ctrl.select(st)
    assert dec.strategy_name in b_ctrl.available_strategies
    b_ctrl.observe_outcome(reward=0.8, decision=dec)
    assert len(b_ctrl.decision_history) == 1

    f_ctrl = FixedStrategyController("ewc")
    assert f_ctrl.select(st).strategy_name == "ewc"

    p_ctrl = PeriodicRetrainingController("experience_replay", interval=4)
    assert p_ctrl.select(_make_state(step=4)).strategy_name == "experience_replay"
    assert p_ctrl.select(_make_state(step=5)).strategy_name == "noop"
