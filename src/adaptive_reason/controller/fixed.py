"""Fixed-strategy and periodic-retraining baseline controllers for fair ablation."""

from __future__ import annotations

from adaptive_reason.controller.bandit import BudgetedBanditController
from adaptive_reason.controller.base import (
    BaseAdaptiveController,
    ControllerDecision,
    ControllerState,
)
from adaptive_reason.controller.rule_based import RuleBasedAdaptiveController
from adaptive_reason.utils.config import ControllerConfig


class FixedStrategyController(BaseAdaptiveController):
    """Always selects a single fixed continual learning strategy (respecting hard FLOP cap)."""

    def __init__(self, strategy_name: str) -> None:
        super().__init__(available_strategies=[strategy_name, "noop"], controller_type="fixed")
        self.strategy_name = strategy_name

    def select(self, state: ControllerState) -> ControllerDecision:
        if state.remaining_flops_ratio is not None and state.remaining_flops_ratio <= 0.02:
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name="noop",
                    justification="Fixed controller halted update due to exhausted FLOP budget.",
                    controller_type=self.controller_type,
                )
            )
        return self._record(
            ControllerDecision(
                step=state.step,
                strategy_name=self.strategy_name,
                justification=f"Fixed baseline policy unconditionally selecting '{self.strategy_name}'.",
                controller_type=self.controller_type,
            )
        )


class PeriodicRetrainingController(BaseAdaptiveController):
    """Executes adaptation strictly on a fixed step interval P (direct comparator for H3)."""

    def __init__(self, strategy_name: str, interval: int = 5) -> None:
        super().__init__(available_strategies=[strategy_name, "noop"], controller_type="periodic")
        self.strategy_name = strategy_name
        self.interval = max(1, int(interval))

    def select(self, state: ControllerState) -> ControllerDecision:
        if state.remaining_flops_ratio is not None and state.remaining_flops_ratio <= 0.02:
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name="noop",
                    justification="Periodic controller halted update due to exhausted FLOP budget.",
                    controller_type=self.controller_type,
                )
            )
        if state.step == 0 or (state.step % self.interval == 0):
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=self.strategy_name,
                    overrides={"epochs": min(4, max(2, self.interval // 2))},
                    justification=f"Periodic retraining triggered at step {state.step} (period={self.interval}).",
                    controller_type=self.controller_type,
                )
            )
        return self._record(
            ControllerDecision(
                step=state.step,
                strategy_name="noop",
                justification=f"Between periodic retraining intervals (period={self.interval}); skipping update.",
                controller_type=self.controller_type,
            )
        )


def build_controller(config: ControllerConfig, seed: int = 42) -> BaseAdaptiveController:
    """Factory creating the configured adaptive or baseline controller."""
    if config.controller_type == "rule_based":
        return RuleBasedAdaptiveController(config)
    if config.controller_type == "bandit":
        return BudgetedBanditController(config, seed=seed)
    if config.controller_type == "fixed":
        return FixedStrategyController(config.fixed_strategy)
    if config.controller_type == "periodic":
        return PeriodicRetrainingController(config.fixed_strategy, interval=config.periodic_interval)
    raise ValueError(f"Unsupported controller_type: '{config.controller_type}'.")
