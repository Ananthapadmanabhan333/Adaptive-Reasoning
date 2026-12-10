"""Budgeted non-stationary bandit adaptive controller (ADAPTIVE-REASON-Bandit).

Research Justification:
    Implements a discounted EXP3-style non-stationary bandit (building on Auer et al., 2002)
    specifically to test an open scientific question from RESEARCH_GAP.md: whether an online
    learned strategy selector outperforms an inspectable rule-based policy, or whether
    exploration regret over finite streaming horizons makes rule-based control preferable.

Causality Guarantee:
    Weights update strictly from realized past rewards (post-step prequential accuracy delta,
    retention-probe stability, and normalized FLOP penalty). Zero look-ahead information is used.
"""

from __future__ import annotations

import math

import numpy as np

from adaptive_reason.controller.base import (
    BaseAdaptiveController,
    ControllerDecision,
    ControllerState,
)
from adaptive_reason.utils.config import ControllerConfig


class BudgetedBanditController(BaseAdaptiveController):
    """Discounted EXP3 controller balancing adaptation utility against computational cost."""

    def __init__(self, config: ControllerConfig, seed: int = 42) -> None:
        super().__init__(
            available_strategies=config.available_strategies,
            controller_type="bandit",
        )
        self.config = config
        self.gamma = float(config.bandit_gamma)
        self.discount = float(config.bandit_discount)
        self._rng = np.random.default_rng(seed)

        self._n_arms = len(self.available_strategies)
        self._log_weights = np.zeros(self._n_arms, dtype=np.float64)
        self._last_probs = np.ones(self._n_arms, dtype=np.float64) / float(self._n_arms)

    def _feasible_mask(self, state: ControllerState) -> np.ndarray:
        mask = np.ones(self._n_arms, dtype=bool)
        for idx, name in enumerate(self.available_strategies):
            # Disable replay-only arms if memory is empty after warm-up, or non-noop if budget exhausted.
            if state.memory_samples == 0 and name == "buffer_realignment":
                mask[idx] = False
            if (
                state.remaining_flops_ratio is not None
                and state.remaining_flops_ratio <= 0.02
                and name != "noop"
                and "noop" in self.available_strategies
            ):
                mask[idx] = False
        if not np.any(mask):
            mask[:] = True
        return mask

    def _arm_probabilities(self, state: ControllerState) -> np.ndarray:
        mask = self._feasible_mask(state)
        feasible_count = int(np.sum(mask))

        shifted = self._log_weights - np.max(self._log_weights[mask])
        raw_w = np.where(mask, np.exp(np.clip(shifted, -20.0, 20.0)), 0.0)
        w_sum = float(np.sum(raw_w))
        if w_sum <= 1e-12:
            probs = np.where(mask, 1.0 / feasible_count, 0.0)
        else:
            probs = np.where(
                mask,
                (1.0 - self.gamma) * (raw_w / w_sum) + (self.gamma / feasible_count),
                0.0,
            )
        probs /= float(np.sum(probs))
        return probs

    def select(self, state: ControllerState) -> ControllerDecision:
        probs = self._arm_probabilities(state)
        self._last_probs = probs
        arm_idx = int(self._rng.choice(self._n_arms, p=probs))
        strategy = self.available_strategies[arm_idx]

        return self._record(
            ControllerDecision(
                step=state.step,
                strategy_name=strategy,
                overrides={},
                justification=(
                    f"Discounted EXP3 sampled '{strategy}' (p={probs[arm_idx]:.3f}; "
                    f"shift={state.shift_report.estimated_shift_type}, "
                    f"recent_acc={state.recent_prequential_accuracy:.3f})."
                ),
                controller_type=self.controller_type,
                diagnostics={
                    "arm_index": arm_idx,
                    "arm_prob": float(probs[arm_idx]),
                    "all_probs": {
                        name: round(float(p), 4)
                        for name, p in zip(self.available_strategies, probs)
                    },
                },
            )
        )

    def observe_outcome(self, reward: float, decision: ControllerDecision) -> None:
        """Discount past log-weights and apply importance-weighted EXP3 update."""
        arm_idx = self.available_strategies.index(decision.strategy_name)
        prob = max(float(self._last_probs[arm_idx]), 1e-6)
        bounded_reward = float(np.clip(reward, -1.0, 1.0))
        # Map reward from [-1, 1] to [0, 1] for EXP3 stability.
        r01 = 0.5 * (bounded_reward + 1.0)
        est_reward = r01 / prob

        self._log_weights *= self.discount
        eta = self.gamma / max(1.0, float(self._n_arms))
        self._log_weights[arm_idx] += eta * min(est_reward, 10.0)
        # Prevent numeric overflow across very long streams.
        self._log_weights -= float(np.max(self._log_weights))
        if not math.isfinite(float(np.sum(self._log_weights))):
            self._log_weights[:] = 0.0
