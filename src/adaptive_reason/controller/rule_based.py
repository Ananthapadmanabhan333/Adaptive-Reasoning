"""Transparent decision-theoretic rule-based adaptive controller (ADAPTIVE-REASON-DT).

Routes each streaming step to the most appropriate adaptation mechanism based on:
- Shift diagnosis (stationary vs. covariate vs. label/novel-class vs. concept vs. mixed)
- Epistemic uncertainty and calibrated confidence
- Retention probe degradation (catastrophic forgetting alarm)
- Memory availability (automatically disables replay arms when memory_samples == 0)
- Remaining cumulative compute budget (deferring updates during high-confidence stationarity)
- Hysteresis / cooldown to prevent oscillatory switching
"""

from __future__ import annotations

from typing import Any

from adaptive_reason.controller.base import (
    BaseAdaptiveController,
    ControllerDecision,
    ControllerState,
)
from adaptive_reason.utils.config import ControllerConfig


class RuleBasedAdaptiveController(BaseAdaptiveController):
    """Inspectable rule-based adaptive strategy controller with logged justifications."""

    def __init__(self, config: ControllerConfig) -> None:
        super().__init__(
            available_strategies=config.available_strategies,
            controller_type="rule_based",
        )
        self.config = config

    def select(self, state: ControllerState) -> ControllerDecision:
        shift = state.shift_report
        has_memory = state.memory_samples > 0
        budget_tight = (
            state.remaining_flops_ratio is not None and state.remaining_flops_ratio < 0.25
        )
        budget_exhausted = (
            state.remaining_flops_ratio is not None and state.remaining_flops_ratio <= 0.02
        )

        # Rule 0: Hard budget guard
        if budget_exhausted and "noop" in self.available_strategies:
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name="noop",
                    justification="Cumulative FLOP budget nearly exhausted (<2% remaining); deferring update.",
                    controller_type=self.controller_type,
                    diagnostics={"remaining_flops_ratio": state.remaining_flops_ratio},
                )
            )

        # Rule 1: Warm-up initial steps to establish representations and memory
        if state.step < 3:
            strat = self._choose_fallback(["experience_replay", "naive_finetune", "der_pp"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    justification=f"Warm-up phase (step {state.step}): initializing model representations via {strat}.",
                    controller_type=self.controller_type,
                )
            )

        # Rule 2: Novel class emergence / Label shift -> Replay + functional distillation (H1/H2)
        if shift.novel_classes or shift.estimated_shift_type == "label":
            if has_memory:
                strat = self._choose_fallback(["der_pp", "experience_replay", "agem", "ewc"])
                overrides: dict[str, Any] = {"der_alpha": 0.6, "der_beta": 0.6, "epochs": 2}
                reason = (
                    f"Label/class-incremental shift detected (novel={list(shift.novel_classes)}, "
                    f"severity={shift.severity:.2f}); selecting {strat} to expand boundaries while retaining prior classes."
                )
            else:
                strat = self._choose_fallback(["lwf", "ewc", "naive_finetune"])
                overrides = {"ewc_lambda": 15.0}
                reason = (
                    f"Label shift detected with zero replay memory; selecting memory-free {strat}."
                )
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides=overrides,
                    justification=reason,
                    controller_type=self.controller_type,
                    diagnostics={"shift_type": shift.estimated_shift_type, "severity": shift.severity},
                )
            )

        # Rule 3: Real concept drift -> Realign stale buffer & relax regularization (H2/H3)
        if shift.estimated_shift_type == "concept":
            # Guard against transient label-noise false alarms: require meaningful severity or accuracy drop
            severe_drop = (
                state.current_batch_accuracy is not None
                and state.current_batch_accuracy < (state.recent_prequential_accuracy - 0.12)
            )
            if (shift.severity >= 0.9 or severe_drop) and state.steps_since_last_shift_action >= self.config.cooldown_steps:
                if has_memory and "buffer_realignment" in self.available_strategies:
                    return self._record(
                        ControllerDecision(
                            step=state.step,
                            strategy_name="buffer_realignment",
                            overrides={"lr_scale": 1.4, "purge_fraction": 0.35, "epochs": 3},
                            justification=(
                                f"Real concept drift detected (severity={shift.severity:.2f}, "
                                f"acc={state.current_batch_accuracy}); purging stale exemplars and increasing plasticity."
                            ),
                            controller_type=self.controller_type,
                            diagnostics={"shift_type": "concept", "severity": shift.severity},
                        )
                    )
                strat = self._choose_fallback(["experience_replay", "naive_finetune"])
                return self._record(
                    ControllerDecision(
                        step=state.step,
                        strategy_name=strat,
                        overrides={"lr_scale": 1.3, "epochs": 3},
                        justification=(
                            f"Real concept drift detected without realignment arm; selecting high-plasticity {strat}."
                        ),
                        controller_type=self.controller_type,
                    )
                )

            # Mild / noisy concept alarm -> conservative replay with lowered logit stiffness
            strat = self._choose_fallback(["der_pp", "experience_replay", "ewc"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides={"der_alpha": 0.15, "der_beta": 0.5, "lr_scale": 0.8},
                    justification=(
                        "Moderate error-rate drift (possible label noise or cooldown active); "
                        f"applying damped-regularization {strat} to prevent destructive reset."
                    ),
                    controller_type=self.controller_type,
                )
            )

        # Rule 4: Covariate shift -> Lightweight TTA when mild or compute-tight; hybrid replay+reg when severe
        if shift.estimated_shift_type == "covariate":
            if (shift.severity < 1.2 or budget_tight) and "tta_tent" in self.available_strategies:
                return self._record(
                    ControllerDecision(
                        step=state.step,
                        strategy_name="tta_tent",
                        justification=(
                            f"Covariate shift detected (severity={shift.severity:.2f}, budget_tight={budget_tight}); "
                            "selecting low-FLOP normalization adaptation (tta_tent)."
                        ),
                        controller_type=self.controller_type,
                        diagnostics={"shift_type": "covariate", "severity": shift.severity},
                    )
                )
            strat = self._choose_fallback(["der_pp", "experience_replay", "ewc"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides={"der_alpha": 0.5, "der_beta": 0.5, "epochs": 2},
                    justification=(
                        f"Strong covariate shift (severity={shift.severity:.2f}); "
                        f"selecting {strat} for full representation adaptation with retention."
                    ),
                    controller_type=self.controller_type,
                )
            )

        # Rule 5: Mixed shift -> Balanced hybrid replay + regularization
        if shift.estimated_shift_type == "mixed":
            strat = self._choose_fallback(["der_pp", "experience_replay", "ewc"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides={"der_alpha": 0.35, "der_beta": 0.55, "epochs": 2},
                    justification=(
                        f"Mixed distribution shift detected (severity={shift.severity:.2f}); "
                        f"selecting balanced {strat}."
                    ),
                    controller_type=self.controller_type,
                )
            )

        # Rule 6: Retention probe drop (incipient catastrophic forgetting) -> Consolidation
        if state.retention_drop >= self.config.retention_drop_threshold:
            strat = self._choose_fallback(["der_pp", "ewc", "experience_replay", "lwf"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides={"der_alpha": 0.75, "der_beta": 0.75, "ewc_lambda": 40.0},
                    justification=(
                        f"Retention probe dropped by {state.retention_drop:.3f}; "
                        f"prioritizing consolidation via {strat}."
                    ),
                    controller_type=self.controller_type,
                    diagnostics={"retention_drop": state.retention_drop},
                )
            )

        # Rule 7: High epistemic uncertainty without explicit drift -> Cautious regularized update
        if state.predictive_entropy >= self.config.uncertainty_high_threshold:
            strat = self._choose_fallback(["ewc", "der_pp", "experience_replay"])
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name=strat,
                    overrides={"lr_scale": 0.75, "epochs": 1},
                    justification=(
                        f"Elevated predictive entropy ({state.predictive_entropy:.3f}) without clear shift alarm; "
                        f"applying cautious low-LR update via {strat}."
                    ),
                    controller_type=self.controller_type,
                )
            )

        # Rule 8: Verified stationary + high confidence + high accuracy -> Defer compute (H4)
        if (
            not shift.detected
            and state.calibrated_confidence >= self.config.stationary_skip_confidence
            and state.recent_prequential_accuracy >= self.config.stationary_accuracy_floor
            and "noop" in self.available_strategies
        ):
            return self._record(
                ControllerDecision(
                    step=state.step,
                    strategy_name="noop",
                    justification=(
                        f"Stationary regime with high calibrated confidence ({state.calibrated_confidence:.3f}) "
                        f"and accuracy ({state.recent_prequential_accuracy:.3f}); deferring update to save compute."
                    ),
                    controller_type=self.controller_type,
                )
            )

        # Default steady-state update (respecting memory availability and compute budget)
        if budget_tight and "ewc" in self.available_strategies:
            strat = "ewc"
            overrides = {"epochs": 1}
            reason = "Steady-state under tight compute budget; selecting single-epoch EWC."
        elif has_memory:
            strat = self._choose_fallback(["der_pp", "experience_replay", "ewc"])
            overrides = {"epochs": 1}
            reason = f"Steady-state learning with replay memory available; selecting lightweight {strat}."
        else:
            strat = self._choose_fallback(["ewc", "lwf", "naive_finetune"])
            overrides = {"epochs": 1}
            reason = f"Steady-state learning without replay memory; selecting {strat}."

        return self._record(
            ControllerDecision(
                step=state.step,
                strategy_name=strat,
                overrides=overrides,
                justification=reason,
                controller_type=self.controller_type,
            )
        )
