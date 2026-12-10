"""Central AdaptiveLearningEngine orchestrating the prequential continual learning loop.

Execution cycle per streaming step t (strictly causal — no future-data or task-label leakage):
1. Sanitize incoming StreamStep via leakage firewall (`sanitize_batch_for_learner`).
2. Prequential Inference & Uncertainty Estimation on incoming batch B_t BEFORE training.
3. Distribution Shift Detection on features, confidence, labels, and prequential errors.
4. Internal Retention Probing on a small stratified slice of the episodic buffer (causal).
5. Adaptive Strategy Selection via Controller (logged with explicit justification).
6. Continual Learning Update via selected strategy (recording FLOPs and timing).
7. Episodic Memory & Calibration Maintenance (storing fresh exemplars + logits).
8. Causal Outcome Feedback to Controller (for bandit reward update) & Offline Audit Evaluation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from adaptive_reason.continual_learning.base import BaseContinualStrategy
from adaptive_reason.continual_learning.strategies import build_strategy_portfolio
from adaptive_reason.controller.base import (
    BaseAdaptiveController,
    ControllerDecision,
    ControllerState,
)
from adaptive_reason.controller.fixed import build_controller
from adaptive_reason.drift.composite import CompositeShiftDetector, CompositeShiftReport
from adaptive_reason.evaluation.metrics import (
    EvaluationEngine,
    EvaluationSummary,
    StepEvaluationRecord,
)
from adaptive_reason.memory.buffer import ExperienceReplayBuffer
from adaptive_reason.models.backbones import BaseContinualModel, build_model
from adaptive_reason.monitoring.profiler import ResourceMonitor, ResourceSummary
from adaptive_reason.streams.generator import DataStreamEngine
from adaptive_reason.streams.leakage import assert_no_audit_leakage, sanitize_batch_for_learner
from adaptive_reason.uncertainty.estimator import UncertaintyEstimator
from adaptive_reason.utils.config import ExperimentConfig
from adaptive_reason.utils.device import DeviceInfo, resolve_device
from adaptive_reason.utils.logging_utils import StructuredLogger
from adaptive_reason.utils.reproducibility import set_global_seed


@dataclass
class EngineRunResult:
    """Complete reproducible record of one ADAPTIVE-REASON execution."""

    config: ExperimentConfig
    device_info: DeviceInfo
    evaluation: EvaluationSummary
    resources: ResourceSummary
    step_records: list[StepEvaluationRecord]
    decisions: list[ControllerDecision]
    shift_history: list[CompositeShiftReport]
    controller_states: list[ControllerState] = field(default_factory=list)


class AdaptiveLearningEngine:
    """Cohesive continual learning and adaptive strategy selection research engine."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.config = config
        set_global_seed(config.seed, deterministic=config.deterministic)
        self.device_info = resolve_device(config.device)
        self.device = self.device_info.device
        self.logger = logger or StructuredLogger(name=f"adaptive_reason.{config.name}")

        self.stream_engine = DataStreamEngine(config.stream, seed=config.seed)
        # Ensure model dimensions stay synchronized with datasets like SEA (3D, 2 classes).
        config.model.num_classes = config.stream.num_classes
        if config.model.architecture == "mlp":
            config.model.input_dim = config.stream.input_dim

        self.model: BaseContinualModel = build_model(config.model, self.device)
        self.memory = ExperienceReplayBuffer(config.memory, seed=config.seed)
        self.drift_detector = CompositeShiftDetector(
            config.drift, num_classes=config.stream.num_classes
        )
        self.uncertainty_estimator = UncertaintyEstimator(config.uncertainty)
        self.controller: BaseAdaptiveController = build_controller(
            config.controller, seed=config.seed
        )

        # Build all strategies required by the controller.
        needed = sorted(set(self.controller.available_strategies) | {config.continual_learning.default_strategy, "noop"})
        self.strategies: dict[str, BaseContinualStrategy] = build_strategy_portfolio(
            needed, config.continual_learning
        )

        self.resource_monitor = ResourceMonitor(
            max_total_flops=config.budget.max_total_flops,
            charge_controller_flops=config.budget.charge_controller_flops,
        )
        self.evaluator = EvaluationEngine(
            probes=self.stream_engine.evaluation_probes,
            recovery_tolerance=config.evaluation.recovery_tolerance,
            ece_bins=config.uncertainty.ece_bins,
        )

    def _measure_retention_probe(self) -> tuple[float | None, float]:
        """Evaluate current model on an internal stratified slice of replay memory.

        Returns:
            (probe_accuracy_or_None, controller_flops_incurred)
        """
        probe = self.memory.sample_probe(self.device)
        if probe is None:
            return None, 0.0
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits = self.model(probe.x)
            acc = float((logits.argmax(dim=-1) == probe.y).float().mean().item())
        if was_training:
            self.model.train()
        flops = self.model.estimate_forward_flops(int(probe.x.shape[0]))
        return acc, flops

    def _total_state_bytes(self) -> int:
        strat_bytes = sum(s.state_bytes() for s in self.strategies.values())
        return self.model.parameter_bytes() + self.memory.memory_bytes() + strat_bytes

    def run(
        self,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> EngineRunResult:
        """Execute the full prequential streaming experiment and return structured results."""
        allow_task_id = self.config.stream.scenario == "task_il" and self.config.stream.expose_task_id
        self.evaluator.record_random_init_baselines(self.model, self.device)
        controller_states: list[ControllerState] = []

        recent_accs: deque[float] = deque(maxlen=8)
        recent_strats: deque[str] = deque(maxlen=6)
        best_retention_probe: float | None = None
        last_probe_acc: float | None = None
        last_decision: ControllerDecision | None = None
        steps_since_shift_action = 999
        dec_freq = max(1, int(self.config.controller.decision_frequency))
        probe_freq = max(1, int(self.config.uncertainty.probe_every_n_steps))
        mc_freq = max(1, int(self.config.uncertainty.mc_every_n_steps))

        for step_packet in self.stream_engine:
            audit_meta = step_packet.audit_meta

            # 0. Record zero-shot accuracy on newly encountered regimes (offline audit only).
            self.evaluator.record_pre_update_for_fwt(audit_meta, self.model, self.device)

            # 1. Strict leakage firewall: extract learner-only batch without audit metadata.
            batch = sanitize_batch_for_learner(step_packet, allow_task_id=allow_task_id).to(self.device)
            assert_no_audit_leakage(batch)

            # 2. Prequential inference + feature extraction + uncertainty estimation BEFORE training.
            t_inf_start = self.resource_monitor.now_ms()
            self.model.eval()
            with torch.no_grad():
                features = self.model.extract_features(batch.x)
            is_adaptive_ctrl = self.config.controller.controller_type in {"rule_based", "bandit"}
            run_mc_step = (
                is_adaptive_ctrl
                and (not self.config.controller.disable_uncertainty)
                and (batch.step % mc_freq == 0)
            )
            orig_unc_method = self.uncertainty_estimator.config.method
            if not run_mc_step and orig_unc_method == "mc_dropout":
                self.uncertainty_estimator.config.method = "softmax"
            unc = self.uncertainty_estimator.estimate(self.model, batch.x, task_id=batch.task_id)
            self.uncertainty_estimator.config.method = orig_unc_method
            inf_ms = self.resource_monitor.now_ms() - t_inf_start

            # Charge extra uncertainty passes (e.g., MC-Dropout / Ensemble) to controller FLOPs.
            ctrl_flops = self.model.estimate_forward_flops(batch.batch_size) * float(unc.extra_forward_passes)

            preds = unc.probs.argmax(dim=-1)
            sample_errors = (preds != batch.y).detach().cpu().numpy().astype(np.float64)
            cur_acc = float(1.0 - np.mean(sample_errors)) if sample_errors.size else 0.0
            recent_accs.append(cur_acc)

            # 3. Distribution shift detection (strictly on causally observed signals).
            if self.config.controller.disable_shift_detection:
                shift_report = CompositeShiftReport(
                    timestamp=batch.step,
                    detected=False,
                    estimated_shift_type="none",
                    confidence=0.0,
                    severity=0.0,
                    novel_classes=(),
                    diagnostic_note="Shift detection disabled for ablation study.",
                )
                self.drift_detector.history.append(shift_report)
            else:
                shift_report = self.drift_detector.update(
                    timestamp=batch.step,
                    features=features.detach().cpu().numpy(),
                    labels=batch.y.detach().cpu().numpy() if batch.is_labeled else preds.detach().cpu().numpy(),
                    sample_errors=sample_errors if batch.is_labeled else None,
                    mean_entropy=None if self.config.controller.disable_uncertainty else unc.predictive_entropy,
                    mean_max_prob=None if self.config.controller.disable_uncertainty else unc.calibrated_max_prob,
                )

            # 4. Internal causal retention probe over episodic buffer (cadence-controlled).
            probe_acc: float | None = last_probe_acc
            retention_drop = 0.0
            should_decide = (batch.step % dec_freq == 0) or (last_decision is None) or shift_report.detected
            if (
                should_decide
                and self.config.controller.controller_type in {"rule_based", "bandit"}
                and len(self.memory) >= 8
                and (batch.step % probe_freq == 0 or shift_report.detected)
            ):
                probe_acc, probe_flops = self._measure_retention_probe()
                last_probe_acc = probe_acc
                ctrl_flops += probe_flops
                if probe_acc is not None:
                    if best_retention_probe is None:
                        best_retention_probe = probe_acc
                    else:
                        retention_drop = max(0.0, best_retention_probe - probe_acc)
                        best_retention_probe = max(best_retention_probe, probe_acc)

            # 5. Adaptive Strategy Controller decision (zero access to audit_meta or future data).
            eff_entropy = 0.0 if self.config.controller.disable_uncertainty else unc.predictive_entropy
            eff_epistemic = 0.0 if self.config.controller.disable_uncertainty else unc.epistemic_uncertainty
            eff_conf = 0.5 if self.config.controller.disable_uncertainty else unc.calibrated_max_prob

            ctrl_state = ControllerState(
                step=batch.step,
                shift_report=shift_report,
                recent_prequential_accuracy=float(np.mean(recent_accs)),
                current_batch_accuracy=cur_acc if batch.is_labeled else None,
                predictive_entropy=eff_entropy,
                epistemic_uncertainty=eff_epistemic,
                calibrated_confidence=eff_conf,
                retention_probe_accuracy=probe_acc,
                retention_drop=retention_drop,
                memory_utilization=self.memory.utilization(),
                memory_mb=self.memory.memory_mb(),
                memory_samples=len(self.memory),
                cumulative_flops=self.resource_monitor.cumulative_charged_flops,
                remaining_flops_ratio=self.resource_monitor.remaining_flops_ratio(),
                recent_strategies=tuple(recent_strats),
                steps_since_last_shift_action=steps_since_shift_action,
            )
            controller_states.append(ctrl_state)
            if should_decide or (
                ctrl_state.remaining_flops_ratio is not None and ctrl_state.remaining_flops_ratio <= 0.02
            ):
                decision = self.controller.select(ctrl_state)
                last_decision = decision
            else:
                assert last_decision is not None
                decision = ControllerDecision(
                    step=batch.step,
                    strategy_name=last_decision.strategy_name,
                    overrides=dict(last_decision.overrides),
                    justification=f"Reusing strategy '{last_decision.strategy_name}' between decision_frequency={dec_freq} steps.",
                    controller_type=self.controller.controller_type,
                )
                self.controller.decision_history.append(decision)
            recent_strats.append(decision.strategy_name)

            if shift_report.detected and decision.strategy_name not in {"noop"}:
                steps_since_shift_action = 0
            else:
                steps_since_shift_action += 1

            # 6. Execute selected continual learning update (applying regularization ablation if set).
            exec_overrides = dict(decision.overrides)
            if self.config.controller.disable_regularization:
                exec_overrides["ewc_lambda"] = 0.0
                exec_overrides["der_alpha"] = 0.0
                exec_overrides["lwf_alpha"] = 0.0

            strategy = self.strategies[decision.strategy_name]
            t_train_start = self.resource_monitor.now_ms()
            update_report = strategy.update(
                model=self.model,
                batch=batch,
                memory=self.memory,
                device=self.device,
                overrides=exec_overrides,
            )
            train_ms = self.resource_monitor.now_ms() - t_train_start

            # 7. Update bounded episodic memory & periodic temperature calibration.
            if batch.is_labeled and self.config.memory.capacity > 0:
                with torch.no_grad():
                    self.model.eval()
                    post_logits = self.model(batch.x, task_id=batch.task_id)
                    # Sample importance proxy: predictive entropy (informative boundary samples).
                    p_post = torch.softmax(post_logits, dim=-1)
                    ent_imp = -torch.sum(p_post * torch.log(torch.clamp(p_post, min=1e-12)), dim=-1) + 0.1
                self.memory.add_batch(
                    x=batch.x,
                    y=batch.y,
                    step=batch.step,
                    logits=post_logits,
                    importances=ent_imp,
                )

            # Refresh temperature scaling periodically on internal replay probe (adaptive controllers only).
            if (
                is_adaptive_ctrl
                and self.config.uncertainty.enable_temperature_scaling
                and batch.step > 0
                and batch.step % 10 == 0
                and len(self.memory) >= 16
            ):
                cal_probe = self.memory.sample_probe(self.device, max_samples=64)
                if cal_probe is not None:
                    self.model.eval()
                    with torch.no_grad():
                        cal_logits = self.model(cal_probe.x)
                    self.uncertainty_estimator.calibrate(cal_logits, cal_probe.y)
                    ctrl_flops += self.model.estimate_forward_flops(int(cal_probe.x.shape[0]))

            # 8. Record resources & causal reward feedback to controller.
            self.resource_monitor.record_step(
                step=batch.step,
                inference_latency_ms=inf_ms,
                train_time_ms=train_ms,
                model_flops=update_report.estimated_flops,
                controller_flops=ctrl_flops,
                memory_bytes=self._total_state_bytes(),
            )

            # Causal reward for bandit controller (no access to audit_meta):
            # combines post-step retention probe stability, prequential accuracy, and normalized FLOP cost.
            post_probe_acc, _ = (
                self._measure_retention_probe()
                if self.config.controller.controller_type == "bandit" and len(self.memory) >= 8
                else (probe_acc, 0.0)
            )
            ret_term = (post_probe_acc - probe_acc) if (post_probe_acc is not None and probe_acc is not None) else 0.0
            base_step_flops = max(1.0, self.model.estimate_forward_flops(batch.batch_size) * 3.0)
            norm_cost = update_report.estimated_flops / base_step_flops
            causal_reward = (
                cur_acc
                + 0.5 * ret_term
                - self.config.controller.bandit_cost_weight * norm_cost
            )
            self.controller.observe_outcome(causal_reward, decision)

            # 9. Offline Audit Evaluation (uses hidden audit_meta strictly for metrics).
            do_eval = (batch.step % self.config.evaluation.eval_every_n_steps == 0) or (
                batch.step == len(self.stream_engine) - 1
            )
            step_eval_rec = self.evaluator.record_step(
                step=batch.step,
                probs=unc.probs,
                labels=batch.y,
                audit_meta=audit_meta,
                shift_detected=shift_report.detected,
                estimated_shift_type=shift_report.estimated_shift_type,
                selected_strategy=decision.strategy_name,
                model=self.model,
                device=self.device,
                num_gradient_steps=update_report.num_gradient_steps,
                evaluate_probes=do_eval,
            )

            if step_callback is not None:
                step_callback(
                    {
                        "step": batch.step,
                        "total_steps": len(self.stream_engine),
                        "regime_name": audit_meta.regime_name,
                        "regime_type": audit_meta.regime_type,
                        "prequential_accuracy": cur_acc,
                        "ece": step_eval_rec.ece,
                        "predictive_entropy": unc.predictive_entropy,
                        "calibrated_confidence": unc.calibrated_max_prob,
                        "shift_detected": shift_report.detected,
                        "shift_type": shift_report.estimated_shift_type,
                        "shift_severity": shift_report.severity,
                        "strategy": decision.strategy_name,
                        "justification": decision.justification,
                        "memory_samples": len(self.memory),
                        "cumulative_flops": self.resource_monitor.cumulative_charged_flops,
                    }
                )

            self.logger.log_event(
                "step_complete",
                {
                    "step": batch.step,
                    "preq_acc": round(cur_acc, 4),
                    "shift_detected": shift_report.detected,
                    "shift_type": shift_report.estimated_shift_type,
                    "strategy": decision.strategy_name,
                    "loss": round(update_report.loss, 4),
                    "flops": round(update_report.estimated_flops + ctrl_flops, 1),
                },
                console=False,
            )

        res_summary = self.resource_monitor.summarize()
        eval_summary = self.evaluator.summarize(self.model, self.device, res_summary)
        return EngineRunResult(
            config=self.config,
            device_info=self.device_info,
            evaluation=eval_summary,
            resources=res_summary,
            step_records=list(self.evaluator.step_records),
            decisions=list(self.controller.decision_history),
            shift_history=list(self.drift_detector.history),
            controller_states=controller_states,
        )
