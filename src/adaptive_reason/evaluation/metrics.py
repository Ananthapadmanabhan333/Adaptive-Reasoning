"""Mathematically defined continual learning and shift-adaptation evaluation engine.

Tracked metrics:
1. Current-task / Prequential accuracy: Acc_t = (1/|B_t|) sum_i 1[y_hat_i == y_i]
2. Anytime Average Incremental Accuracy (AUC-Acc): (1/T) sum_{t=1}^T Acc_t
3. Previous-task retention & Final Average Accuracy (A_T):
   A_T = (1/|K_valid|) sum_{k in K_valid} a_{T, k}
   where K_valid excludes concepts obsoleted by real concept drift (tracked separately).
4. Average Forgetting Measure (F_T; Chaudhry et al., 2019a):
   F_T = (1/|K_prev|) sum_{k in K_prev} max_{j in [t_k, T-1]} (a_{j, k} - a_{T, k})
5. Backward Transfer (BWT; Lopez-Paz & Ranzato, 2017):
   BWT = (1/|K_prev|) sum_{k in K_prev} (a_{T, k} - a_{t_k, k})
6. Forward Transfer (FWT; Lopez-Paz & Ranzato, 2017):
   FWT = (1/|K_future|) sum_{k > 1} (a_{pre(k), k} - a_{rand, k})
7. Adaptation / Detection Delay (Delta t_det): steps from ground-truth shift t* to first alarm.
8. Recovery Time (tau_rec): steps post-t* until prequential accuracy reaches (target - tol).
9. Calibration Reliability: Expected Calibration Error (ECE) and multi-class Brier score.
10. Resource metrics: training time (s), inference latency (ms), FLOPs, peak memory (MB).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_reason.monitoring.profiler import ResourceSummary
from adaptive_reason.streams.base import StreamAuditMetadata
from adaptive_reason.streams.generator import EvaluationProbe
from adaptive_reason.uncertainty.estimator import compute_brier_score, compute_ece


@dataclass
class StepEvaluationRecord:
    step: int
    regime_name: str
    regime_type: str
    prequential_accuracy: float
    ece: float
    brier_score: float
    shift_ground_truth: bool
    shift_detected: bool
    estimated_shift_type: str
    selected_strategy: str
    num_gradient_steps: int = 0
    probe_accuracies: dict[str, float] = field(default_factory=dict)


@dataclass
class EvaluationSummary:
    """Comprehensive scalar and structured evaluation report for one experimental run."""

    final_prequential_accuracy: float
    anytime_average_accuracy: float
    final_average_retention_accuracy: float
    previous_task_retention: float
    obsolete_concept_accuracy: float | None
    forgetting_measure: float
    backward_transfer: float
    forward_transfer: float | None
    worst_regime_accuracy: float
    mean_detection_delay: float | None
    mean_adaptation_delay: float | None
    mean_recovery_time: float | None
    mean_pre_shift_accuracy: float | None
    mean_post_shift_accuracy: float | None
    false_alarm_rate: float
    mean_ece: float
    mean_brier_score: float
    total_train_time_s: float
    mean_inference_latency_ms: float
    total_flops: float
    controller_overhead_ratio: float
    peak_memory_mb: float
    number_of_model_updates: int
    strategy_counts: dict[str, int] = field(default_factory=dict)
    per_regime_accuracy: dict[str, float] = field(default_factory=dict)
    final_probe_accuracies: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_prequential_accuracy": self.final_prequential_accuracy,
            "anytime_average_accuracy": self.anytime_average_accuracy,
            "final_average_retention_accuracy": self.final_average_retention_accuracy,
            "previous_task_retention": self.previous_task_retention,
            "obsolete_concept_accuracy": self.obsolete_concept_accuracy,
            "forgetting_measure": self.forgetting_measure,
            "backward_transfer": self.backward_transfer,
            "forward_transfer": self.forward_transfer,
            "worst_regime_accuracy": self.worst_regime_accuracy,
            "mean_detection_delay": self.mean_detection_delay,
            "mean_adaptation_delay": self.mean_adaptation_delay,
            "mean_recovery_time": self.mean_recovery_time,
            "mean_pre_shift_accuracy": self.mean_pre_shift_accuracy,
            "mean_post_shift_accuracy": self.mean_post_shift_accuracy,
            "false_alarm_rate": self.false_alarm_rate,
            "mean_ece": self.mean_ece,
            "mean_brier_score": self.mean_brier_score,
            "total_train_time_s": self.total_train_time_s,
            "mean_inference_latency_ms": self.mean_inference_latency_ms,
            "total_flops": self.total_flops,
            "controller_overhead_ratio": self.controller_overhead_ratio,
            "peak_memory_mb": self.peak_memory_mb,
            "number_of_model_updates": self.number_of_model_updates,
            "strategy_counts": self.strategy_counts,
            "per_regime_accuracy": self.per_regime_accuracy,
            "final_probe_accuracies": self.final_probe_accuracies,
        }


class EvaluationEngine:
    """Computes continual learning, shift-adaptation, calibration, and transfer metrics."""

    def __init__(
        self,
        probes: dict[str, EvaluationProbe],
        *,
        recovery_tolerance: float = 0.05,
        ece_bins: int = 10,
    ) -> None:
        self.probes = probes
        self.recovery_tolerance = recovery_tolerance
        self.ece_bins = ece_bins

        self.step_records: list[StepEvaluationRecord] = []
        self._baseline_random_probe_acc: dict[str, float] = {}
        self._pre_exposure_probe_acc: dict[str, float] = {}
        self._post_exposure_probe_acc: dict[str, float] = {}
        self._max_probe_acc_seen: dict[str, float] = {}
        self._seen_probes: set[str] = set()
        self._ground_truth_shift_steps: list[int] = []
        self._detected_shift_steps: list[int] = []

    def record_random_init_baselines(self, model: nn.Module, device: torch.device) -> None:
        """Measure initial untrained accuracy on each probe to compute Forward Transfer (FWT)."""
        self._baseline_random_probe_acc = self._evaluate_all_probes(model, device)

    def _evaluate_all_probes(
        self,
        model: nn.Module,
        device: torch.device,
    ) -> dict[str, float]:
        was_training = model.training
        model.eval()
        accs: dict[str, float] = {}
        with torch.no_grad():
            for pid, probe in self.probes.items():
                logits = model(probe.x.to(device))
                preds = logits.argmax(dim=-1).cpu()
                accs[pid] = float((preds == probe.y).float().mean().item())
        if was_training:
            model.train()
        return accs

    def _matching_probe_id(self, audit_meta: StreamAuditMetadata) -> str | None:
        for pid, probe in self.probes.items():
            if (
                probe.domain_id == audit_meta.true_domain_id
                and probe.concept_id == audit_meta.true_concept_id
                and probe.task_id == audit_meta.true_task_id
            ):
                return pid
        # Fallback match on domain & concept
        for pid, probe in self.probes.items():
            if (
                probe.domain_id == audit_meta.true_domain_id
                and probe.concept_id == audit_meta.true_concept_id
            ):
                return pid
        return None

    def record_pre_update_for_fwt(
        self,
        audit_meta: StreamAuditMetadata,
        model: nn.Module,
        device: torch.device,
    ) -> None:
        """Record zero-shot accuracy right before a new regime is trained (for FWT)."""
        pid = self._matching_probe_id(audit_meta)
        if pid is not None and pid not in self._pre_exposure_probe_acc:
            probe = self.probes[pid]
            was_training = model.training
            model.eval()
            with torch.no_grad():
                logits = model(probe.x.to(device))
                acc = float((logits.argmax(dim=-1).cpu() == probe.y).float().mean().item())
            if was_training:
                model.train()
            self._pre_exposure_probe_acc[pid] = acc

    def record_step(
        self,
        *,
        step: int,
        probs: torch.Tensor,
        labels: torch.Tensor,
        audit_meta: StreamAuditMetadata,
        shift_detected: bool,
        estimated_shift_type: str,
        selected_strategy: str,
        model: nn.Module,
        device: torch.device,
        num_gradient_steps: int = 0,
        evaluate_probes: bool = True,
    ) -> StepEvaluationRecord:
        probs_np = probs.detach().cpu().numpy().astype(np.float64)
        labels_np = labels.detach().cpu().numpy().astype(np.int64)
        preds_np = np.argmax(probs_np, axis=1)

        preq_acc = float(np.mean(preds_np == labels_np)) if labels_np.size else 0.0
        ece = compute_ece(probs_np, labels_np, n_bins=self.ece_bins)
        brier = compute_brier_score(probs_np, labels_np)

        if audit_meta.shift_occurred:
            self._ground_truth_shift_steps.append(step)
        if shift_detected:
            self._detected_shift_steps.append(step)

        probe_accs: dict[str, float] = {}
        active_pid = self._matching_probe_id(audit_meta)
        if active_pid is not None:
            self._seen_probes.add(active_pid)

        if evaluate_probes and self.probes:
            probe_accs = self._evaluate_all_probes(model, device)
            for pid, acc in probe_accs.items():
                if pid in self._seen_probes:
                    prev_max = self._max_probe_acc_seen.get(pid, -1.0)
                    self._max_probe_acc_seen[pid] = max(prev_max, acc)
                    if pid == active_pid:
                        self._post_exposure_probe_acc[pid] = acc

        rec = StepEvaluationRecord(
            step=step,
            regime_name=audit_meta.regime_name,
            regime_type=audit_meta.regime_type,
            prequential_accuracy=preq_acc,
            ece=ece,
            brier_score=brier,
            shift_ground_truth=audit_meta.shift_occurred,
            shift_detected=shift_detected,
            estimated_shift_type=estimated_shift_type,
            selected_strategy=selected_strategy,
            num_gradient_steps=int(num_gradient_steps),
            probe_accuracies=probe_accs,
        )
        self.step_records.append(rec)
        return rec

    def summarize(
        self,
        model: nn.Module,
        device: torch.device,
        resource_summary: ResourceSummary,
    ) -> EvaluationSummary:
        """Aggregate all scalar, transfer, forgetting, detection, and resource metrics."""
        final_probes = self._evaluate_all_probes(model, device) if self.probes else {}

        preq_accs = [r.prequential_accuracy for r in self.step_records]
        anytime_acc = float(np.mean(preq_accs)) if preq_accs else 0.0
        final_preq = float(preq_accs[-1]) if preq_accs else 0.0

        # Group prequential accuracy by regime name to expose worst-regime collapse.
        by_regime: dict[str, list[float]] = {}
        for r in self.step_records:
            by_regime.setdefault(r.regime_name, []).append(r.prequential_accuracy)
        per_regime = {k: float(np.mean(v)) for k, v in by_regime.items()}
        worst_regime = float(min(per_regime.values())) if per_regime else 0.0

        # Separate non-obsolete probes (valid retention targets) vs. obsolete concepts.
        valid_pids = [
            pid for pid in self._seen_probes if pid in self.probes and not self.probes[pid].is_obsolete
        ]
        obsolete_pids = [
            pid for pid in self._seen_probes if pid in self.probes and self.probes[pid].is_obsolete
        ]

        final_avg_ret = (
            float(np.mean([final_probes[pid] for pid in valid_pids]))
            if valid_pids
            else final_preq
        )

        # Previous-task retention excludes the very last active task/regime if > 1 valid probes exist.
        last_pid = None
        if self.step_records:
            # Identify last probe seen.
            sorted_valid = sorted(valid_pids, key=lambda p: self.probes[p].task_id)
            if len(sorted_valid) > 1:
                prev_pids = sorted_valid[:-1]
                last_pid = sorted_valid[-1]
            else:
                prev_pids = sorted_valid
        else:
            prev_pids = []

        prev_retention = (
            float(np.mean([final_probes[pid] for pid in prev_pids]))
            if prev_pids
            else final_avg_ret
        )
        obsolete_acc = (
            float(np.mean([final_probes[pid] for pid in obsolete_pids]))
            if obsolete_pids
            else None
        )

        # Forgetting measure (F_T) and Backward Transfer (BWT) over previous non-obsolete tasks.
        forgetting_vals = []
        bwt_vals = []
        for pid in prev_pids:
            if last_pid is not None and pid == last_pid:
                continue
            final_a = final_probes.get(pid, 0.0)
            max_a = self._max_probe_acc_seen.get(pid, final_a)
            post_a = self._post_exposure_probe_acc.get(pid, final_a)
            forgetting_vals.append(max(0.0, max_a - final_a))
            bwt_vals.append(final_a - post_a)

        forgetting = float(np.mean(forgetting_vals)) if forgetting_vals else 0.0
        bwt = float(np.mean(bwt_vals)) if bwt_vals else 0.0

        # Forward Transfer (FWT): pre-exposure accuracy minus random-init baseline for tasks > first.
        fwt_vals = []
        sorted_all = sorted(self._seen_probes, key=lambda p: self.probes[p].task_id)
        for pid in sorted_all[1:]:
            if pid in self._pre_exposure_probe_acc and pid in self._baseline_random_probe_acc:
                fwt_vals.append(
                    self._pre_exposure_probe_acc[pid] - self._baseline_random_probe_acc[pid]
                )
        fwt = float(np.mean(fwt_vals)) if fwt_vals else None

        # Detection delay, adaptation delay, pre/post-shift accuracy, & recovery time.
        delays: list[float] = []
        adapt_delays: list[float] = []
        recoveries: list[float] = []
        pre_shift_accs: list[float] = []
        post_shift_accs: list[float] = []
        for idx, t_star in enumerate(self._ground_truth_shift_steps):
            next_shift = (
                self._ground_truth_shift_steps[idx + 1]
                if idx + 1 < len(self._ground_truth_shift_steps)
                else len(self.step_records)
            )
            window_alarms = [t for t in self._detected_shift_steps if t_star <= t < next_shift]
            if window_alarms:
                delays.append(float(window_alarms[0] - t_star))

            pre_recs = [r for r in self.step_records if max(0, t_star - 3) <= r.step < t_star]
            if pre_recs:
                pre_shift_accs.append(float(np.mean([r.prequential_accuracy for r in pre_recs])))

            seg_records = [r for r in self.step_records if t_star <= r.step < next_shift]
            if seg_records:
                post_window = seg_records[: min(3, len(seg_records))]
                post_shift_accs.append(float(np.mean([r.prequential_accuracy for r in post_window])))

                # Adaptation delay: steps post-t* until first non-noop gradient update executes.
                for local_i, r in enumerate(seg_records):
                    if r.num_gradient_steps > 0:
                        adapt_delays.append(float(local_i))
                        break

                # Target steady-state accuracy: mean of the last 30% of the post-shift segment.
                tail_start = max(0, int(0.7 * len(seg_records)))
                target_acc = float(np.mean([r.prequential_accuracy for r in seg_records[tail_start:]]))
                threshold = target_acc - self.recovery_tolerance
                rec_step = len(seg_records)
                for local_i, r in enumerate(seg_records):
                    if r.prequential_accuracy >= threshold:
                        rec_step = local_i
                        break
                recoveries.append(float(rec_step))

        mean_delay = float(np.mean(delays)) if delays else None
        mean_adapt_delay = float(np.mean(adapt_delays)) if adapt_delays else None
        mean_recovery = float(np.mean(recoveries)) if recoveries else None
        mean_pre_shift = float(np.mean(pre_shift_accs)) if pre_shift_accs else None
        mean_post_shift = float(np.mean(post_shift_accs)) if post_shift_accs else None
        num_model_updates = int(sum(1 for r in self.step_records if r.num_gradient_steps > 0))

        # False Alarm Rate on stationary / non-shift steps outside a small grace window post-shift.
        grace_steps: set[int] = set()
        for t_star in self._ground_truth_shift_steps:
            for dt in range(0, 4):
                grace_steps.add(t_star + dt)
        stationary_steps = [
            r
            for r in self.step_records
            if (not r.shift_ground_truth) and (r.step not in grace_steps) and r.regime_type in {"stationary", "noisy"}
        ]
        if stationary_steps:
            fpr = float(sum(1 for r in stationary_steps if r.shift_detected)) / float(len(stationary_steps))
        else:
            non_grace = [r for r in self.step_records if r.step not in grace_steps]
            fpr = (
                float(sum(1 for r in non_grace if r.shift_detected)) / float(len(non_grace))
                if non_grace
                else 0.0
            )

        strat_counts: dict[str, int] = {}
        for r in self.step_records:
            strat_counts[r.selected_strategy] = strat_counts.get(r.selected_strategy, 0) + 1

        return EvaluationSummary(
            final_prequential_accuracy=final_preq,
            anytime_average_accuracy=anytime_acc,
            final_average_retention_accuracy=final_avg_ret,
            previous_task_retention=prev_retention,
            obsolete_concept_accuracy=obsolete_acc,
            forgetting_measure=forgetting,
            backward_transfer=bwt,
            forward_transfer=fwt,
            worst_regime_accuracy=worst_regime,
            mean_detection_delay=mean_delay,
            mean_adaptation_delay=mean_adapt_delay,
            mean_recovery_time=mean_recovery,
            mean_pre_shift_accuracy=mean_pre_shift,
            mean_post_shift_accuracy=mean_post_shift,
            false_alarm_rate=fpr,
            mean_ece=float(np.mean([r.ece for r in self.step_records])) if self.step_records else 0.0,
            mean_brier_score=(
                float(np.mean([r.brier_score for r in self.step_records])) if self.step_records else 0.0
            ),
            total_train_time_s=resource_summary.total_train_time_s,
            mean_inference_latency_ms=resource_summary.mean_inference_latency_ms,
            total_flops=resource_summary.total_flops,
            controller_overhead_ratio=resource_summary.controller_overhead_ratio,
            peak_memory_mb=resource_summary.peak_memory_mb,
            number_of_model_updates=num_model_updates,
            strategy_counts=strat_counts,
            per_regime_accuracy=per_regime,
            final_probe_accuracies=final_probes,
        )
