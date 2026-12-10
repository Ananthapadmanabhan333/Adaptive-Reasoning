"""Resource monitoring for training time, inference latency, memory footprint, and FLOP budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import torch


@dataclass
class StepResourceRecord:
    step: int
    inference_latency_ms: float
    train_time_ms: float
    model_flops: float
    controller_flops: float
    memory_mb: float
    cuda_peak_mb: float


@dataclass
class ResourceSummary:
    total_train_time_s: float
    mean_inference_latency_ms: float
    total_model_flops: float
    total_controller_flops: float
    total_flops: float
    controller_overhead_ratio: float
    peak_memory_mb: float
    peak_cuda_mb: float
    records: list[StepResourceRecord] = field(default_factory=list)


class ResourceMonitor:
    """Tracks exact training time, inference latency, memory consumption, and FLOP parity."""

    def __init__(
        self,
        max_total_flops: float | None = None,
        charge_controller_flops: bool = True,
    ) -> None:
        self.max_total_flops = max_total_flops
        self.charge_controller_flops = charge_controller_flops
        self._records: list[StepResourceRecord] = []
        self._total_model_flops: float = 0.0
        self._total_controller_flops: float = 0.0
        self._total_train_ms: float = 0.0
        self._peak_memory_mb: float = 0.0
        self._peak_cuda_mb: float = 0.0

    @staticmethod
    def now_ms() -> float:
        return time.perf_counter() * 1000.0

    @property
    def cumulative_charged_flops(self) -> float:
        if self.charge_controller_flops:
            return self._total_model_flops + self._total_controller_flops
        return self._total_model_flops

    def remaining_flops_ratio(self) -> float | None:
        if self.max_total_flops is None or self.max_total_flops <= 0.0:
            return None
        rem = max(0.0, self.max_total_flops - self.cumulative_charged_flops)
        return float(rem / self.max_total_flops)

    def record_step(
        self,
        *,
        step: int,
        inference_latency_ms: float,
        train_time_ms: float,
        model_flops: float,
        controller_flops: float,
        memory_bytes: int,
    ) -> StepResourceRecord:
        mem_mb = float(memory_bytes) / (1024.0 * 1024.0)
        cuda_mb = 0.0
        if torch.cuda.is_available():
            try:
                cuda_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            except Exception:
                cuda_mb = 0.0

        self._total_model_flops += float(model_flops)
        self._total_controller_flops += float(controller_flops)
        self._total_train_ms += float(train_time_ms)
        self._peak_memory_mb = max(self._peak_memory_mb, mem_mb)
        self._peak_cuda_mb = max(self._peak_cuda_mb, cuda_mb)

        rec = StepResourceRecord(
            step=step,
            inference_latency_ms=float(inference_latency_ms),
            train_time_ms=float(train_time_ms),
            model_flops=float(model_flops),
            controller_flops=float(controller_flops),
            memory_mb=mem_mb,
            cuda_peak_mb=cuda_mb,
        )
        self._records.append(rec)
        return rec

    def summarize(self) -> ResourceSummary:
        total_flops = self._total_model_flops + self._total_controller_flops
        overhead = (
            self._total_controller_flops / total_flops if total_flops > 0.0 else 0.0
        )
        mean_inf = (
            sum(r.inference_latency_ms for r in self._records) / len(self._records)
            if self._records
            else 0.0
        )
        return ResourceSummary(
            total_train_time_s=self._total_train_ms / 1000.0,
            mean_inference_latency_ms=mean_inf,
            total_model_flops=self._total_model_flops,
            total_controller_flops=self._total_controller_flops,
            total_flops=total_flops,
            controller_overhead_ratio=overhead,
            peak_memory_mb=self._peak_memory_mb,
            peak_cuda_mb=self._peak_cuda_mb,
            records=list(self._records),
        )
