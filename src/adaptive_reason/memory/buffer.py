"""Bounded experience replay memory management for continual learning.

Supports:
- Strict sample-count and byte-level memory budgets
- Reservoir sampling (Vitter, 1985)
- Class-balanced stratified retention
- Ring (FIFO) sliding window retention
- Importance-weighted retention (retains higher-importance/uncertainty exemplars)
- Historical logit storage for Dark Experience Replay (DER++)
- Drift-triggered stale-sample purging / realignment (motivated by AMR)
- Stratified retention probing for causal forgetting monitoring
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from adaptive_reason.utils.config import MemoryConfig

SelectionStrategy = Literal["reservoir", "class_balanced", "ring", "importance_weighted"]


@dataclass
class MemorySample:
    """Single episodic memory entry stored on CPU to conserve GPU VRAM."""

    x: torch.Tensor
    y: int
    logits: torch.Tensor | None
    step: int
    importance: float = 1.0


@dataclass(frozen=True)
class ReplayBatch:
    """Mini-batch sampled from the episodic replay buffer."""

    x: torch.Tensor
    y: torch.Tensor
    logits: torch.Tensor | None
    steps: torch.Tensor
    importances: torch.Tensor


class ExperienceReplayBuffer:
    """Bounded episodic memory buffer with explicit byte accounting and selection policies."""

    def __init__(self, config: MemoryConfig, seed: int = 42) -> None:
        self.config = config
        self.capacity = int(config.capacity)
        self.max_bytes = config.max_bytes
        self.selection_strategy: SelectionStrategy = config.selection_strategy
        self.store_logits = config.store_logits
        self._rng = np.random.default_rng(seed)

        self._samples: list[MemorySample] = []
        self._seen_count: int = 0
        self._ring_cursor: int = 0
        self._total_purged: int = 0

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def seen_count(self) -> int:
        return self._seen_count

    @property
    def total_purged(self) -> int:
        return self._total_purged

    def memory_bytes(self) -> int:
        """Exact tensor byte footprint of stored exemplars and logits."""
        total = 0
        for s in self._samples:
            total += s.x.numel() * s.x.element_size() + 16
            if s.logits is not None:
                total += s.logits.numel() * s.logits.element_size()
        return total

    def memory_mb(self) -> float:
        return float(self.memory_bytes()) / (1024.0 * 1024.0)

    def utilization(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return float(len(self._samples)) / float(self.capacity)

    def class_distribution(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for s in self._samples:
            counts[s.y] = counts.get(s.y, 0) + 1
        return counts

    def _effective_capacity(self, sample_bytes: int) -> int:
        if self.capacity <= 0:
            return 0
        if self.max_bytes is None or sample_bytes <= 0:
            return self.capacity
        byte_cap = max(0, self.max_bytes // sample_bytes)
        return min(self.capacity, byte_cap)

    def add_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        step: int,
        logits: torch.Tensor | None = None,
        importances: torch.Tensor | None = None,
    ) -> int:
        """Insert a mini-batch into the bounded buffer under the configured policy.

        Returns:
            Number of samples inserted or replacing older entries.
        """
        if self.capacity <= 0:
            self._seen_count += int(x.shape[0])
            return 0

        x_cpu = x.detach().cpu()
        y_cpu = y.detach().cpu()
        logits_cpu = logits.detach().cpu() if (logits is not None and self.store_logits) else None
        imp_cpu = importances.detach().cpu() if importances is not None else None

        inserted = 0
        for i in range(int(x_cpu.shape[0])):
            sample = MemorySample(
                x=x_cpu[i].clone(),
                y=int(y_cpu[i].item()),
                logits=logits_cpu[i].clone() if logits_cpu is not None else None,
                step=step,
                importance=float(imp_cpu[i].item()) if imp_cpu is not None else 1.0,
            )
            sample_bytes = sample.x.numel() * sample.x.element_size() + 16
            if sample.logits is not None:
                sample_bytes += sample.logits.numel() * sample.logits.element_size()
            eff_cap = self._effective_capacity(sample_bytes)
            if eff_cap <= 0:
                self._seen_count += 1
                continue

            if self._add_single(sample, eff_cap):
                inserted += 1
            self._seen_count += 1

        return inserted

    def _add_single(self, sample: MemorySample, eff_cap: int) -> bool:
        if len(self._samples) < eff_cap:
            self._samples.append(sample)
            return True

        if self.selection_strategy == "reservoir":
            # Algorithm R (Vitter, 1985): uniform probability over all seen items.
            idx = int(self._rng.integers(0, self._seen_count + 1))
            if idx < eff_cap:
                self._samples[idx] = sample
                return True
            return False

        if self.selection_strategy == "ring":
            idx = self._ring_cursor % eff_cap
            self._samples[idx] = sample
            self._ring_cursor += 1
            return True

        if self.selection_strategy == "class_balanced":
            counts = self.class_distribution()
            # Find the most over-represented class and evict a random member from it.
            max_count = max(counts.values())
            over_classes = [c for c, cnt in counts.items() if cnt == max_count]
            target_class = int(self._rng.choice(over_classes))
            # If the incoming class is already at max_count, replace with 50% recency chance.
            if sample.y in over_classes and len(over_classes) == len(counts):
                if float(self._rng.random()) > 0.5:
                    return False
            candidates = [idx for idx, s in enumerate(self._samples) if s.y == target_class]
            evict_idx = int(self._rng.choice(candidates))
            self._samples[evict_idx] = sample
            return True

        if self.selection_strategy == "importance_weighted":
            # Replace the lowest-importance entry if the incoming sample is at least as important,
            # or stochastically with small exploration probability to prevent staleness.
            imp_values = np.array([s.importance for s in self._samples], dtype=np.float64)
            min_idx = int(np.argmin(imp_values))
            if sample.importance >= imp_values[min_idx] or float(self._rng.random()) < 0.15:
                self._samples[min_idx] = sample
                return True
            return False

        raise ValueError(f"Unknown selection strategy: '{self.selection_strategy}'.")

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        *,
        importance_weighted: bool = False,
    ) -> ReplayBatch | None:
        """Draw a mini-batch from memory and transfer tensors to target device."""
        if not self._samples or batch_size <= 0:
            return None

        n = min(batch_size, len(self._samples))
        if importance_weighted:
            weights = np.array([max(1e-6, s.importance) for s in self._samples], dtype=np.float64)
            probs = weights / weights.sum()
            indices = self._rng.choice(len(self._samples), size=n, replace=False, p=probs)
        else:
            indices = self._rng.choice(len(self._samples), size=n, replace=False)

        chosen = [self._samples[int(i)] for i in indices]
        xs = torch.stack([s.x for s in chosen], dim=0).to(device)
        ys = torch.tensor([s.y for s in chosen], dtype=torch.long, device=device)
        steps = torch.tensor([s.step for s in chosen], dtype=torch.long, device=device)
        imps = torch.tensor([s.importance for s in chosen], dtype=torch.float32, device=device)

        has_logits = all(s.logits is not None for s in chosen)
        logits = (
            torch.stack([s.logits for s in chosen if s.logits is not None], dim=0).to(device)
            if has_logits
            else None
        )
        return ReplayBatch(x=xs, y=ys, logits=logits, steps=steps, importances=imps)

    def sample_probe(self, device: torch.device, max_samples: int | None = None) -> ReplayBatch | None:
        """Return a stratified retention probe from memory for causal forgetting diagnostics."""
        limit = max_samples if max_samples is not None else self.config.probe_size
        if not self._samples or limit <= 0:
            return None

        by_class: dict[int, list[int]] = {}
        for idx, s in enumerate(self._samples):
            by_class.setdefault(s.y, []).append(idx)

        per_class = max(1, limit // max(1, len(by_class)))
        selected_indices: list[int] = []
        for cls_indices in by_class.values():
            take = min(per_class, len(cls_indices))
            picked = self._rng.choice(cls_indices, size=take, replace=False)
            selected_indices.extend(int(i) for i in picked)

        selected_indices = selected_indices[:limit]
        chosen = [self._samples[i] for i in selected_indices]
        xs = torch.stack([s.x for s in chosen], dim=0).to(device)
        ys = torch.tensor([s.y for s in chosen], dtype=torch.long, device=device)
        steps = torch.tensor([s.step for s in chosen], dtype=torch.long, device=device)
        imps = torch.tensor([s.importance for s in chosen], dtype=torch.float32, device=device)
        has_logits = all(s.logits is not None for s in chosen)
        logits = (
            torch.stack([s.logits for s in chosen if s.logits is not None], dim=0).to(device)
            if has_logits
            else None
        )
        return ReplayBatch(x=xs, y=ys, logits=logits, steps=steps, importances=imps)

    def purge_stale_samples(
        self,
        model: torch.nn.Module,
        device: torch.device,
        purge_fraction: float = 0.35,
        min_age_steps: int = 1,
        current_step: int = 0,
    ) -> int:
        """Selectively remove oldest / highest-loss-discrepancy exemplars under real concept drift.

        Inspired by Adaptive Memory Realignment (Ashrafee et al., 2025): when real concept
        drift invalidates historical P(Y|X) mappings, purging the most contradictory old
        samples prevents buffer poisoning during recovery.
        """
        if not self._samples or purge_fraction <= 0.0:
            return 0

        eligible = [
            idx for idx, s in enumerate(self._samples) if (current_step - s.step) >= min_age_steps
        ]
        if not eligible:
            return 0

        was_training = model.training
        model.eval()
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        scores: list[tuple[float, int]] = []
        with torch.no_grad():
            xs = torch.stack([self._samples[i].x for i in eligible], dim=0).to(device)
            ys = torch.tensor([self._samples[i].y for i in eligible], dtype=torch.long, device=device)
            logits = model(xs)
            losses = loss_fn(logits, ys).detach().cpu().numpy()
            for idx, loss_val in zip(eligible, losses):
                age_weight = 1.0 + 0.05 * max(0, current_step - self._samples[idx].step)
                scores.append((float(loss_val) * age_weight, idx))
        if was_training:
            model.train()

        scores.sort(key=lambda pair: pair[0], reverse=True)
        n_purge = max(1, int(round(len(eligible) * min(1.0, purge_fraction))))
        purge_set = {idx for _, idx in scores[:n_purge]}
        self._samples = [s for idx, s in enumerate(self._samples) if idx not in purge_set]
        self._total_purged += len(purge_set)
        return len(purge_set)

    def clear(self) -> None:
        self._samples.clear()
        self._ring_cursor = 0
