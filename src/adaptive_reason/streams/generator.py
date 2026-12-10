"""Data Stream Engine generating controlled non-stationary learning sequences.

Supports:
- Stationary distributions
- Abrupt distribution shifts
- Gradual distribution shifts
- Recurring distributions
- Class-incremental learning (Class-IL)
- Domain-incremental learning (Domain-IL)
- Task-incremental learning (Task-IL)
- Composite multi-regime streams (for testing H1-H4 end-to-end)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from adaptive_reason.data.datasets import (
    ControlledSyntheticWorld,
    RotatingHyperplaneWorld,
    SEAConceptsWorld,
    apply_image_rotation,
    apply_pixel_permutation,
    load_torchvision_dataset,
)
from adaptive_reason.streams.base import (
    LearnerBatch,
    RegimeLabel,
    ShiftGroundTruth,
    StreamAuditMetadata,
    StreamStep,
)
from adaptive_reason.utils.config import StreamConfig, StreamPhaseConfig


@dataclass
class EvaluationProbe:
    """Held-out evaluation dataset representing a specific learned task or regime."""

    probe_id: str
    task_id: int
    domain_id: int
    concept_id: int
    x: torch.Tensor
    y: torch.Tensor
    is_obsolete: bool = False


_VISION_CACHE: dict[tuple[str, str], tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {}


class DataStreamEngine:
    """Deterministic sequential data stream generator with held-out regime probes."""

    def __init__(self, config: StreamConfig, seed: int = 42) -> None:
        self.config = config
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._eval_rng = np.random.default_rng(seed + 99_991)

        self._synthetic_world: ControlledSyntheticWorld | None = None
        self._sea_world: SEAConceptsWorld | None = None
        self._hyperplane_world: RotatingHyperplaneWorld | None = None
        self._vision_train: tuple[torch.Tensor, torch.Tensor] | None = None
        self._vision_test: tuple[torch.Tensor, torch.Tensor] | None = None
        self._vision_train_by_class: dict[int, np.ndarray] = {}
        self._vision_test_by_class: dict[int, np.ndarray] = {}
        self._permutations: dict[int, torch.Tensor] = {}

        self._init_backend()
        self.schedule = self._build_schedule()
        self.evaluation_probes: dict[str, EvaluationProbe] = self._build_evaluation_probes()

    def _init_backend(self) -> None:
        ds = self.config.dataset
        if ds == "synthetic_gaussian":
            self._synthetic_world = ControlledSyntheticWorld(
                input_dim=self.config.input_dim,
                num_classes=self.config.num_classes,
                seed=self.seed,
            )
        elif ds == "sea":
            self.config.input_dim = 3
            self.config.num_classes = 2
            self._sea_world = SEAConceptsWorld(seed=self.seed)
        elif ds == "rotating_hyperplane":
            self.config.num_classes = 2
            self._hyperplane_world = RotatingHyperplaneWorld(
                input_dim=self.config.input_dim, seed=self.seed
            )
        elif ds in {"rotated_mnist", "permuted_mnist", "split_cifar100", "cifar100_c"}:
            cache_family = "mnist" if "mnist" in ds else "cifar100"
            cache_key = (cache_family, str(self.config.data_root))
            if cache_key not in _VISION_CACHE:
                train_ds = load_torchvision_dataset(
                    ds, root=self.config.data_root, train=True, download=self.config.download
                )
                test_ds = load_torchvision_dataset(
                    ds, root=self.config.data_root, train=False, download=self.config.download
                )
                _VISION_CACHE[cache_key] = (
                    self._materialize_dataset(train_ds),
                    self._materialize_dataset(test_ds),
                )
            self._vision_train, self._vision_test = _VISION_CACHE[cache_key]
            self._vision_train_by_class = self._index_by_class(self._vision_train[1])
            self._vision_test_by_class = self._index_by_class(self._vision_test[1])
        else:
            raise ValueError(
                f"Dataset '{ds}' requires local staged files or custom loader; "
                "use synthetic_gaussian, sea, rotating_hyperplane, rotated_mnist, "
                "permuted_mnist, split_cifar100, or cifar100_c."
            )

    @staticmethod
    def _index_by_class(ys: torch.Tensor) -> dict[int, np.ndarray]:
        arr = ys.numpy()
        return {int(c): np.where(arr == c)[0] for c in np.unique(arr)}

    @staticmethod
    def _materialize_dataset(dataset: object) -> tuple[torch.Tensor, torch.Tensor]:
        # Fast tensor materialization for torchvision MNIST / CIFAR100 (avoids per-item PIL loop)
        if hasattr(dataset, "data") and hasattr(dataset, "targets"):
            raw_data = getattr(dataset, "data")
            raw_targets = getattr(dataset, "targets")
            if isinstance(raw_data, torch.Tensor):
                xs = raw_data.float().div(255.0)
                if xs.ndim == 3:
                    xs = xs.unsqueeze(1)  # [N, 1, H, W] for MNIST
            else:
                arr = np.asarray(raw_data, dtype=np.float32) / 255.0
                if arr.ndim == 4 and arr.shape[-1] in {1, 3}:
                    arr = np.transpose(arr, (0, 3, 1, 2))  # [N, C, H, W] for CIFAR
                xs = torch.from_numpy(arr)
            ys = (
                raw_targets.clone().long()
                if isinstance(raw_targets, torch.Tensor)
                else torch.tensor(raw_targets, dtype=torch.long)
            )
            return xs, ys

        xs_list = []
        ys_list = []
        for idx in range(len(dataset)):  # type: ignore[arg-type]
            x_i, y_i = dataset[idx]  # type: ignore[index]
            xs_list.append(x_i)
            ys_list.append(int(y_i))
        return torch.stack(xs_list, dim=0), torch.tensor(ys_list, dtype=torch.long)

    def _build_schedule(self) -> list[dict]:
        """Construct the per-step hidden ground-truth schedule."""
        cfg = self.config
        if cfg.scenario == "composite" and cfg.phases:
            return self._build_composite_schedule(cfg.phases)

        schedule: list[dict] = []
        all_classes = tuple(range(cfg.num_classes))

        if cfg.scenario == "stationary":
            for step in range(cfg.num_steps):
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name="stationary_0",
                        regime_type="stationary",
                        task_id=0,
                        domain_id=0,
                        concept_id=0,
                        active_classes=all_classes,
                        shift_occurred=False,
                        shift_type="none",
                        shift_intensity=0.0,
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                    )
                )
            return schedule

        if cfg.scenario == "abrupt":
            prev_regime = 0
            for step in range(cfg.num_steps):
                regime_idx = step // cfg.shift_frequency
                shifted = regime_idx != prev_regime
                prev_regime = regime_idx
                is_concept = cfg.dataset in {"sea", "rotating_hyperplane"}
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=f"abrupt_r{regime_idx}",
                        regime_type="concept_drift" if is_concept else "covariate_shift",
                        task_id=regime_idx,
                        domain_id=0 if is_concept else regime_idx,
                        concept_id=regime_idx if is_concept else (regime_idx % 2),
                        active_classes=all_classes,
                        shift_occurred=shifted,
                        shift_type="concept" if is_concept else ("mixed" if shifted else "none"),
                        shift_intensity=cfg.shift_intensity if regime_idx > 0 else 0.0,
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                    )
                )
            return schedule

        if cfg.scenario == "gradual":
            # Smoothly transition from regime 0 -> regime 1 -> regime 2 over gradual_window steps.
            for step in range(cfg.num_steps):
                seg = step // cfg.shift_frequency
                pos_in_seg = step % cfg.shift_frequency
                mix_prob = 0.0
                if seg > 0 and pos_in_seg < cfg.gradual_window:
                    mix_prob = float(pos_in_seg + 1) / float(cfg.gradual_window)
                elif seg > 0:
                    mix_prob = 1.0
                shifted = seg > 0 and pos_in_seg == 0
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=f"gradual_r{seg}",
                        regime_type="covariate_shift" if cfg.dataset != "rotating_hyperplane" else "concept_drift",
                        task_id=seg,
                        domain_id=seg,
                        concept_id=seg if cfg.dataset in {"sea", "rotating_hyperplane"} else 0,
                        active_classes=all_classes,
                        shift_occurred=shifted,
                        shift_type=(
                            "concept"
                            if cfg.dataset in {"sea", "rotating_hyperplane"} and seg > 0
                            else ("covariate" if seg > 0 else "none")
                        ),
                        shift_intensity=cfg.shift_intensity * (mix_prob if seg > 0 else 0.0),
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                        extra={"prev_domain_id": max(0, seg - 1), "mix_prob": mix_prob},
                    )
                )
            return schedule

        if cfg.scenario == "recurring":
            # Cyclical pattern: A(0) -> B(1) -> A(0) -> C(2) -> A(0) ...
            pattern = [0, 1, 0, 2, 0, 1]
            prev_dom = pattern[0]
            for step in range(cfg.num_steps):
                dom = pattern[(step // cfg.shift_frequency) % len(pattern)]
                shifted = dom != prev_dom
                prev_dom = dom
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=f"recurring_d{dom}",
                        regime_type="recurring" if step >= 2 * cfg.shift_frequency and dom == 0 else "covariate_shift",
                        task_id=dom,
                        domain_id=dom,
                        concept_id=0,
                        active_classes=all_classes,
                        shift_occurred=shifted,
                        shift_type="covariate" if shifted else "none",
                        shift_intensity=cfg.shift_intensity if dom > 0 else 0.0,
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                    )
                )
            return schedule

        if cfg.scenario in {"class_il", "task_il"}:
            classes_per_task = max(2, cfg.num_classes // cfg.num_tasks)
            steps_per_task = max(1, cfg.num_steps // cfg.num_tasks)
            prev_task = 0
            for step in range(cfg.num_steps):
                task_id = min(cfg.num_tasks - 1, step // steps_per_task)
                start_c = (task_id * classes_per_task) % cfg.num_classes
                end_c = min(cfg.num_classes, start_c + classes_per_task)
                if end_c - start_c < 2:
                    start_c = max(0, cfg.num_classes - 2)
                    end_c = cfg.num_classes
                active = tuple(range(start_c, end_c))
                shifted = task_id != prev_task
                prev_task = task_id
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=f"task_{task_id}",
                        regime_type="task_incremental" if cfg.scenario == "task_il" else "class_incremental",
                        task_id=task_id,
                        domain_id=0,
                        concept_id=0,
                        active_classes=active,
                        shift_occurred=shifted,
                        shift_type="label" if shifted else "none",
                        shift_intensity=1.0 if shifted else 0.0,
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                    )
                )
            return schedule

        if cfg.scenario == "domain_il":
            steps_per_domain = max(1, cfg.num_steps // cfg.num_tasks)
            prev_dom = 0
            for step in range(cfg.num_steps):
                dom = min(cfg.num_tasks - 1, step // steps_per_domain)
                shifted = dom != prev_dom
                prev_dom = dom
                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=f"domain_{dom}",
                        regime_type="domain_incremental",
                        task_id=dom,
                        domain_id=dom,
                        concept_id=0,
                        active_classes=all_classes,
                        shift_occurred=shifted,
                        shift_type="covariate" if shifted else "none",
                        shift_intensity=cfg.shift_intensity * (dom / max(1, cfg.num_tasks - 1)),
                        label_noise=cfg.label_noise_rate,
                        input_noise=cfg.input_noise_std,
                    )
                )
            return schedule

        raise ValueError(f"Unsupported stream scenario: '{cfg.scenario}'.")

    def _build_composite_schedule(self, phases: list[StreamPhaseConfig]) -> list[dict]:
        schedule: list[dict] = []
        step = 0
        all_classes = tuple(range(self.config.num_classes))
        prev_domain = phases[0].domain_id
        prev_concept = phases[0].concept_id
        prev_classes = tuple(phases[0].active_classes) if phases[0].active_classes else all_classes

        for phase_idx, phase in enumerate(phases):
            active = tuple(phase.active_classes) if phase.active_classes else all_classes
            for local_step in range(phase.num_steps):
                is_boundary = phase_idx > 0 and local_step == 0
                shift_type: ShiftGroundTruth = "none"
                if is_boundary:
                    if phase.concept_id != prev_concept:
                        shift_type = "concept"
                    elif active != prev_classes:
                        shift_type = "label"
                    elif phase.domain_id != prev_domain or phase.regime_type == "covariate_shift":
                        shift_type = "covariate"

                mix_prob = 1.0
                if phase.gradual_transition_steps > 0 and local_step < phase.gradual_transition_steps:
                    mix_prob = float(local_step + 1) / float(phase.gradual_transition_steps)

                schedule.append(
                    self._entry(
                        step=step,
                        regime_name=phase.name,
                        regime_type=phase.regime_type,
                        task_id=phase_idx,
                        domain_id=phase.domain_id,
                        concept_id=phase.concept_id,
                        active_classes=active,
                        shift_occurred=is_boundary and shift_type != "none",
                        shift_type=shift_type,
                        shift_intensity=phase.shift_intensity,
                        label_noise=phase.label_noise_rate,
                        input_noise=phase.input_noise_std,
                        extra={"prev_domain_id": prev_domain, "mix_prob": mix_prob},
                    )
                )
                step += 1

            prev_domain = phase.domain_id
            prev_concept = phase.concept_id
            prev_classes = active

        return schedule

    @staticmethod
    def _entry(
        *,
        step: int,
        regime_name: str,
        regime_type: RegimeLabel,
        task_id: int,
        domain_id: int,
        concept_id: int,
        active_classes: tuple[int, ...],
        shift_occurred: bool,
        shift_type: ShiftGroundTruth,
        shift_intensity: float,
        label_noise: float,
        input_noise: float,
        extra: dict | None = None,
    ) -> dict:
        return {
            "step": step,
            "regime_name": regime_name,
            "regime_type": regime_type,
            "task_id": task_id,
            "domain_id": domain_id,
            "concept_id": concept_id,
            "active_classes": active_classes,
            "shift_occurred": shift_occurred,
            "shift_type": shift_type,
            "shift_intensity": shift_intensity,
            "label_noise": label_noise,
            "input_noise": input_noise,
            "extra": extra or {},
        }

    def _sample_from_spec(
        self,
        spec: dict,
        batch_size: int,
        *,
        for_eval: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self._eval_rng if for_eval else self._rng
        label_noise = 0.0 if for_eval else spec["label_noise"]
        input_noise = 0.0 if for_eval else spec["input_noise"]
        mix_prob = float(spec["extra"].get("mix_prob", 1.0))
        prev_domain = int(spec["extra"].get("prev_domain_id", spec["domain_id"]))

        if self._synthetic_world is not None:
            if not for_eval and 0.0 < mix_prob < 1.0 and prev_domain != spec["domain_id"]:
                n_new = max(1, int(round(batch_size * mix_prob)))
                n_old = batch_size - n_new
                x_new, y_new = self._synthetic_world.sample_batch(
                    n_new,
                    domain_id=spec["domain_id"],
                    concept_id=spec["concept_id"],
                    shift_intensity=self.config.shift_intensity,
                    active_classes=list(spec["active_classes"]),
                    label_noise_rate=label_noise,
                    input_noise_std=input_noise,
                    rng=rng,
                )
                if n_old > 0:
                    x_old, y_old = self._synthetic_world.sample_batch(
                        n_old,
                        domain_id=prev_domain,
                        concept_id=spec["concept_id"],
                        shift_intensity=self.config.shift_intensity if prev_domain > 0 else 0.0,
                        active_classes=list(spec["active_classes"]),
                        label_noise_rate=label_noise,
                        input_noise_std=input_noise,
                        rng=rng,
                    )
                    return torch.cat([x_old, x_new], dim=0), torch.cat([y_old, y_new], dim=0)
                return x_new, y_new

            return self._synthetic_world.sample_batch(
                batch_size,
                domain_id=spec["domain_id"],
                concept_id=spec["concept_id"],
                shift_intensity=spec["shift_intensity"],
                active_classes=list(spec["active_classes"]),
                label_noise_rate=label_noise,
                input_noise_std=input_noise,
                rng=rng,
            )

        if self._sea_world is not None:
            return self._sea_world.sample_batch(
                batch_size,
                concept_id=spec["concept_id"],
                label_noise_rate=label_noise,
                input_noise_std=input_noise,
                rng=rng,
            )

        if self._hyperplane_world is not None:
            angle = float(spec["step"]) / max(1, self.config.num_steps) * np.pi * self.config.shift_intensity
            if for_eval:
                angle = float(spec["concept_id"]) * 0.5 * np.pi
            return self._hyperplane_world.sample_batch(
                batch_size,
                angle_rad=angle,
                label_noise_rate=label_noise,
                input_noise_std=input_noise,
                rng=rng,
            )

        # Vision datasets (MNIST / CIFAR-100 variants)
        source = self._vision_test if for_eval else self._vision_train
        by_class = self._vision_test_by_class if for_eval else self._vision_train_by_class
        assert source is not None
        xs, ys = source
        active_classes = list(spec["active_classes"])
        idx_arrays = [by_class[c] for c in active_classes if c in by_class]
        indices = np.concatenate(idx_arrays)
        chosen = rng.choice(indices, size=batch_size, replace=len(indices) < batch_size)
        bx = xs[chosen].clone()
        by = ys[chosen].clone()

        if self.config.dataset == "rotated_mnist":
            angle = float(spec["domain_id"]) * 30.0 * max(0.5, self.config.shift_intensity)
            if not for_eval and 0.0 < mix_prob < 1.0 and prev_domain != spec["domain_id"]:
                prev_angle = float(prev_domain) * 30.0 * max(0.5, self.config.shift_intensity)
                angle = prev_angle + mix_prob * (angle - prev_angle)
            bx = apply_image_rotation(bx, angle)
        elif self.config.dataset == "permuted_mnist":
            dom = spec["domain_id"]
            if dom not in self._permutations:
                perm_rng = np.random.default_rng(self.seed + 5003 * dom)
                flat_dim = int(np.prod(bx.shape[1:]))
                perm = (
                    np.arange(flat_dim) if dom == 0 else perm_rng.permutation(flat_dim)
                )
                self._permutations[dom] = torch.tensor(perm, dtype=torch.long)
            bx = apply_pixel_permutation(bx, self._permutations[dom])

        if input_noise > 0.0:
            bx = torch.clamp(bx + torch.randn_like(bx) * input_noise, 0.0, 1.0)
        if label_noise > 0.0 and len(active_classes) > 1:
            corrupt_mask = rng.random(batch_size) < label_noise
            by_np = by.numpy().copy()
            act_arr = np.array(active_classes, dtype=np.int64)
            for idx in np.where(corrupt_mask)[0]:
                alts = act_arr[act_arr != by_np[idx]]
                by_np[idx] = int(rng.choice(alts))
            by = torch.from_numpy(by_np)
        return bx, by

    def _build_evaluation_probes(self) -> dict[str, EvaluationProbe]:
        """Build clean held-out probes per distinct regime for retention/forgetting tracking."""
        probes: dict[str, EvaluationProbe] = {}
        seen_keys: set[tuple[int, int, tuple[int, ...]]] = set()

        # Identify whether a later phase introduces real concept drift that obsoletes an earlier concept.
        latest_concept_by_domain_classes: dict[tuple[int, tuple[int, ...]], int] = {}
        for spec in self.schedule:
            latest_concept_by_domain_classes[(spec["domain_id"], spec["active_classes"])] = spec["concept_id"]

        for spec in self.schedule:
            key = (spec["domain_id"], spec["concept_id"], spec["active_classes"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            x_eval, y_eval = self._sample_from_spec(
                spec, self.config.eval_samples_per_regime, for_eval=True
            )
            probe_id = f"probe_t{spec['task_id']}_d{spec['domain_id']}_c{spec['concept_id']}"
            latest_c = latest_concept_by_domain_classes[(spec["domain_id"], spec["active_classes"])]
            probes[probe_id] = EvaluationProbe(
                probe_id=probe_id,
                task_id=spec["task_id"],
                domain_id=spec["domain_id"],
                concept_id=spec["concept_id"],
                x=x_eval,
                y=y_eval,
                is_obsolete=(spec["concept_id"] != latest_c),
            )
        return probes

    def __len__(self) -> int:
        return len(self.schedule)

    def __iter__(self) -> Iterator[StreamStep]:
        expose_task = self.config.expose_task_id and self.config.scenario == "task_il"
        for spec in self.schedule:
            x, y = self._sample_from_spec(spec, self.config.batch_size, for_eval=False)
            learner_batch = LearnerBatch(
                x=x,
                y=y,
                step=spec["step"],
                task_id=spec["task_id"] if expose_task else None,
                is_labeled=True,
            )
            audit_meta = StreamAuditMetadata(
                step=spec["step"],
                regime_name=spec["regime_name"],
                regime_type=spec["regime_type"],
                true_task_id=spec["task_id"],
                true_domain_id=spec["domain_id"],
                true_concept_id=spec["concept_id"],
                active_classes=spec["active_classes"],
                shift_occurred=spec["shift_occurred"],
                shift_type=spec["shift_type"],
                shift_intensity=spec["shift_intensity"],
                label_noise_rate=spec["label_noise"],
                input_noise_std=spec["input_noise"],
                extra=spec["extra"],
            )
            yield StreamStep(learner_batch=learner_batch, audit_meta=audit_meta)
