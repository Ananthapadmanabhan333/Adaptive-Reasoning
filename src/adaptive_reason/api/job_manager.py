"""Thread-safe background job manager and real stream/artifact inspector."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine, EngineRunResult
from adaptive_reason.api.schemas import ExperimentCreateRequest, ExperimentStatusResponse
from adaptive_reason.streams.generator import DataStreamEngine
from adaptive_reason.utils.config import (
    BudgetConfig,
    ContinualLearningConfig,
    ControllerConfig,
    EvaluationConfig,
    ExperimentConfig,
    MemoryConfig,
    ModelConfig,
    StreamConfig,
    StreamPhaseConfig,
    UncertaintyConfig,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_safe_experiment_config(req: ExperimentCreateRequest, data_root: Path) -> ExperimentConfig:
    """Translate a strictly validated ExperimentCreateRequest into an ExperimentConfig."""
    # Map dataset-specific input geometry safely
    if req.dataset in {"rotated_mnist", "permuted_mnist"}:
        input_dim = 784
        num_classes = 10
        arch = "mlp"
        hidden_dims = [192, 96]
        input_channels = 1
        image_size = 28
        scenario = req.scenario if req.scenario in {"domain_il", "abrupt", "gradual", "recurring", "stationary"} else "domain_il"
    elif req.dataset == "split_cifar100":
        input_dim = 3072
        num_classes = 100
        arch = "cnn"
        hidden_dims = [128, 64]
        input_channels = 3
        image_size = 32
        scenario = "class_il"
    elif req.dataset == "sea":
        input_dim = 3
        num_classes = 2
        arch = "mlp"
        hidden_dims = [64, 32]
        input_channels = 1
        image_size = 28
        scenario = req.scenario if req.scenario in {"stationary", "abrupt", "gradual", "recurring"} else "abrupt"
    elif req.dataset == "rotating_hyperplane":
        input_dim = 10
        num_classes = 2
        arch = "mlp"
        hidden_dims = [64, 32]
        input_channels = 1
        image_size = 28
        scenario = "gradual" if req.scenario == "composite" else req.scenario
    else:
        input_dim = 16
        num_classes = 6
        arch = "mlp" if req.architecture == "mlp" else "mlp"
        hidden_dims = [128, 64]
        input_channels = 1
        image_size = 28
        scenario = req.scenario

    phases: list[StreamPhaseConfig] = []
    if scenario == "composite":
        step_unit = max(4, req.num_steps // 6)
        phases = [
            StreamPhaseConfig(name="stationary_init", regime_type="stationary", num_steps=step_unit, domain_id=0, concept_id=0, active_classes=[0, 1, 2], shift_intensity=0.0),
            StreamPhaseConfig(name="class_expansion", regime_type="class_incremental", num_steps=step_unit, domain_id=0, concept_id=0, active_classes=[3, 4, 5], shift_intensity=1.0),
            StreamPhaseConfig(name="covariate_shift_d1", regime_type="covariate_shift", num_steps=step_unit, domain_id=1, concept_id=0, active_classes=[0, 1, 2, 3, 4, 5], shift_intensity=req.shift_intensity),
            StreamPhaseConfig(name="noisy_burst", regime_type="noisy", num_steps=max(4, step_unit - 2), domain_id=1, concept_id=0, active_classes=[0, 1, 2, 3, 4, 5], shift_intensity=req.shift_intensity, label_noise_rate=max(0.2, req.label_noise_rate)),
            StreamPhaseConfig(name="real_concept_drift", regime_type="concept_drift", num_steps=step_unit, domain_id=1, concept_id=1, active_classes=[0, 1, 2, 3, 4, 5], shift_intensity=req.shift_intensity),
            StreamPhaseConfig(name="recurring_domain0", regime_type="recurring", num_steps=step_unit, domain_id=0, concept_id=0, active_classes=[0, 1, 2, 3, 4, 5], shift_intensity=0.0),
        ]

    shift_freq = max(4, req.num_steps // max(2, req.num_tasks))

    return ExperimentConfig(
        name=req.name.strip().replace(" ", "_"),
        seed=req.seed,
        deterministic=True,
        device="auto",
        stream=StreamConfig(
            dataset=req.dataset,
            scenario=scenario,  # type: ignore[arg-type]
            input_dim=input_dim,
            num_classes=num_classes,
            num_tasks=req.num_tasks,
            batch_size=req.batch_size,
            num_steps=req.num_steps,
            shift_intensity=req.shift_intensity,
            shift_frequency=shift_freq,
            gradual_window=max(4, shift_freq // 2),
            label_noise_rate=req.label_noise_rate,
            expose_task_id=(scenario == "task_il"),
            eval_samples_per_regime=120,
            data_root=str(data_root),
            download=False,
            phases=phases,
        ),
        model=ModelConfig(
            architecture=arch,  # type: ignore[arg-type]
            input_dim=input_dim,
            input_channels=input_channels,
            image_size=image_size,
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=0.1,
            norm_type="batch",
        ),
        memory=MemoryConfig(
            capacity=req.memory_capacity,
            selection_strategy=req.memory_selection,
            store_logits=True,
            probe_size=min(40, req.memory_capacity) if req.memory_capacity > 0 else 0,
        ),
        uncertainty=UncertaintyConfig(
            method="mc_dropout",
            mc_passes=3,
            mc_every_n_steps=max(2, req.decision_frequency),
            probe_every_n_steps=max(2, req.decision_frequency),
            enable_temperature_scaling=True,
        ),
        continual_learning=ContinualLearningConfig(
            default_strategy=req.learning_strategy,
            optimizer="adam",
            learning_rate=0.0035 if arch == "mlp" else 0.002,
            epochs_per_batch=2,
            replay_batch_size=min(32, req.batch_size),
        ),
        budget=BudgetConfig(
            max_total_flops=req.max_total_flops,
            charge_controller_flops=True,
        ),
        controller=ControllerConfig(
            controller_type=req.controller_type,
            fixed_strategy=req.learning_strategy,
            decision_frequency=req.decision_frequency,
        ),
        evaluation=EvaluationConfig(
            eval_every_n_steps=2 if req.dataset != "split_cifar100" else 5,
            save_artifacts=False,
        ),
    )


@dataclass
class ExperimentJob:
    job_id: str
    request: ExperimentCreateRequest
    config: ExperimentConfig
    status: str = "queued"
    created_utc: str = field(default_factory=_utc_now)
    started_utc: str | None = None
    completed_utc: str | None = None
    started_monotonic: float = 0.0
    elapsed_s: float = 0.0
    current_step: int = 0
    total_steps: int = 0
    latest_telemetry: dict[str, Any] | None = None
    live_steps: list[dict[str, Any]] = field(default_factory=list)
    result: EngineRunResult | None = None
    error: str | None = None


class ExperimentJobManager:
    """Manages bounded background execution of real ADAPTIVE-REASON experiments."""

    def __init__(self, data_root: Path, max_workers: int = 2) -> None:
        self.data_root = data_root
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ar-lab")
        self._lock = threading.Lock()
        self._jobs: dict[str, ExperimentJob] = {}

    def submit(self, req: ExperimentCreateRequest) -> ExperimentJob:
        cfg = build_safe_experiment_config(req, self.data_root)
        # Validate dataset staging before queueing (fails fast with clear message)
        if req.dataset in {"rotated_mnist", "permuted_mnist"} and not (self.data_root / "MNIST").exists():
            raise FileNotFoundError(
                "MNIST is not staged under datasets/. Run scripts/prepare_datasets.py --datasets mnist."
            )
        if req.dataset == "split_cifar100" and not (self.data_root / "cifar-100-python").exists():
            raise FileNotFoundError(
                "CIFAR-100 is not staged under datasets/. Run scripts/prepare_datasets.py --datasets cifar100."
            )

        job_id = f"exp_{uuid.uuid4().hex[:10]}"
        total = (
            sum(p.num_steps for p in cfg.stream.phases)
            if cfg.stream.scenario == "composite" and cfg.stream.phases
            else cfg.stream.num_steps
        )
        job = ExperimentJob(job_id=job_id, request=req, config=cfg, total_steps=total)
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_job, job_id)
        return job

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_utc = _utc_now()
            job.started_monotonic = time.perf_counter()

        def _on_step(payload: dict[str, Any]) -> None:
            with self._lock:
                job.current_step = int(payload["step"]) + 1
                job.total_steps = int(payload["total_steps"])
                job.elapsed_s = time.perf_counter() - job.started_monotonic
                job.latest_telemetry = payload
                job.live_steps.append(payload)

        try:
            engine = AdaptiveLearningEngine(job.config)
            result = engine.run(step_callback=_on_step)
            with self._lock:
                job.result = result
                job.status = "completed"
                job.completed_utc = _utc_now()
                job.elapsed_s = time.perf_counter() - job.started_monotonic
                job.current_step = job.total_steps
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.completed_utc = _utc_now()
                job.elapsed_s = time.perf_counter() - job.started_monotonic
                job.error = f"{type(exc).__name__}: {exc}"

    def get(self, job_id: str) -> ExperimentJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_statuses(self) -> list[ExperimentStatusResponse]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [self.to_status_response(j) for j in reversed(jobs)]

    def counts(self) -> tuple[int, int]:
        with self._lock:
            active = sum(1 for j in self._jobs.values() if j.status in {"queued", "running"})
            done = sum(1 for j in self._jobs.values() if j.status == "completed")
        return active, done

    @staticmethod
    def to_status_response(job: ExperimentJob) -> ExperimentStatusResponse:
        pct = (100.0 * job.current_step / job.total_steps) if job.total_steps > 0 else 0.0
        return ExperimentStatusResponse(
            job_id=job.job_id,
            name=job.config.name,
            status=job.status,  # type: ignore[arg-type]
            created_utc=job.created_utc,
            started_utc=job.started_utc,
            completed_utc=job.completed_utc,
            elapsed_s=round(job.elapsed_s, 3),
            current_step=job.current_step,
            total_steps=job.total_steps,
            progress_pct=round(min(100.0, pct), 1),
            config_summary={
                "dataset": job.config.stream.dataset,
                "scenario": job.config.stream.scenario,
                "architecture": job.config.model.architecture,
                "controller_type": job.config.controller.controller_type,
                "learning_strategy": job.request.learning_strategy,
                "memory_capacity": job.config.memory.capacity,
                "num_tasks": job.config.stream.num_tasks,
                "seed": job.config.seed,
            },
            latest_telemetry=job.latest_telemetry,
            error=job.error,
        )


def build_stream_distribution_projection(
    scenario: str,
    dataset: str = "synthetic_gaussian",
    seed: int = 42,
    shift_intensity: float = 1.6,
) -> dict[str, Any]:
    """Generate real 2D PCA projection of current vs. previous distributions across stream stages."""
    req = ExperimentCreateRequest(
        name="stream_preview",
        dataset=dataset,  # type: ignore[arg-type]
        scenario=scenario,  # type: ignore[arg-type]
        num_steps=36,
        batch_size=32,
        num_tasks=3,
        shift_intensity=shift_intensity,
        seed=seed,
    )
    cfg = build_safe_experiment_config(req, Path("datasets"))
    engine = DataStreamEngine(cfg.stream, seed=seed)

    all_x: list[np.ndarray] = []
    step_meta: list[dict[str, Any]] = []
    step_slices: list[tuple[int, int, np.ndarray]] = []

    cursor = 0
    for packet in engine:
        arr = packet.learner_batch.x.numpy()
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        all_x.append(arr)
        end = cursor + arr.shape[0]
        step_slices.append((cursor, end, packet.learner_batch.y.numpy()))
        m = packet.audit_meta
        step_meta.append(
            {
                "step": m.step,
                "regime_name": m.regime_name,
                "regime_type": m.regime_type,
                "domain_id": m.true_domain_id,
                "concept_id": m.true_concept_id,
                "shift_occurred": m.shift_occurred,
                "shift_type": m.shift_type,
                "shift_intensity": m.shift_intensity,
                "active_classes": list(m.active_classes),
                "label_noise_rate": m.label_noise_rate,
            }
        )
        cursor = end

    mat = np.concatenate(all_x, axis=0)
    n_comp = min(2, mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    proj = pca.fit_transform(mat)
    if n_comp == 1:
        proj = np.hstack([proj, np.zeros((proj.shape[0], 1))])

    # Compute per-step centroid drift & compact scatter points for interactive inspection
    stages: list[dict[str, Any]] = []
    ref_centroid = proj[step_slices[0][0] : step_slices[0][1]].mean(axis=0)
    for meta, (start, end, ys) in zip(step_meta, step_slices):
        pts = proj[start:end]
        centroid = pts.mean(axis=0)
        dist_from_ref = float(np.linalg.norm(centroid - ref_centroid))
        spread = float(np.mean(np.std(pts, axis=0)))
        sample_pts = [
            {"x": round(float(pts[i, 0]), 3), "y": round(float(pts[i, 1]), 3), "label": int(ys[i])}
            for i in range(min(24, pts.shape[0]))
        ]
        stages.append(
            {
                **meta,
                "centroid_x": round(float(centroid[0]), 3),
                "centroid_y": round(float(centroid[1]), 3),
                "centroid_shift_from_init": round(dist_from_ref, 3),
                "feature_spread": round(spread, 3),
                "points": sample_pts,
            }
        )

    return {
        "dataset": cfg.stream.dataset,
        "scenario": cfg.stream.scenario,
        "seed": seed,
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "stages": stages,
    }


def load_archived_run_payload(raw_dir: Path, suite: str, run_id: str) -> dict[str, Any] | None:
    """Safely load a real archived experiment run from results/raw/."""
    # Prevent path traversal
    if ".." in suite or ".." in run_id or "/" in suite or "\\" in suite or "/" in run_id or "\\" in run_id:
        return None
    run_dir = raw_dir / suite / run_id
    if not (run_dir / "summary.json").exists():
        return None

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    steps_df = pd.read_csv(run_dir / "steps.csv") if (run_dir / "steps.csv").exists() else pd.DataFrame()
    decisions = (
        json.loads((run_dir / "decisions.json").read_text(encoding="utf-8"))
        if (run_dir / "decisions.json").exists()
        else []
    )

    steps_clean = steps_df.replace({np.nan: None}).to_dict(orient="records") if not steps_df.empty else []
    return {
        "run_id": run_id,
        "suite": suite,
        "summary": summary,
        "steps": steps_clean,
        "decisions": decisions,
    }
