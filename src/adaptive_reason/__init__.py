"""ADAPTIVE-REASON: Continual Learning and Adaptive Intelligence Under Distribution Shift."""

from adaptive_reason.adaptation.engine import AdaptiveLearningEngine, EngineRunResult
from adaptive_reason.api.runner import compare_experiments, run_experiment
from adaptive_reason.utils.config import ExperimentConfig, load_config, save_config

__version__ = "0.2.0"

__all__ = [
    "AdaptiveLearningEngine",
    "EngineRunResult",
    "ExperimentConfig",
    "__version__",
    "compare_experiments",
    "load_config",
    "run_experiment",
    "save_config",
]
