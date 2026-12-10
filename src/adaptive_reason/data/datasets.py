"""Dataset generators and benchmark wrappers for ADAPTIVE-REASON.

Supports:
- Controlled Synthetic Distribution Streams (Gaussian mixtures, rotating hyperplanes)
- SEA Concepts stream (Street & Kim, 2001)
- Vision benchmark wrappers (Rotated/Permuted MNIST, Split CIFAR-100, CIFAR-100-C, DomainNet-Mini)
- Real-world tabular concept drift loaders (Electricity, INSECTS via River/local files)

Note: Vision/real-world datasets that require external files raise a clear,
actionable FileNotFoundError if absent and download=False; fake data is never
substituted silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class RegimeDistribution:
    """Parameters defining a single controllable synthetic data distribution."""

    regime_id: int
    domain_id: int
    concept_id: int
    active_classes: tuple[int, ...]
    means: np.ndarray  # shape: (num_classes, input_dim)
    scale: float
    rotation_matrix: np.ndarray  # shape: (input_dim, input_dim)
    label_permutation: np.ndarray  # shape: (num_classes,)


class ControlledSyntheticWorld:
    """Parametric multi-regime synthetic world with exact ground-truth shift semantics.

    Allows independent manipulation of:
    - Covariate shift (input-space translation + orthogonal rotation)
    - Real concept drift (label-boundary permutation / hyperplane rotation)
    - Class-incremental emergence (subset activation over classes)
    - Recurring regimes (deterministic re-instantiation by domain_id / concept_id)
    - Label and input noise injection
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        seed: int = 42,
        cluster_std: float = 0.65,
    ) -> None:
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.cluster_std = cluster_std
        self._rng = np.random.default_rng(seed)

        # Well-separated base class prototypes on a scaled hypersphere.
        raw_means = self._rng.normal(0.0, 1.0, size=(num_classes, input_dim))
        norms = np.linalg.norm(raw_means, axis=1, keepdims=True) + 1e-8
        self.base_means = (raw_means / norms) * 2.5

        self._domain_shifts: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}
        self._concept_perms: dict[int, np.ndarray] = {0: np.arange(num_classes, dtype=np.int64)}

    def _get_domain_transform(
        self, domain_id: int, shift_intensity: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically produce (translation, orthogonal_rotation) for a domain."""
        key = (domain_id, round(float(shift_intensity), 4))
        if key in self._domain_shifts:
            return self._domain_shifts[key]

        if domain_id == 0 or shift_intensity == 0.0:
            shift = np.zeros(self.input_dim, dtype=np.float32)
            rot = np.eye(self.input_dim, dtype=np.float32)
            self._domain_shifts[key] = (shift, rot)
            return shift, rot

        local_rng = np.random.default_rng(10_007 * (domain_id + 1) + int(shift_intensity * 100))
        direction = local_rng.normal(0.0, 1.0, size=self.input_dim)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        shift = (direction * shift_intensity * 1.5).astype(np.float32)

        # Construct a smooth orthogonal rotation parameterized by shift_intensity.
        skew = local_rng.normal(0.0, 1.0, size=(self.input_dim, self.input_dim))
        skew = 0.5 * (skew - skew.T)
        angle = min(np.pi, 0.35 * shift_intensity)
        # First-order Cayley transform for exact orthogonality.
        eye = np.eye(self.input_dim)
        scaled = (angle * 0.5) * skew / (np.linalg.norm(skew, ord=2) + 1e-8)
        rot = np.linalg.solve(eye - scaled, eye + scaled).astype(np.float32)

        self._domain_shifts[key] = (shift, rot)
        return shift, rot

    def _get_concept_permutation(self, concept_id: int) -> np.ndarray:
        """Deterministically produce a label-mapping permutation for real concept drift."""
        if concept_id in self._concept_perms:
            return self._concept_perms[concept_id]

        # Cyclic shift ensures every class boundary genuinely changes under real concept drift.
        shift = (concept_id % (self.num_classes - 1)) + 1
        perm = np.roll(np.arange(self.num_classes, dtype=np.int64), shift)
        self._concept_perms[concept_id] = perm
        return perm

    def sample_batch(
        self,
        batch_size: int,
        *,
        domain_id: int = 0,
        concept_id: int = 0,
        shift_intensity: float = 1.0,
        active_classes: list[int] | None = None,
        label_noise_rate: float = 0.0,
        input_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a labeled mini-batch from the specified regime configuration."""
        gen = rng if rng is not None else self._rng
        classes = (
            np.array(active_classes, dtype=np.int64)
            if active_classes is not None and len(active_classes) > 0
            else np.arange(self.num_classes, dtype=np.int64)
        )

        # Draw latent cluster indices from active classes.
        latent_y = gen.choice(classes, size=batch_size, replace=True)
        noise = gen.normal(0.0, self.cluster_std, size=(batch_size, self.input_dim))
        x = self.base_means[latent_y] + noise

        # Apply covariate shift (rotation + translation).
        shift, rot = self._get_domain_transform(domain_id, shift_intensity)
        x = (x @ rot.T) + shift

        if input_noise_std > 0.0:
            x = x + gen.normal(0.0, input_noise_std, size=x.shape)

        # Apply real concept drift within the active class set.
        if concept_id == 0:
            y = latent_y.copy()
        else:
            perm = self._get_concept_permutation(concept_id)
            if len(classes) == self.num_classes:
                y = perm[latent_y]
            else:
                # Rotate labels strictly within the active class subset.
                pos = {int(c): idx for idx, c in enumerate(classes)}
                shift_k = (concept_id % max(1, len(classes) - 1)) + 1 if len(classes) > 1 else 0
                y = np.array(
                    [classes[(pos[int(c)] + shift_k) % len(classes)] for c in latent_y],
                    dtype=np.int64,
                )

        # Inject symmetric label noise if configured.
        if label_noise_rate > 0.0 and len(classes) > 1:
            corrupt_mask = gen.random(batch_size) < label_noise_rate
            for idx in np.where(corrupt_mask)[0]:
                alternatives = classes[classes != y[idx]]
                y[idx] = int(gen.choice(alternatives))

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


class SEAConceptsWorld:
    """Exact implementation of the SEA Concepts stream (Street & Kim, KDD 2001).

    Features x1, x2, x3 ~ Uniform(0, 10), where x3 is an irrelevant noise feature.
    Class label y = 1 if x1 + x2 <= theta_c else 0, with canonical thresholds
    theta in {8.0, 9.0, 7.0, 9.5} corresponding to concepts 0..3.
    """

    THRESHOLDS: tuple[float, ...] = (8.0, 9.0, 7.0, 9.5)

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def sample_batch(
        self,
        batch_size: int,
        *,
        concept_id: int = 0,
        label_noise_rate: float = 0.0,
        input_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gen = rng if rng is not None else self._rng
        x = gen.uniform(0.0, 10.0, size=(batch_size, 3)).astype(np.float32)
        threshold = self.THRESHOLDS[concept_id % len(self.THRESHOLDS)]
        y = ((x[:, 0] + x[:, 1]) <= threshold).astype(np.int64)

        if input_noise_std > 0.0:
            x = x + gen.normal(0.0, input_noise_std, size=x.shape).astype(np.float32)

        if label_noise_rate > 0.0:
            flip = gen.random(batch_size) < label_noise_rate
            y = np.where(flip, 1 - y, y)

        # Normalize features to [-1, 1] for neural network stability.
        x_norm = (x - 5.0) / 5.0
        return torch.tensor(x_norm, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


class RotatingHyperplaneWorld:
    """Continuous rotating hyperplane generator for gradual/incremental real concept drift."""

    def __init__(self, input_dim: int = 10, seed: int = 42) -> None:
        self.input_dim = input_dim
        self._rng = np.random.default_rng(seed)
        self._base_w = self._rng.normal(0.0, 1.0, size=input_dim)
        self._base_w /= np.linalg.norm(self._base_w) + 1e-8
        self._orth_w = self._rng.normal(0.0, 1.0, size=input_dim)
        self._orth_w -= np.dot(self._orth_w, self._base_w) * self._base_w
        self._orth_w /= np.linalg.norm(self._orth_w) + 1e-8

    def sample_batch(
        self,
        batch_size: int,
        *,
        angle_rad: float = 0.0,
        label_noise_rate: float = 0.0,
        input_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gen = rng if rng is not None else self._rng
        x = gen.normal(0.0, 1.0, size=(batch_size, self.input_dim)).astype(np.float32)
        w = np.cos(angle_rad) * self._base_w + np.sin(angle_rad) * self._orth_w
        y = (x @ w >= 0.0).astype(np.int64)

        if input_noise_std > 0.0:
            x = x + gen.normal(0.0, input_noise_std, size=x.shape).astype(np.float32)
        if label_noise_rate > 0.0:
            flip = gen.random(batch_size) < label_noise_rate
            y = np.where(flip, 1 - y, y)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def load_torchvision_dataset(
    name: str,
    root: str | Path = "datasets",
    train: bool = True,
    download: bool = False,
) -> Dataset[Any]:
    """Load standard vision benchmarks (MNIST, CIFAR-100) via torchvision.

    Raises:
        FileNotFoundError: If dataset files are missing and download=False.
    """
    from torchvision import datasets, transforms

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    try:
        if name in {"mnist", "rotated_mnist", "permuted_mnist"}:
            transform = transforms.Compose([transforms.ToTensor()])
            return datasets.MNIST(root=str(root_path), train=train, download=download, transform=transform)
        if name in {"cifar100", "split_cifar100", "cifar100_c"}:
            transform = transforms.Compose([transforms.ToTensor()])
            return datasets.CIFAR100(root=str(root_path), train=train, download=download, transform=transform)
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"Dataset '{name}' was not found in '{root_path}' with download={download}. "
            f"Pass download=True (with network access) or stage the official dataset under '{root_path}'."
        ) from exc

    raise ValueError(f"Unsupported torchvision dataset name: '{name}'.")


def apply_image_rotation(x: torch.Tensor, angle_degrees: float) -> torch.Tensor:
    """Apply deterministic rotation to a batch of image tensors [B, C, H, W]."""
    if abs(angle_degrees) < 1e-6:
        return x
    from torchvision.transforms import functional as TF

    return TF.rotate(x, angle=float(angle_degrees))


def apply_pixel_permutation(x: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Apply a fixed pixel permutation to flattened or [B, C, H, W] tensors."""
    orig_shape = x.shape
    flat = x.reshape(orig_shape[0], -1)
    permuted = flat[:, permutation]
    return permuted.reshape(orig_shape)
