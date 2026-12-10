"""Modular continual learning strategies with documented mathematical formulations.

Implemented strategies (all independently selectable and unit-testable):
1. NoOpStrategy: Zero gradient steps (compute deferral under stationary/noisy regimes).
2. NaiveFineTuningStrategy: Standard sequential cross-entropy fine-tuning.
3. ExperienceReplayStrategy (Chaudhry et al., 2019b): Joint incoming + episodic replay.
4. EWCStrategy (Kirkpatrick et al., 2017; Online EWC per Schwarz et al., 2018):
   Diagonal Fisher quadratic regularization L_cur(theta) + (lambda/2) * sum_i F_i (theta_i - theta*_i)^2.
5. LwFStrategy (Li & Hoiem, 2018): Functional knowledge distillation against previous snapshot logits.
6. DERPlusPlusStrategy (Buzzega et al., 2020): Replay + historical logit MSE distillation
   with shift-modulated regularization weight support (for testing H2).
7. AGEMStrategy (Chaudhry et al., 2019a): Closed-form averaged gradient projection ensuring
   <g_proj, g_ref> >= 0 against episodic memory gradients.
8. TTATentStrategy (Wang et al., 2021; EATA-style entropy filter per Niu et al., 2022):
   Low-FLOP entropy minimization updating only normalization affine parameters.
9. BufferRealignmentStrategy (motivated by AMR; Ashrafee et al., 2025):
   Selectively purges high-discrepancy stale exemplars under real concept drift before updating.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_reason.continual_learning.base import BaseContinualStrategy, UpdateReport
from adaptive_reason.memory.buffer import ExperienceReplayBuffer
from adaptive_reason.models.backbones import BaseContinualModel
from adaptive_reason.streams.base import LearnerBatch
from adaptive_reason.utils.config import ContinualLearningConfig


def _train_step_flops(model: BaseContinualModel, total_samples: int, backprop_factor: float = 3.0) -> float:
    """Forward + backward FLOPs (~3x forward FLOPs for full backprop; ~1.5x for BN-only)."""
    return model.estimate_forward_flops(total_samples) * backprop_factor


class NoOpStrategy(BaseContinualStrategy):
    """Performs zero gradient updates to conserve compute and prevent noise overfitting."""

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="noop", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        return UpdateReport(
            strategy_name=self.name,
            loss=0.0,
            num_gradient_steps=0,
            samples_processed=0,
            replay_samples_used=0,
            estimated_flops=0.0,
            extra={"skipped": True},
        )


class NaiveFineTuningStrategy(BaseContinualStrategy):
    """Sequential fine-tuning minimizing cross-entropy strictly on the incoming batch."""

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="naive_finetune", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        loss_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(batch.x, task_id=batch.task_id)
            loss = loss_fn(logits, batch.y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())

        flops = _train_step_flops(model, batch.batch_size * epochs)
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=batch.batch_size * epochs,
            replay_samples_used=0,
            estimated_flops=flops,
        )


class ExperienceReplayStrategy(BaseContinualStrategy):
    """Experience Replay (Chaudhry et al., 2019b): joint training on current + buffered samples."""

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="experience_replay", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))
        importance_sampling = bool(ov.get("importance_weighted_sampling", False))

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        loss_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0
        replay_used = 0

        for _ in range(epochs):
            opt.zero_grad()
            x_comb, y_comb = batch.x, batch.y
            if memory is not None and len(memory) > 0:
                rep = memory.sample(
                    self.config.replay_batch_size,
                    device=device,
                    importance_weighted=importance_sampling,
                )
                if rep is not None:
                    x_comb = torch.cat([batch.x, rep.x], dim=0)
                    y_comb = torch.cat([batch.y, rep.y], dim=0)
                    replay_used += int(rep.x.shape[0])

            logits = model(x_comb, task_id=batch.task_id)
            loss = loss_fn(logits, y_comb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            total_samples += int(x_comb.shape[0])

        flops = _train_step_flops(model, total_samples)
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=total_samples,
            replay_samples_used=replay_used,
            estimated_flops=flops,
        )


class EWCStrategy(BaseContinualStrategy):
    """Online Elastic Weight Consolidation (Kirkpatrick et al., 2017; Schwarz et al., 2018).

    Formulation:
        L(theta) = L_cur(theta) + (lambda / 2) * sum_i F*_i * (theta_i - theta*_i)^2
    where F*_t = gamma * F*_{t-1} + F_t is the running diagonal Fisher Information Matrix.
    """

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="ewc", config=config)
        self._fisher: dict[str, torch.Tensor] = {}
        self._star_params: dict[str, torch.Tensor] = {}

    def consolidate(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        device: torch.device,
    ) -> float:
        """Update running diagonal empirical Fisher Information Matrix via per-sample squared gradients.

        Computes F_i = (1/N) * sum_{n=1}^N (d log p(y_n | x_n) / d theta_i)^2 over up to
        16 samples from the incoming batch to avoid the 1/B variance underestimate of
        squaring a batch-averaged gradient.
        """
        was_training = model.training
        model.eval()

        n_fisher = min(batch.batch_size, 16)
        accum: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device=device)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        for idx in range(n_fisher):
            model.zero_grad()
            x_i = batch.x[idx : idx + 1]
            y_i = batch.y[idx : idx + 1]
            logits = model(x_i, task_id=batch.task_id)
            log_probs = F.log_softmax(logits, dim=-1)
            nll = F.nll_loss(log_probs, y_i, reduction="sum")
            nll.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    accum[name] += param.grad.detach().pow(2)

        gamma = self.config.ewc_online_gamma
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            grad_sq = accum[name] / float(max(1, n_fisher))
            if name in self._fisher:
                self._fisher[name] = gamma * self._fisher[name].to(device) + grad_sq
            else:
                self._fisher[name] = grad_sq
            self._star_params[name] = param.detach().clone()

        model.zero_grad()
        if was_training:
            model.train()
        return _train_step_flops(model, n_fisher, backprop_factor=2.5)

    def _ewc_penalty(self, model: BaseContinualModel, device: torch.device) -> torch.Tensor:
        if not self._fisher:
            return torch.tensor(0.0, device=device)
        penalty = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if name in self._fisher and name in self._star_params:
                fisher = self._fisher[name].to(device)
                star = self._star_params[name].to(device)
                penalty = penalty + torch.sum(fisher * (param - star).pow(2))
        return 0.5 * penalty

    def state_bytes(self) -> int:
        total = 0
        for t in self._fisher.values():
            total += t.numel() * t.element_size()
        for t in self._star_params.values():
            total += t.numel() * t.element_size()
        return total

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))
        ewc_lambda = float(ov.get("ewc_lambda", self.config.ewc_lambda))
        refresh_fisher = bool(ov.get("refresh_fisher", True))

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        loss_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        last_penalty = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(batch.x, task_id=batch.task_id)
            ce_loss = loss_fn(logits, batch.y)
            pen = self._ewc_penalty(model, device)
            loss = ce_loss + ewc_lambda * pen
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            last_penalty = float(pen.item())

        flops = _train_step_flops(model, batch.batch_size * epochs)
        if refresh_fisher:
            flops += self.consolidate(model, batch, device)

        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=batch.batch_size * epochs,
            replay_samples_used=0,
            estimated_flops=flops,
            extra={"ewc_penalty": last_penalty, "ewc_lambda": ewc_lambda},
        )


class LwFStrategy(BaseContinualStrategy):
    """Learning without Forgetting (Li & Hoiem, 2018): functional logit distillation."""

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="lwf", config=config)
        self._teacher: BaseContinualModel | None = None

    def consolidate(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        device: torch.device,
    ) -> float:
        self._teacher = copy.deepcopy(model).to(device)
        self._teacher.eval()
        for p in self._teacher.parameters():
            p.requires_grad = False
        return 0.0

    def state_bytes(self) -> int:
        if self._teacher is None:
            return 0
        return self._teacher.parameter_bytes()

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))
        alpha = float(ov.get("lwf_alpha", self.config.lwf_alpha))
        temp = float(ov.get("lwf_temperature", self.config.lwf_temperature))

        teacher_logits: torch.Tensor | None = None
        teacher_flops = 0.0
        if self._teacher is not None:
            with torch.no_grad():
                teacher_logits = self._teacher(batch.x, task_id=batch.task_id)
            teacher_flops = model.estimate_forward_flops(batch.batch_size)

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        loss_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(batch.x, task_id=batch.task_id)
            ce_loss = loss_fn(logits, batch.y)
            if teacher_logits is not None and alpha > 0.0:
                p_old = F.softmax(teacher_logits / temp, dim=-1)
                log_p_new = F.log_softmax(logits / temp, dim=-1)
                kd_loss = F.kl_div(log_p_new, p_old, reduction="batchmean") * (temp * temp)
                loss = ce_loss + alpha * kd_loss
            else:
                loss = ce_loss
            loss.backward()
            opt.step()
            total_loss += float(loss.item())

        # Refresh teacher snapshot after update for subsequent streaming batches.
        self.consolidate(model, batch, device)
        flops = _train_step_flops(model, batch.batch_size * epochs) + teacher_flops
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=batch.batch_size * epochs,
            replay_samples_used=0,
            estimated_flops=flops,
            extra={"lwf_alpha": alpha},
        )


class DERPlusPlusStrategy(BaseContinualStrategy):
    """Dark Experience Replay++ (Buzzega et al., 2020) with dynamic regularization modulation.

    Formulation:
        L = CE(f(x_cur), y_cur) + alpha * ||f(x_buf) - z_buf||_2^2 + beta * CE(f(x_buf), y_buf)
    """

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="der_pp", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))
        alpha = float(ov.get("der_alpha", self.config.der_alpha))
        beta = float(ov.get("der_beta", self.config.der_beta))

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        ce_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0
        replay_used = 0

        for _ in range(epochs):
            opt.zero_grad()
            cur_logits = model(batch.x, task_id=batch.task_id)
            loss = ce_fn(cur_logits, batch.y)
            step_samples = batch.batch_size

            if memory is not None and len(memory) > 0:
                rep = memory.sample(self.config.replay_batch_size, device=device)
                if rep is not None:
                    rep_logits = model(rep.x, task_id=batch.task_id)
                    if rep.logits is not None and alpha > 0.0:
                        loss = loss + alpha * F.mse_loss(rep_logits, rep.logits)
                    if beta > 0.0:
                        loss = loss + beta * ce_fn(rep_logits, rep.y)
                    replay_used += int(rep.x.shape[0])
                    step_samples += int(rep.x.shape[0])

            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            total_samples += step_samples

        flops = _train_step_flops(model, total_samples)
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=total_samples,
            replay_samples_used=replay_used,
            estimated_flops=flops,
            extra={"der_alpha": alpha, "der_beta": beta},
        )


class AGEMStrategy(BaseContinualStrategy):
    """Averaged Gradient Episodic Memory (Chaudhry et al., 2019a).

    Projects incoming gradient g onto the half-space <g_proj, g_ref> >= 0:
        g_proj = g - ((g^T g_ref) / (g_ref^T g_ref)) * g_ref   if g^T g_ref < 0.
    """

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="agem", config=config)

    @staticmethod
    def _flatten_grads(params: list[nn.Parameter]) -> torch.Tensor:
        grads = []
        for p in params:
            if p.grad is None:
                grads.append(torch.zeros_like(p).reshape(-1))
            else:
                grads.append(p.grad.detach().reshape(-1))
        return torch.cat(grads)

    @staticmethod
    def _assign_grads(params: list[nn.Parameter], flat_grad: torch.Tensor) -> None:
        offset = 0
        for p in params:
            numel = p.numel()
            p.grad = flat_grad[offset : offset + numel].view_as(p).clone()
            offset += numel

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", self.config.epochs_per_batch))
        lr_scale = float(ov.get("lr_scale", 1.0))

        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = self._build_optimizer(params, lr_scale=lr_scale)
        ce_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0
        replay_used = 0
        projections_applied = 0

        for _ in range(epochs):
            g_ref: torch.Tensor | None = None
            if memory is not None and len(memory) > 0:
                rep = memory.sample(self.config.replay_batch_size, device=device)
                if rep is not None:
                    opt.zero_grad()
                    rep_logits = model(rep.x, task_id=batch.task_id)
                    rep_loss = ce_fn(rep_logits, rep.y)
                    rep_loss.backward()
                    g_ref = self._flatten_grads(params)
                    replay_used += int(rep.x.shape[0])
                    total_samples += int(rep.x.shape[0])

            opt.zero_grad()
            cur_logits = model(batch.x, task_id=batch.task_id)
            loss = ce_fn(cur_logits, batch.y)
            loss.backward()
            total_samples += batch.batch_size

            if g_ref is not None:
                g_cur = self._flatten_grads(params)
                dot = torch.dot(g_cur, g_ref)
                if float(dot.item()) < 0.0:
                    denom = torch.dot(g_ref, g_ref) + 1e-12
                    g_proj = g_cur - (dot / denom) * g_ref
                    self._assign_grads(params, g_proj)
                    projections_applied += 1

            opt.step()
            total_loss += float(loss.item())

        flops = _train_step_flops(model, total_samples)
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=total_samples,
            replay_samples_used=replay_used,
            estimated_flops=flops,
            extra={"projections_applied": projections_applied},
        )


class TTATentStrategy(BaseContinualStrategy):
    """Lightweight Test-Time Adaptation via Entropy Minimization (Tent, Wang et al., 2021)
    with EATA-style high-entropy sample filtering (Niu et al., 2022).

    Updates ONLY normalization affine parameters (gamma, beta) without using labels,
    providing low-FLOP covariate-shift adaptation while preserving backbone weights.
    """

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="tta_tent", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        lr = float(ov.get("tta_lr", self.config.tta_lr))
        ent_margin = float(ov.get("tta_entropy_margin", self.config.tta_entropy_margin))

        norm_params = model.get_norm_parameters()
        if not norm_params:
            return UpdateReport(
                strategy_name=self.name,
                loss=0.0,
                num_gradient_steps=0,
                samples_processed=0,
                replay_samples_used=0,
                estimated_flops=0.0,
                extra={"note": "no_norm_parameters_available"},
            )

        # Freeze non-norm params temporarily so only affine norm parameters update.
        orig_req = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad = False
        for p in norm_params:
            p.requires_grad = True

        model.train()
        opt = torch.optim.Adam(norm_params, lr=lr)
        opt.zero_grad()

        logits = model(batch.x, task_id=batch.task_id)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropies = -torch.sum(probs * log_probs, dim=-1)

        # Active sample filtering (EATA): adapt only on reliable (low-entropy) samples.
        reliable_mask = entropies < ent_margin
        if int(reliable_mask.sum().item()) > 0:
            loss = entropies[reliable_mask].mean()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
            steps_done = 1
        else:
            loss_val = float(entropies.mean().item())
            steps_done = 0

        # Restore original requires_grad state.
        for p, flag in zip(model.parameters(), orig_req):
            p.requires_grad = flag

        # BN-only adaptation incurs substantially less backward FLOPs (~1.5x forward).
        flops = _train_step_flops(model, batch.batch_size, backprop_factor=1.5)
        return UpdateReport(
            strategy_name=self.name,
            loss=loss_val,
            num_gradient_steps=steps_done,
            samples_processed=batch.batch_size,
            replay_samples_used=0,
            estimated_flops=flops,
            extra={"reliable_samples": int(reliable_mask.sum().item())},
        )


class BufferRealignmentStrategy(BaseContinualStrategy):
    """Drift-triggered buffer realignment + plastic adaptation (motivated by AMR, Ashrafee et al., 2025).

    Under real concept drift, selectively purges high-discrepancy stale exemplars from memory
    and performs a fast-plasticity update with reduced historical-logit stiffness.
    """

    def __init__(self, config: ContinualLearningConfig) -> None:
        super().__init__(name="buffer_realignment", config=config)

    def update(
        self,
        model: BaseContinualModel,
        batch: LearnerBatch,
        memory: ExperienceReplayBuffer | None,
        device: torch.device,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> UpdateReport:
        ov = overrides or {}
        epochs = int(ov.get("epochs", max(2, self.config.epochs_per_batch)))
        lr_scale = float(ov.get("lr_scale", 1.5))
        purge_frac = float(ov.get("purge_fraction", self.config.realignment_purge_fraction))

        purged = 0
        probe_flops = 0.0
        if memory is not None and len(memory) > 0:
            probe_flops = model.estimate_forward_flops(len(memory))
            purged = memory.purge_stale_samples(
                model=model,
                device=device,
                purge_fraction=purge_frac,
                current_step=batch.step,
            )

        model.train()
        opt = self._build_optimizer(model.parameters(), lr_scale=lr_scale)
        ce_fn = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0
        replay_used = 0
        for _ in range(epochs):
            opt.zero_grad()
            cur_logits = model(batch.x, task_id=batch.task_id)
            loss = ce_fn(cur_logits, batch.y)
            step_samples = batch.batch_size

            # Mix small weight on remaining fresh/aligned replay samples if available.
            if memory is not None and len(memory) > 0:
                rep = memory.sample(max(4, self.config.replay_batch_size // 2), device=device)
                if rep is not None:
                    rep_logits = model(rep.x, task_id=batch.task_id)
                    loss = loss + 0.25 * ce_fn(rep_logits, rep.y)
                    replay_used += int(rep.x.shape[0])
                    step_samples += int(rep.x.shape[0])

            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            total_samples += step_samples

        flops = _train_step_flops(model, total_samples) + probe_flops
        return UpdateReport(
            strategy_name=self.name,
            loss=total_loss / max(1, epochs),
            num_gradient_steps=epochs,
            samples_processed=total_samples,
            replay_samples_used=replay_used,
            estimated_flops=flops,
            extra={"purged_stale_samples": purged, "lr_scale": lr_scale},
        )


def build_strategy(name: str, config: ContinualLearningConfig) -> BaseContinualStrategy:
    """Instantiate a single continual learning strategy by name."""
    registry: dict[str, type[BaseContinualStrategy]] = {
        "noop": NoOpStrategy,
        "naive_finetune": NaiveFineTuningStrategy,
        "experience_replay": ExperienceReplayStrategy,
        "ewc": EWCStrategy,
        "lwf": LwFStrategy,
        "der_pp": DERPlusPlusStrategy,
        "agem": AGEMStrategy,
        "tta_tent": TTATentStrategy,
        "buffer_realignment": BufferRealignmentStrategy,
    }
    if name not in registry:
        raise ValueError(f"Unknown continual learning strategy '{name}'. Available: {sorted(registry)}")
    return registry[name](config)


def build_strategy_portfolio(
    names: list[str], config: ContinualLearningConfig
) -> dict[str, BaseContinualStrategy]:
    """Build a dictionary of independently selectable strategies."""
    return {name: build_strategy(name, config) for name in names}
