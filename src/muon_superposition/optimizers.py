from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from muon_superposition.spectral import exact_polar_factor, newton_schulz_orthogonalize


def _spectral_step_scale(param: torch.Tensor, enabled: bool) -> float:
    if not enabled or param.ndim != 2:
        return 1.0
    rows, cols = param.shape
    return math.sqrt(max(1.0, rows / max(cols, 1)))


class Muon(Optimizer):
    """Momentum optimizer with Newton-Schulz orthogonalized matrix updates.

    This implementation is intentionally small and experiment-friendly. It is
    suitable for 2D matrix parameters; non-matrix parameters receive momentum SGD
    updates so toy models with a bias term can still run.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        spectral_scale: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("lr must be positive")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "spectral_scale": spectral_scale,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            spectral_scale = group["spectral_scale"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf

                if p.ndim == 2:
                    update = newton_schulz_orthogonalize(update, steps=ns_steps)
                p.add_(update, alpha=-lr * _spectral_step_scale(p, spectral_scale))
        return loss


class ExactPolarMuon(Muon):
    """Muon ablation using an exact SVD polar factor instead of NS iteration."""

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            spectral_scale = group["spectral_scale"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf

                if p.ndim == 2:
                    update = exact_polar_factor(update)
                p.add_(update, alpha=-lr * _spectral_step_scale(p, spectral_scale))
        return loss


class AdamWSpectral(Optimizer):
    """AdamW with the Adam update direction orthogonalized for 2D parameters.

    This is a direct causal control for the hypothesis: if AdamW becomes much
    more Muon-like after spectral flattening, the matrix-update spectrum is a
    plausible mediator rather than a side observation.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        spectral_scale: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("lr must be positive")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
            "spectral_scale": spectral_scale,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]
            spectral_scale = group["spectral_scale"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_correction1 = 1.0 - beta1 ** state["step"]
                bias_correction2 = 1.0 - beta2 ** state["step"]
                update = (exp_avg / bias_correction1) / (
                    (exp_avg_sq / bias_correction2).sqrt() + eps
                )
                if p.ndim == 2:
                    update = newton_schulz_orthogonalize(update, steps=ns_steps)
                p.add_(update, alpha=-lr * _spectral_step_scale(p, spectral_scale))
        return loss


def build_optimizer(
    name: str,
    params: Iterable[nn.Parameter],
    **kwargs: Any,
) -> Optimizer:
    if isinstance(kwargs.get("betas"), list):
        kwargs["betas"] = tuple(kwargs["betas"])
    normalized = name.lower().replace("-", "_")
    if normalized == "adamw":
        return torch.optim.AdamW(params, **kwargs)
    if normalized == "sgdm":
        return torch.optim.SGD(params, **kwargs)
    if normalized == "muon":
        return Muon(params, **kwargs)
    if normalized in {"exact_polar_muon", "polar_muon"}:
        return ExactPolarMuon(params, **kwargs)
    if normalized in {"adamw_spectral", "spectral_adamw"}:
        return AdamWSpectral(params, **kwargs)
    raise ValueError(f"Unknown optimizer: {name}")
