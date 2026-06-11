from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TMSBatch:
    x: torch.Tensor
    feature_mask: torch.Tensor


class SparseFeatureGenerator:
    """Generate nonnegative sparse features with configurable probabilities."""

    def __init__(
        self,
        n_features: int,
        feature_probability: float | torch.Tensor = 0.03,
        value_distribution: str = "uniform",
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_features = n_features
        self.device = torch.device(device)
        if isinstance(feature_probability, torch.Tensor):
            probs = feature_probability.float().to(self.device)
        else:
            probs = torch.full((n_features,), float(feature_probability), device=self.device)
        if probs.shape != (n_features,):
            raise ValueError("feature_probability must be scalar or shape [n_features]")
        self.feature_probability = probs
        self.value_distribution = value_distribution

    def sample(self, batch_size: int) -> TMSBatch:
        mask = torch.rand(batch_size, self.n_features, device=self.device) < self.feature_probability
        if self.value_distribution == "uniform":
            values = torch.rand(batch_size, self.n_features, device=self.device)
        elif self.value_distribution == "ones":
            values = torch.ones(batch_size, self.n_features, device=self.device)
        elif self.value_distribution == "exponential":
            values = torch.empty(batch_size, self.n_features, device=self.device).exponential_()
        else:
            raise ValueError(f"Unknown value_distribution: {self.value_distribution}")
        return TMSBatch(x=values * mask, feature_mask=mask.float())


class ToySuperpositionModel(nn.Module):
    """Anthropic-style toy model with tied encoder/decoder weights.

    W has shape [hidden_dim, n_features]. Reconstruction is ReLU(x W^T W + b).
    Columns of W are the learned feature directions, so this model gives direct
    access to feature norms, interference, and superposition geometry.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        init_scale: float = 0.02,
        relu_output: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.relu_output = relu_output
        self.W = nn.Parameter(torch.empty(hidden_dim, n_features))
        self.b = nn.Parameter(torch.zeros(n_features))
        nn.init.normal_(self.W, std=init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x @ self.W.T
        recon = hidden @ self.W + self.b
        return torch.relu(recon) if self.relu_output else recon


def make_importance(
    n_features: int,
    kind: str = "geometric",
    min_importance: float = 0.05,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    if kind == "ones":
        return torch.ones(n_features, device=device)
    if kind == "linear":
        return torch.linspace(1.0, min_importance, n_features, device=device)
    if kind == "geometric":
        return torch.logspace(0.0, torch.log10(torch.tensor(min_importance)).item(), n_features).to(
            device
        )
    raise ValueError(f"Unknown importance kind: {kind}")


def weighted_mse(recon: torch.Tensor, target: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    return ((recon - target).square() * importance).mean()

