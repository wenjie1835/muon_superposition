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

    def diagnostics(self) -> dict[str, float]:
        probs = self.feature_probability.detach().float()
        # Up to a distribution-dependent constant, the covariance diagonal scales
        # with activation probabilities when all coordinates share value law.
        eigs = probs.clamp_min(1e-12)
        participation = eigs.sum().square() / eigs.square().sum().clamp_min(1e-12)
        return {
            "data_covariate_snr": 1.0,
            "data_signal_dim": float(self.n_features),
            "data_effective_dim_paper": float(self.n_features),
            "data_participation_dim": float(participation.item()),
            "data_isotropy_score": float((participation / self.n_features).item()),
        }


class SpikedSparseFeatureGenerator(SparseFeatureGenerator):
    """Sparse-feature analogue of the spiked covariates model.

    The first `signal_dim` coordinates form a signal subspace with per-coordinate
    amplitude `covariate_snr` times larger than the remaining coordinates. This
    mirrors the paper's r parameter: larger r means a lower effective dimension
    and a more anisotropic data covariance; r=1 is nearly isotropic.
    """

    def __init__(
        self,
        n_features: int,
        signal_dim: int,
        covariate_snr: float = 1.0,
        feature_probability: float = 0.03,
        noise_feature_probability: float | None = None,
        value_distribution: str = "uniform",
        device: str | torch.device = "cpu",
    ) -> None:
        if not 1 <= signal_dim <= n_features:
            raise ValueError("signal_dim must be in [1, n_features]")
        if covariate_snr <= 0.0:
            raise ValueError("covariate_snr must be positive")
        self.signal_dim = int(signal_dim)
        self.covariate_snr = float(covariate_snr)
        noise_probability = (
            float(feature_probability)
            if noise_feature_probability is None
            else float(noise_feature_probability)
        )
        probs = torch.empty(n_features, device=device)
        probs[:signal_dim] = float(feature_probability)
        probs[signal_dim:] = noise_probability
        super().__init__(
            n_features=n_features,
            feature_probability=probs,
            value_distribution=value_distribution,
            device=device,
        )
        self.scales = torch.ones(n_features, device=self.device)
        self.scales[:signal_dim] = self.covariate_snr

    def sample(self, batch_size: int) -> TMSBatch:
        batch = super().sample(batch_size)
        return TMSBatch(x=batch.x * self.scales, feature_mask=batch.feature_mask)

    def diagnostics(self) -> dict[str, float]:
        probs = self.feature_probability.detach().float()
        eigs = probs * self.scales.detach().float().square()
        eigs = eigs.clamp_min(1e-12)
        participation = eigs.sum().square() / eigs.square().sum().clamp_min(1e-12)
        paper_effective_dim = max(
            float(self.signal_dim),
            float(self.n_features) / (self.covariate_snr**2),
        )
        return {
            "data_covariate_snr": self.covariate_snr,
            "data_signal_dim": float(self.signal_dim),
            "data_effective_dim_paper": paper_effective_dim,
            "data_participation_dim": float(participation.item()),
            "data_isotropy_score": float((participation / self.n_features).item()),
        }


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


def make_spiked_importance(
    n_features: int,
    signal_dim: int,
    noise_importance: float = 0.0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    if not 1 <= signal_dim <= n_features:
        raise ValueError("signal_dim must be in [1, n_features]")
    importance = torch.full((n_features,), float(noise_importance), device=device)
    importance[:signal_dim] = 1.0
    return importance


def weighted_mse(recon: torch.Tensor, target: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    return ((recon - target).square() * importance).mean()
