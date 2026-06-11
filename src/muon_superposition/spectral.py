from __future__ import annotations

import torch


def svd_entropy(matrix: torch.Tensor, eps: float = 1e-12) -> dict[str, float]:
    """Return spectral entropy and effective-rank diagnostics for a 2D matrix."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}")

    values = torch.linalg.svdvals(matrix.detach().float())
    values = values[values > eps]
    if values.numel() == 0:
        return {
            "svd_entropy": 0.0,
            "effective_rank": 0.0,
            "stable_rank": 0.0,
            "condition_number": 0.0,
            "spectral_norm": 0.0,
            "fro_norm": 0.0,
        }

    probs = values / values.sum()
    entropy = -(probs * torch.log(probs + eps)).sum()
    effective_rank = torch.exp(entropy)
    stable_rank = values.square().sum() / values.max().square().clamp_min(eps)
    condition = values.max() / values.min().clamp_min(eps)
    return {
        "svd_entropy": float(entropy.item()),
        "effective_rank": float(effective_rank.item()),
        "stable_rank": float(stable_rank.item()),
        "condition_number": float(condition.item()),
        "spectral_norm": float(values.max().item()),
        "fro_norm": float(torch.linalg.vector_norm(values).item()),
    }


def newton_schulz_orthogonalize(
    matrix: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    keep_dtype: bool = True,
) -> torch.Tensor:
    """Approximate the polar factor UV^T of a matrix with Muon's NS iteration.

    This is the common quintic Newton-Schulz update used by Muon implementations.
    It intentionally flattens the nonzero singular spectrum, so it is the key
    mechanism we want to compare against AdamW-like updates.
    """
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}")

    original_dtype = matrix.dtype
    x = matrix.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x

    if transposed:
        x = x.T
    return x.to(original_dtype) if keep_dtype else x


def exact_polar_factor(matrix: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Return UV^T from a thin SVD, with zero singular directions omitted."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}")

    dtype = matrix.dtype
    u, s, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
    mask = s > eps
    if not torch.any(mask):
        return torch.zeros_like(matrix)
    return (u[:, mask] @ vh[mask, :]).to(dtype)


def damp_bottom_singular_directions(
    matrix: torch.Tensor,
    fraction: float = 0.5,
    factor: float = 0.0,
) -> torch.Tensor:
    """Ablation helper: suppress the smallest singular directions of an update."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}")

    u, s, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
    k = int(round(s.numel() * fraction))
    if k > 0:
        s[-k:] = s[-k:] * factor
    return (u @ torch.diag(s) @ vh).to(matrix.dtype)

