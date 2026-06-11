from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from muon_superposition.spectral import svd_entropy
from muon_superposition.tms import ToySuperpositionModel, weighted_mse


@torch.no_grad()
def tms_geometry_metrics(
    model: ToySuperpositionModel,
    update: torch.Tensor | None = None,
    represented_threshold: float = 1e-2,
) -> dict[str, float]:
    W = model.W.detach().float()
    col_norm_sq = W.square().sum(dim=0)
    represented = col_norm_sq > represented_threshold
    normalized = W / W.norm(dim=0, keepdim=True).clamp_min(1e-8)
    cosine = normalized.T @ normalized
    offdiag = cosine - torch.diag(torch.diag(cosine))

    metrics = {
        "feature_norm_mean": float(col_norm_sq.mean().item()),
        "feature_norm_max": float(col_norm_sq.max().item()),
        "represented_fraction": float(represented.float().mean().item()),
        "represented_count": float(represented.sum().item()),
        "coherence_mean_abs": float(offdiag.abs().mean().item()),
        "coherence_max_abs": float(offdiag.abs().max().item()),
        "weight_fro_norm": float(W.norm().item()),
    }
    for key, value in svd_entropy(W).items():
        metrics[f"weight_{key}"] = value

    if update is not None:
        U = update.detach().float()
        metrics["update_norm"] = float(U.norm().item())
        for key, value in svd_entropy(U).items():
            metrics[f"update_{key}"] = value
    return metrics


@torch.no_grad()
def exact_feature_ablation_contributions(
    model: ToySuperpositionModel,
    x: torch.Tensor,
    importance: torch.Tensor,
    max_features: int | None = None,
) -> torch.Tensor:
    """Loss increase after zeroing each feature direction column of W.

    Positive values mean the feature direction contributes to reconstruction on
    this batch. This is intentionally causal and helps avoid equating
    polysemanticity with usefulness by definition.
    """
    base_loss = weighted_mse(model(x), x, importance)
    original = model.W.detach().clone()
    n_features = model.n_features if max_features is None else min(max_features, model.n_features)
    deltas = torch.empty(n_features, device=x.device)
    for i in range(n_features):
        model.W[:, i].zero_()
        deltas[i] = weighted_mse(model(x), x, importance) - base_loss
        model.W.copy_(original)
    return deltas.detach()


def summarize_ablation(
    deltas: torch.Tensor,
    prefix: str = "ablation",
) -> dict[str, float]:
    if deltas.numel() == 0:
        return {}
    positive = deltas > 0
    return {
        f"{prefix}_delta_mean": float(deltas.mean().item()),
        f"{prefix}_delta_max": float(deltas.max().item()),
        f"{prefix}_positive_fraction": float(positive.float().mean().item()),
    }


def flatten_metrics(metrics: Mapping[str, object]) -> dict[str, float | int | str]:
    flat: dict[str, float | int | str] = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float)):
            flat[key] = value
        elif isinstance(value, torch.Tensor) and value.ndim == 0:
            flat[key] = float(value.item())
        elif value is None:
            continue
        elif isinstance(value, bool):
            flat[key] = int(value)
        elif isinstance(value, Mapping):
            nested = flatten_metrics(value)
            flat.update({f"{key}.{nested_key}": nested_value for nested_key, nested_value in nested.items()})
        elif isinstance(value, float) and math.isnan(value):
            flat[key] = value
    return flat

