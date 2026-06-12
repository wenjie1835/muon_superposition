from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import trange

from muon_superposition.config import load_yaml, save_yaml
from muon_superposition.metrics import (
    exact_feature_ablation_contributions,
    summarize_ablation,
    tms_geometry_metrics,
)
from muon_superposition.optimizers import build_optimizer
from muon_superposition.tms import (
    SparseFeatureGenerator,
    SpikedSparseFeatureGenerator,
    ToySuperpositionModel,
    make_importance,
    make_spiked_importance,
    weighted_mse,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _make_optimizer(model: ToySuperpositionModel, config: dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = dict(config["optimizer"])
    name = opt_cfg.pop("name")
    return build_optimizer(name, model.parameters(), **opt_cfg)


def evaluate(
    model: ToySuperpositionModel,
    generator: SparseFeatureGenerator,
    importance: torch.Tensor,
    batch_size: int,
    step: int,
    last_update: torch.Tensor | None,
    represented_threshold: float,
    ablation_max_features: int | None,
    data_metrics: dict[str, float] | None = None,
) -> dict[str, float | int]:
    batch = generator.sample(batch_size)
    recon = model(batch.x)
    loss = weighted_mse(recon, batch.x, importance)
    metrics: dict[str, float | int] = {
        "step": step,
        "loss": float(loss.item()),
    }
    metrics.update(
        tms_geometry_metrics(
            model,
            update=last_update,
            represented_threshold=represented_threshold,
        )
    )
    if data_metrics:
        metrics.update(data_metrics)
    if ablation_max_features != 0:
        deltas = exact_feature_ablation_contributions(
            model,
            batch.x,
            importance,
            max_features=ablation_max_features,
        )
        metrics.update(summarize_ablation(deltas))
    return metrics


def run(config: dict[str, Any]) -> Path:
    seed = int(config.get("seed", 0))
    set_seed(seed)
    device = _as_device(config.get("device", "auto"))

    tms_cfg = config["tms"]
    train_cfg = config["train"]
    metrics_cfg = config.get("metrics", {})

    model = ToySuperpositionModel(
        n_features=int(tms_cfg["n_features"]),
        hidden_dim=int(tms_cfg["hidden_dim"]),
        init_scale=float(tms_cfg.get("init_scale", 0.02)),
        relu_output=bool(tms_cfg.get("relu_output", True)),
    ).to(device)
    generator_name = tms_cfg.get("generator", "sparse")
    if generator_name == "spiked_sparse":
        signal_dim = int(tms_cfg["signal_dim"])
        generator = SpikedSparseFeatureGenerator(
            n_features=model.n_features,
            signal_dim=signal_dim,
            covariate_snr=float(tms_cfg.get("covariate_snr", 1.0)),
            feature_probability=float(tms_cfg.get("feature_probability", 0.03)),
            noise_feature_probability=tms_cfg.get("noise_feature_probability"),
            value_distribution=tms_cfg.get("value_distribution", "uniform"),
            device=device,
        )
        if tms_cfg.get("importance", "spiked") == "spiked":
            importance = make_spiked_importance(
                n_features=model.n_features,
                signal_dim=signal_dim,
                noise_importance=float(tms_cfg.get("noise_importance", 0.0)),
                device=device,
            )
        else:
            importance = make_importance(
                n_features=model.n_features,
                kind=tms_cfg.get("importance", "geometric"),
                min_importance=float(tms_cfg.get("min_importance", 0.05)),
                device=device,
            )
    elif generator_name == "sparse":
        importance = make_importance(
            n_features=model.n_features,
            kind=tms_cfg.get("importance", "geometric"),
            min_importance=float(tms_cfg.get("min_importance", 0.05)),
            device=device,
        )
        generator = SparseFeatureGenerator(
            n_features=model.n_features,
            feature_probability=tms_cfg.get("feature_probability", 0.03),
            value_distribution=tms_cfg.get("value_distribution", "uniform"),
            device=device,
        )
    else:
        raise ValueError(f"Unknown tms.generator: {generator_name}")
    data_metrics = generator.diagnostics()
    optimizer = _make_optimizer(model, config)

    run_name = config.get("run_name") or (
        f"{config['optimizer']['name']}_n{model.n_features}_m{model.hidden_dim}_seed{seed}"
    )
    out_dir = Path(config.get("out_dir", "runs/tms")) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config, out_dir / "config.yaml")

    metrics_path = out_dir / "metrics.csv"
    steps = int(train_cfg["steps"])
    batch_size = int(train_cfg["batch_size"])
    eval_every = int(train_cfg.get("eval_every", 100))
    eval_batch_size = int(train_cfg.get("eval_batch_size", batch_size))
    represented_threshold = float(metrics_cfg.get("represented_threshold", 1e-2))
    ablation_max_features = metrics_cfg.get("ablation_max_features", 0)
    if ablation_max_features is not None:
        ablation_max_features = int(ablation_max_features)

    rows: list[dict[str, float | int]] = []
    last_update: torch.Tensor | None = None
    start = time.time()

    for step in trange(steps + 1, desc=run_name):
        if step % eval_every == 0:
            rows.append(
                evaluate(
                    model=model,
                    generator=generator,
                    importance=importance,
                    batch_size=eval_batch_size,
                    step=step,
                    last_update=last_update,
                    represented_threshold=represented_threshold,
                    ablation_max_features=ablation_max_features,
                    data_metrics=data_metrics,
                )
            )

        if step == steps:
            break

        batch = generator.sample(batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss = weighted_mse(model(batch.x), batch.x, importance)
        loss.backward()
        before = model.W.detach().clone()
        optimizer.step()
        last_update = model.W.detach() - before

    rows[-1]["wall_time_sec"] = round(time.time() - start, 3)
    if rows:
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)
    torch.save(
        {
            "model": model.state_dict(),
            "importance": importance.detach().cpu(),
            "config": config,
        },
        out_dir / "checkpoint.pt",
    )
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows[-1], handle, indent=2, sort_keys=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a toy model of superposition experiment.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    args = parser.parse_args()
    run(load_yaml(args.config))


if __name__ == "__main__":
    main()
