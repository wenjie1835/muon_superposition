from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def _load_run(run_dir: Path) -> dict[str, Any] | None:
    config_path = run_dir / "config.yaml"
    summary_path = run_dir / "summary.json"
    if not config_path.exists() or not summary_path.exists():
        return None
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    tms = config["tms"]
    opt = config["optimizer"]
    row = {
        "run": str(run_dir),
        "seed": config.get("seed", 0),
        "optimizer": opt["name"],
        "lr": opt["lr"],
        "weight_decay": opt.get("weight_decay", 0.0),
        "n_features": tms["n_features"],
        "hidden_dim": tms["hidden_dim"],
        "signal_dim": tms.get("signal_dim"),
        "covariate_snr": tms.get("covariate_snr"),
        "noise_importance": tms.get("noise_importance", 0.0),
    }
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            row[key] = value
    return row


def load_summaries(root: Path) -> pd.DataFrame:
    rows = []
    for summary_path in root.glob("**/summary.json"):
        row = _load_run(summary_path.parent)
        if row is not None:
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No summary.json/config.yaml pairs found under {root}")
    return pd.DataFrame(rows)


def pair_against_baseline(df: pd.DataFrame, baseline: str = "adamw") -> pd.DataFrame:
    keys = ["seed", "n_features", "hidden_dim", "signal_dim", "covariate_snr", "noise_importance"]
    rows = []
    for group_key, group in df.groupby(keys, dropna=False):
        base = group[group["optimizer"] == baseline]
        if base.empty:
            continue
        base_row = base.iloc[0]
        for _, row in group.iterrows():
            if row["optimizer"] == baseline:
                continue
            out = {key: value for key, value in zip(keys, group_key, strict=True)}
            out.update(
                {
                    "optimizer": row["optimizer"],
                    "baseline": baseline,
                    "loss_ratio": row["loss"] / base_row["loss"],
                    "represented_delta": row.get("represented_fraction", float("nan"))
                    - base_row.get("represented_fraction", float("nan")),
                    "update_rank_delta": row.get("update_effective_rank", float("nan"))
                    - base_row.get("update_effective_rank", float("nan")),
                    "coherence_delta": row.get("coherence_mean_abs", float("nan"))
                    - base_row.get("coherence_mean_abs", float("nan")),
                    "ablation_delta": row.get("ablation_delta_mean", float("nan"))
                    - base_row.get("ablation_delta_mean", float("nan")),
                    "data_effective_dim_paper": row.get("data_effective_dim_paper", float("nan")),
                    "data_isotropy_score": row.get("data_isotropy_score", float("nan")),
                }
            )
            rows.append(out)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pairwise analysis for spiked-SNR sweeps.")
    parser.add_argument("--runs", default="runs/tms/spiked_snr_core")
    parser.add_argument("--out", default="runs/tms/spiked_snr_core/pairwise.csv")
    parser.add_argument("--baseline", default="adamw")
    args = parser.parse_args()

    df = load_summaries(Path(args.runs))
    pairwise = pair_against_baseline(df, baseline=args.baseline)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pairwise.sort_values(
        ["optimizer", "signal_dim", "noise_importance", "covariate_snr", "seed"]
    ).to_csv(out, index=False)


if __name__ == "__main__":
    main()

