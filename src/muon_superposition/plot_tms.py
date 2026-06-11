from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_runs(root: Path) -> pd.DataFrame:
    frames = []
    for metrics_path in root.glob("**/metrics.csv"):
        frame = pd.read_csv(metrics_path)
        frame["run"] = metrics_path.parent.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No metrics.csv files found under {root}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot TMS sweep diagnostics.")
    parser.add_argument("--runs", default="runs/tms", help="Root containing run directories.")
    parser.add_argument("--out", default="runs/tms/summary.png", help="Output figure path.")
    args = parser.parse_args()

    df = load_runs(Path(args.runs))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    panels = [
        ("loss", "Reconstruction loss"),
        ("represented_fraction", "Represented feature fraction"),
        ("update_effective_rank", "Update effective rank"),
        ("coherence_mean_abs", "Mean absolute feature coherence"),
    ]
    for ax, (metric, title) in zip(axes.flat, panels, strict=True):
        if metric not in df:
            ax.set_visible(False)
            continue
        for run_name, run_df in df.groupby("run"):
            ax.plot(run_df["step"], run_df[metric], label=run_name, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.set_ylabel(metric)
        if metric == "loss":
            ax.set_yscale("log")
    axes.flat[0].legend(fontsize=7, loc="best")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)


if __name__ == "__main__":
    main()

