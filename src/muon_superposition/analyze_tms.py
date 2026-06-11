from __future__ import annotations

import argparse
from pathlib import Path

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


def first_step_at_threshold(
    frame: pd.DataFrame,
    metric: str,
    threshold: float,
    mode: str,
) -> float | None:
    if metric not in frame:
        return None
    if mode == "ge":
        reached = frame[frame[metric] >= threshold]
    elif mode == "le":
        reached = frame[frame[metric] <= threshold]
    else:
        raise ValueError("mode must be 'ge' or 'le'")
    if reached.empty:
        return None
    return float(reached["step"].iloc[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute TMS time-to-threshold summaries.")
    parser.add_argument("--runs", default="runs/tms", help="Root containing run directories.")
    parser.add_argument("--out", default="runs/tms/thresholds.csv", help="Output CSV path.")
    parser.add_argument("--represented", type=float, default=0.5)
    parser.add_argument("--update-rank", type=float, default=8.0)
    parser.add_argument("--loss", type=float, default=None)
    args = parser.parse_args()

    df = load_runs(Path(args.runs))
    rows = []
    for run_name, run_df in df.groupby("run"):
        run_df = run_df.sort_values("step")
        row = {
            "run": run_name,
            "final_loss": float(run_df["loss"].iloc[-1]) if "loss" in run_df else None,
            "final_represented_fraction": (
                float(run_df["represented_fraction"].iloc[-1])
                if "represented_fraction" in run_df
                else None
            ),
            "step_represented_threshold": first_step_at_threshold(
                run_df,
                "represented_fraction",
                args.represented,
                "ge",
            ),
            "step_update_rank_threshold": first_step_at_threshold(
                run_df,
                "update_effective_rank",
                args.update_rank,
                "ge",
            ),
        }
        if args.loss is not None:
            row["step_loss_threshold"] = first_step_at_threshold(run_df, "loss", args.loss, "le")
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("run").to_csv(out, index=False)


if __name__ == "__main__":
    main()

