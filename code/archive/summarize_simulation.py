#!/usr/bin/env python3
"""Summarize Monte Carlo out-of-sample MSE and plot the four methods.

Reads a combined replication CSV or the per-design CSVs. Writes mean, sample
standard deviation, median, replication count, Monte Carlo standard error,
and a normal-approximation 95% confidence interval for the mean.

Figures use a log MSE axis. Error bars show Monte Carlo uncertainty in the
mean (mean +/- 1.96 * MC SE), not the spread of individual replications.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from paths import PROJECT_DIR
except ImportError:
    try:
        PROJECT_DIR = Path(__file__).resolve().parent.parent
    except NameError:
        cwd = Path.cwd()
        PROJECT_DIR = cwd.parent if cwd.name == "code" else cwd

METHODS = [
    ("mse_oracle", "Oracle"),
    ("mse_whiten", "Whiten"),
    ("mse_pca", "PCA"),
    ("mse_cca", "CCA"),
]
DESIGNS = ("demean", "demean_scale")
COLORS = ("#475569", "#B45309", "#047857", "#6D28D9")
CI_NOTE = ("95% Monte Carlo CIs of the mean (mean ± 1.96 × MC SE), not per-replication spread.\n"
           "Predictions use clean held-out X for every method.")


def load_results(sim_dir: Path) -> pd.DataFrame:
    all_path = sim_dir / "mse_by_replication_all.csv"
    if all_path.exists():
        return pd.read_csv(all_path)

    frames = []
    for design in DESIGNS:
        path = sim_dir / design / "mse_by_replication.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(
            f"No simulation results under {sim_dir}. "
            "Run: python simulation.py --no-save-runs"
        )
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    required = ["design", *(column for column, _ in METHODS)]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"Missing result columns: {missing}")

    rows = []
    for design, group in df.groupby("design", sort=False):
        for column, method in METHODS:
            values = group[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Expected finite, nonnegative MSEs for {design}/{method}.")
            n = len(values)
            mean = values.mean()
            std = values.std(ddof=1) if n > 1 else np.nan
            mc_se = std / np.sqrt(n)
            rows.append({
                "design": design,
                "method": method,
                "mean_mse": mean,
                "std_mse": std,
                "median_mse": np.median(values),
                "n_reps": n,
                "mc_se": mc_se,
                "ci_95_lower": mean - 1.96 * mc_se,
                "ci_95_upper": mean + 1.96 * mc_se,
            })
    if not rows:
        raise ValueError("The replication file contains no results.")
    return pd.DataFrame(rows)


def plot_design(summary: pd.DataFrame, design: str, out_path: Path, ax=None) -> None:
    sub = summary.loc[summary["design"] == design].copy()
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure
    if sub.empty:
        ax.text(0.5, 0.5, "No results", transform=ax.transAxes, ha="center")
        ax.set_title(design)
        if own_figure:
            plt.close(fig)
        return

    order = [label for _, label in METHODS]
    sub = sub.set_index("method").loc[order]
    if (summary["mean_mse"] <= 0).any():
        raise ValueError("A log MSE plot requires strictly positive mean MSEs.")

    # Use common limits across designs so the panels are directly comparable.
    limits = summary[["mean_mse", "ci_95_lower", "ci_95_upper"]].to_numpy().ravel()
    positive = limits[np.isfinite(limits) & (limits > 0)]
    floor, ceiling = positive.min() / 2, positive.max() * 4
    ax.set_yscale("log")
    ax.set_ylim(floor, ceiling)

    for x, (method, row) in enumerate(sub.iterrows()):
        mean, low, high = row["mean_mse"], row["ci_95_lower"], row["ci_95_upper"]
        error = None
        if np.isfinite(low) and np.isfinite(high):
            error = np.array([[mean - max(low, floor)], [high - mean]])
        ax.errorbar(x, mean, yerr=error, fmt="o", markersize=7, capsize=5,
                    color=COLORS[x], elinewidth=1.5, markeredgecolor="white")
        if np.isfinite(low) and low <= 0:
            ax.plot(x, floor * 1.04, marker="v", color=COLORS[x], markersize=5)
        label_y = high if np.isfinite(high) else mean
        ax.annotate(f"{mean:.3g}", (x, label_y), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10)

    title = "Demean" if design == "demean" else "Demean + scale"
    n = int(sub["n_reps"].iloc[0])
    ax.set_title(f"{title}\n{n:,} replications", fontsize=12, pad=12)
    ax.set_xticks(np.arange(len(order)), order)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylabel("Mean out-of-sample MSE (log scale)")
    ax.grid(axis="y", which="major", color="#D1D5DB", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    if own_figure:
        note = CI_NOTE
        if (sub["ci_95_lower"] <= 0).any():
            note += "\nDownward triangles mark lower limits ≤ 0, clipped on the log axis."
        if (sub["n_reps"] < 2).any():
            note += "\nCIs are unavailable with fewer than two replications."
        fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-dir", type=Path, default=PROJECT_DIR)
    ap.add_argument("--sim-dir", type=Path, default=None,
                    help="Default: <project>/data/simulation_run")
    ap.add_argument("--fig-dir", type=Path, default=None,
                    help="Default: <project>/figures")
    args = ap.parse_args()

    project = args.project_dir.resolve()
    sim_dir = (args.sim_dir or project / "data" / "simulation_run").resolve()
    fig_dir = (args.fig_dir or project / "figures").resolve()
    summary = summarize(load_results(sim_dir))
    out_csv = sim_dir / "mse_method_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")
    print(summary.to_string(index=False))

    plot_design(summary, "demean", fig_dir / "sim_mse_demean.png")
    plot_design(summary, "demean_scale", fig_dir / "sim_mse_demean_scale.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, design in zip(axes, DESIGNS):
        plot_design(summary, design, fig_dir / f"sim_mse_{design}.png", ax=ax)
    axes[1].set_ylabel("")
    fig.suptitle("Out-of-sample prediction error", fontsize=15, fontweight="bold", y=0.98)
    note = CI_NOTE + "\nLabels are arithmetic means; narrow intervals may be hidden by markers."
    if (summary["ci_95_lower"] <= 0).any():
        note += "\nDownward triangles mark lower limits ≤ 0, clipped on the log axis."
    if (summary["n_reps"] < 2).any():
        note += "\nCIs are unavailable with fewer than two replications."
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = fig_dir / f"sim_mse_comparison.{suffix}"
        fig.savefig(path, dpi=180)
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
