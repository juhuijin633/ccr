"""Standalone figure mapping for the current paper's Corollary 2.

``plot_mse_comparison(summary_rows, output_dir)`` compares one simulation setting.
``plot_penalty_grid(summary_rows, output_dir)`` compares penalty candidates.
``plot_design(draw, estimators, output_dir)`` plots penalty boundaries and
phase locations. ``plot_simulation(summary_rows, output_dir)`` connects actual
Monte Carlo MSE ratios with benchmark VSR. All save PNG and PDF files and
return their paths. Matplotlib is imported only when a figure is requested.
"""

import csv
from pathlib import Path

import numpy as np

from .diagnostics import benchmark_risk, directional_coordinates
from .estimators import METHODS, REGULARIZED_METHODS, estimator_from_prepared


LABELS = {"pca": "PCA", "whiten": "Whiten", "cca": "CCA",
          "first_stage_ridge": "First-stage ridge", "covariate_filter": "Covariate filter",
          "alignment_ridge": "Alignment ridge", "projected_design_ridge": "Projected-design ridge"}
COLORS = dict(zip(METHODS, ("#263746", "#007F86", "#D28321", "#9C4A67", "#5369AF", "#427B42", "#813EAA")))


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    return plt


def _save(fig, output_dir, stem):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"{stem}.{suffix}"
        fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
        paths.append(path)
    _pyplot().close(fig)
    return paths


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.16, linewidth=.7)
    ax.set_axisbelow(True)


def _footer(fig, note, handles, labels, columns=4):
    # Reserve space explicitly: constrained-layout does not stack a figure
    # legend and a supxlabel reliably, especially with two legend rows.
    fig.get_layout_engine().set(rect=(0, .21, 1, .79))
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065),
                   ncol=columns, frameon=False, fontsize=9)
    fig.text(.5, .012, note, ha="center", va="bottom", fontsize=9)


def _positive_range(values, default=(1e-3, 1e2)):
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values) & (values > 0)]
    if not good.size:
        return default
    return max(min(float(good.min()) / 12, default[0]), 1e-12), min(max(float(good.max()) * 12, default[1]), 1e12)


def plot_mse_comparison(summary_rows, output_dir):
    """Compare coefficient MSE and MSE/PCA for one parameter setting.

    Accept one run_simulation summary row per method. Missing/failed estimates
    are marked unavailable; error bars show +/-1.96 Monte Carlo standard errors.
    """
    rows = list(summary_rows)
    by_method = {row["method"]: row for row in rows}
    if len(by_method) != len(rows):
        raise ValueError("plot_mse_comparison expects one parameter setting")
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout="constrained")
    for ax, field, title in zip(axes, ("mse", "mse_ratio"),
                                 ("Coefficient MSE", "MSE relative to PCA")):
        _style(ax)
        for i, method in enumerate(METHODS):
            row = by_method.get(method, {})
            value = float(row.get(field, np.nan))
            if row.get("failures", 0) or not np.isfinite(value) or value < 0:
                ax.text(.02, i, "unavailable", transform=ax.get_yaxis_transform(),
                        va="center", color="#777777", fontsize=9)
                continue
            ax.barh(i, value, height=.58, color=COLORS[method], alpha=.8)
            ax.plot(value, i, "o", color=COLORS[method], markersize=4, clip_on=False)
            error = float(row.get(f"{field}_mcse", np.nan))
            if np.isfinite(error) and error >= 0:
                ax.errorbar(value, i, xerr=1.96*error, fmt="none", ecolor="#333333",
                            capsize=3, linewidth=1)
        ax.set(title=title, xlabel="Mean squared coefficient error" if field == "mse" else "MSE / PCA MSE")
        ax.set_xlim(left=0)
        ax.set_yticks(range(len(METHODS)), [LABELS[method] for method in METHODS])
    axes[0].invert_yaxis()
    axes[1].axvline(1, color="#555555", linestyle="--", linewidth=1)
    fig.suptitle("Estimator comparison · one simulation setting", fontsize=14, fontweight="bold")
    fig.supxlabel("Error bars: ±1.96 Monte Carlo SE. Ratios below 1 improve on PCA.", fontsize=9)
    return _save(fig, output_dir, "mse_comparison")


def plot_penalty_grid(summary_rows, output_dir):
    """Overlay simulated and theoretical clean-benchmark MSE/PCA curves.

    Use summary rows from paired runs with the same DGP, seed, and replications.
    Zero penalties are supported. Crosses mark unavailable risks; error bars
    describe Monte Carlo precision, not inference confidence intervals.
    """
    rows = list(summary_rows)
    if not rows or any(row["method"] not in REGULARIZED_METHODS for row in rows):
        raise ValueError("provide penalty-grid summary rows for regularized estimators")
    penalties = np.array([row["penalty"] for row in rows], dtype=float)
    if np.any(~np.isfinite(penalties)) or np.any(penalties < 0):
        raise ValueError("penalties must be finite and nonnegative")
    positive = penalties[penalties > 0]
    plt = _pyplot()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.6, 5.4), layout="constrained")
    _style(ax)
    styles = (("mse_ratio", "-", "o", "Simulated DGP risk"),
              ("benchmark_mse_ratio", "--", "s", "Theoretical risk (clean benchmark)"))
    methods = [method for method in REGULARIZED_METHODS
               if any(row["method"] == method for row in rows)]
    lower_limits = []
    for method in methods:
        selected = sorted((row for row in rows if row["method"] == method),
                          key=lambda row: row["penalty"])
        for field, linestyle, marker, label in styles:
            x = np.array([row["penalty"] for row in selected])
            y = np.array([row.get(field, np.nan) for row in selected], dtype=float)
            valid = np.isfinite(y) & (y >= 0) & np.array([not row.get("failures", 0) for row in selected])
            ax.plot(x, np.where(valid, y, np.nan), linestyle=linestyle, marker=marker,
                    ms=5, linewidth=1.6, color=COLORS[method], clip_on=False,
                    markerfacecolor=COLORS[method] if field == "mse_ratio" else "white")
            lower_limits.extend(y[valid])
            if field == "mse_ratio":
                error = np.array([row.get("mse_ratio_mcse", np.nan) for row in selected], dtype=float)
                good = valid & np.isfinite(error) & (error >= 0)
                ax.errorbar(x[good], y[good], yerr=1.96*error[good], fmt="none",
                            color=COLORS[method], capsize=3, linewidth=1)
                lower_limits.extend(y[good] - 1.96*error[good])
            ax.scatter(x[~valid], np.full(np.sum(~valid), .035), marker="x", s=35,
                       color=COLORS[method], transform=ax.get_xaxis_transform(), zorder=4)
    ax.axhline(1, color="#777777", linestyle=":", linewidth=1)
    ax.set_xscale("symlog", linthresh=float(positive.min()/2) if positive.size else .1)
    ax.set_xlim(left=0)
    if len(np.unique(penalties)) <= 8:
        ticks = np.unique(penalties)
        ax.set_xticks(ticks, [f"{value:g}" for value in ticks])
    if lower_limits and min(lower_limits) > 0:
        ax.set_yscale("log")
    ax.set(xlabel="Dimensionless penalty", ylabel="MSE / PCA MSE")
    color = COLORS[methods[0]] if len(methods) == 1 else "#333333"
    handles = [Line2D([], [], color=color, linestyle=line, marker=marker,
                      markerfacecolor=color if field == "mse_ratio" else "white")
               for field, line, marker, label in styles]
    labels = [label for field, line, marker, label in styles]
    if len(methods) > 1:
        handles.extend(Line2D([], [], color=COLORS[method], linewidth=2) for method in methods)
        labels.extend(LABELS[method] for method in methods)
    title = LABELS[methods[0]] if len(methods) == 1 else "this simulation design"
    fig.suptitle(f"Penalty comparison · {title}", fontsize=14, fontweight="bold")
    _footer(fig, "Below 1 improves on PCA. Error bars: ±1.96 Monte Carlo SE. × Unavailable candidate.\nTheoretical curve: corollary's clean benchmark, averaged over the same draws.",
            handles, labels, columns=2 if len(methods) == 1 else 3)
    return _save(fig, output_dir, "penalty_grid")


def plot_simulation(summary_rows, output_dir):
    """Plot ratio-of-mean Monte Carlo risks against mean per-draw benchmark VSR.

    Rows follow ``simulation.run_simulation``: ``method``, ``mse_ratio``,
    ``mean_benchmark_vsr``, optionally ``mse_ratio_mcse`` and
    ``conditional_mse_ratio``. Different parameter settings remain distinct
    points. Missing/failed cells are omitted, never converted into zero risk.
    """
    rows = list(summary_rows)
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained")
    for ax, field, title in zip(axes, ("mse_ratio", "conditional_mse_ratio"),
                                 ("Monte Carlo coefficient MSE", "Mean conditional DGP risk")):
        _style(ax)
        count = 0
        for method in METHODS:
            selected = [r for r in rows if r.get("method", r.get("estimator")) == method]
            points = []
            for row in selected:
                x = float(row.get("mean_benchmark_vsr", row.get("benchmark_vsr", np.nan)))
                y = float(row.get(field, np.nan))
                if np.isfinite(x) and x > 0 and np.isfinite(y) and y >= 0:
                    points.append((x, y, row))
            if not points:
                continue
            count += len(points)
            x, y = np.array([(a, b) for a, b, _ in points]).T
            # 1.96 MCSE bars describe Monte Carlo precision, not inference CIs.
            errors = [r.get("mse_ratio_mcse", np.nan) for _, _, r in points]
            errors = np.array(errors, dtype=float)
            if field == "mse_ratio" and np.all(np.isfinite(errors)):
                ax.errorbar(x, y, yerr=1.96 * errors, fmt="o", ms=5,
                            capsize=2, color=COLORS[method], alpha=.85, label=LABELS[method])
            else:
                ax.scatter(x, y, s=35, color=COLORS[method], alpha=.85, label=LABELS[method])
        ax.axhline(1, color="#555555", linestyle="--", linewidth=1)
        ax.set(xscale="log", xlabel="Mean benchmark PCA VSR", ylabel="Risk / PCA risk", title=title)
        if not count:
            ax.text(.5, .5, "No finite positive VSR locations", transform=ax.transAxes, ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Simulation design → estimator comparison", fontsize=14, fontweight="bold")
    _footer(fig, "Ratios use mean risks. Error bars: ±1.96 Monte Carlo SE. VSR is a clean-benchmark coordinate.", handles, labels)
    return _save(fig, output_dir, "simulation_mse_vs_vsr")


def _penalty_curves(draw, prepared, penalties):
    rows = {}
    for method in METHODS:
        rows[method] = [benchmark_risk(estimator_from_prepared(prepared, method,
                            float(penalty) if method in REGULARIZED_METHODS else 0.0),
                            draw.beta, draw.sigma_eps) for penalty in penalties]
    return rows


def _plot_boundaries(draw, estimators, penalties, curves, output_dir):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    vsr = curves["pca"][0]["benchmark_vsr"]
    for method in METHODS:
        color = COLORS[method]
        ratios = [r["benchmark_mse_ratio"] for r in curves[method]]
        axes[0].plot(penalties, ratios, color=color, label=LABELS[method], linewidth=1.6)
        thresholds = np.array([r["benchmark_threshold"] for r in curves[method]])
        thresholds[~np.isfinite(thresholds)] = np.nan
        if np.any(thresholds > 0):
            axes[1].plot(penalties, thresholds, color=color, linewidth=1.6)
        if method in estimators and method in REGULARIZED_METHODS and estimators[method].penalty > 0:
            record = benchmark_risk(estimators[method], draw.beta, draw.sigma_eps)
            axes[0].scatter(estimators[method].penalty, record["benchmark_mse_ratio"],
                            color=color, s=42, edgecolor="white", zorder=4)
            if np.isfinite(record["benchmark_threshold"]) and record["benchmark_threshold"] > 0:
                axes[1].scatter(estimators[method].penalty, record["benchmark_threshold"],
                                color=color, s=42, edgecolor="white", zorder=4)
    axes[0].axhline(1, color="#555555", linestyle="--", linewidth=1)
    if np.isfinite(vsr) and vsr > 0:
        axes[1].axhline(vsr, color="#263746", linestyle="--", linewidth=1.3,
                        label=f"Draw benchmark VSR = {vsr:.3g}")
        axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        _style(ax)
        ax.set_xscale("log")
        ax.set_xlabel("Dimensionless penalty")
    axes[0].set(yscale="log", ylabel="Benchmark MSE / PCA MSE", title="Risk at this draw's benchmark VSR")
    axes[1].set(yscale="log", ylabel="PCA VSR required for improvement", title="Improve on PCA above each curve")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Corollary 2(a) · this design's retained geometry", fontsize=14, fontweight="bold")
    _footer(fig, "Clean isotropic-score benchmark; arbitrary overlap. Dots mark positive configured penalties; zero equals PCA.\nFirst-stage ridge has no improvement region.", handles, labels)
    return _save(fig, output_dir, "corollary2_boundaries")


def _plot_total_phase(draw, estimators, penalties, curves, output_dir):
    """One exact general-overlap benchmark phase map per regularized rule."""
    from matplotlib.colors import TwoSlopeNorm
    plt = _pyplot()
    vsr = curves["pca"][0]["benchmark_vsr"]
    thresholds = [r["benchmark_threshold"] for method in REGULARIZED_METHODS for r in curves[method]]
    low, high = _positive_range([vsr, *thresholds])
    vertical = np.geomspace(low, high, 220)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey=True, layout="constrained")
    mesh = None
    for ax, method in zip(axes.flat, REGULARIZED_METHODS):
        a = np.array([r["benchmark_bias_fraction"] for r in curves[method]])
        b = np.array([r["benchmark_variance_ratio"] for r in curves[method]])
        ratio = a[None, :] / vertical[:, None] + b[None, :]
        mesh = ax.pcolormesh(penalties, vertical, np.log10(np.maximum(ratio, 1e-12)),
                             cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
                             shading="auto", rasterized=True)
        if np.nanmin(ratio) < 1 < np.nanmax(ratio):
            ax.contour(penalties, vertical, ratio, levels=[1], colors="#263746", linewidths=1.1)
        rule = estimators.get(method)
        if rule is not None and rule.penalty > 0 and np.isfinite(vsr) and vsr > 0:
            ax.scatter([rule.penalty], [vsr], marker="*", s=160, facecolor="#FFD260",
                       edgecolor="#263746", linewidth=.9, zorder=5)
        elif rule is not None and rule.penalty == 0:
            ax.text(.04, .95, "Configured penalty = 0 (PCA)", transform=ax.transAxes,
                    va="top", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
        ax.set(xscale="log", yscale="log", title=LABELS[method])
    for ax in axes[-1]:
        ax.set_xlabel("Dimensionless penalty")
    for ax in axes[:, 0]:
        ax.set_ylabel("Benchmark PCA VSR")
    colorbar = fig.colorbar(mesh, ax=axes, shrink=.8, ticks=[-2, -1, 0, 1, 2])
    colorbar.ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    colorbar.set_label("Benchmark MSE / PCA MSE")
    fig.suptitle("Total-risk phase maps · arbitrary overlap", fontsize=14, fontweight="bold")
    fig.supxlabel("Blue improves on PCA; black curve is equal risk. ★ This draw's benchmark VSR and configured penalty.\nGeometry and target direction held fixed; VSR varies outcome-noise scale. These are benchmark risks.", fontsize=9)
    return _save(fig, output_dir, "total_risk_phase")


def _plot_directional(draw, prepared, output_dir):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    plt = _pyplot()
    coordinates = directional_coordinates(prepared, draw.beta, draw.sigma_eps)
    shown = coordinates[:6]
    exact = coordinates[0]["exact"]
    columns = min(3, len(shown))
    rows = (len(shown) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.5 * rows),
                             squeeze=False, layout="constrained")
    cmap = ListedColormap(["#DCE5EB", "#B4DFD9", "#F5D4A4", "#D5C8E4"])
    for ax, point in zip(axes.flat, shown):
        x = np.linspace(.015, 1, 250)
        low, high = _positive_range([point["r"]], default=(1e-3, 1e2))
        r = np.geomspace(low, high, 220)
        first = (1-x) / (1+x)
        second = 2 / (x * (1+point["w_ratio"])) - 1
        factors = np.stack([np.ones_like(x), x, x * point["w_ratio"]])
        risks = (1 - factors[:, None, :])**2 + factors[:, None, :]**2 * r[None, :, None]
        minima = risks.min(axis=0)
        ties = np.isclose(risks, minima[None, :, :], rtol=1e-10, atol=1e-12).sum(axis=0) > 1
        winners = np.where(ties, 3, risks.argmin(axis=0))
        ax.pcolormesh(x, r, winners, cmap=cmap, vmin=-.5, vmax=3.5, shading="auto", rasterized=True)
        ax.plot(x, np.where(first > 0, first, np.nan), color="#42505A", linewidth=1)
        if point["w_ratio"] < 1 - 1e-12:
            ax.plot(x, np.where(second > 0, second, np.nan), color="#42505A", linewidth=1)
        if np.isfinite(point["r"]) and point["r"] > 0:
            ax.scatter(point["x_ratio"], point["r"], marker="*", s=150,
                       color="#AF303C", edgecolor="white", zorder=5, clip_on=False)
        else:
            ax.text(.5, .9, "Zero signal/noise: no log-scale location", transform=ax.transAxes,
                    ha="center", fontsize=8)
        ax.set(yscale="log", xlim=(.015, 1), ylim=(low, high), xlabel=r"Covariate ratio $\sigma_j/\sigma_1$",
               ylabel=r"Directional variance / signal $r_j$",
               title=f"Direction {point['direction']} · instrument ratio {point['w_ratio']:.3g}")
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    title = "Corollary 2(b) · diagonal-overlap benchmark" if exact else "Corollary 2(b) · matched-direction surrogate"
    fig.suptitle(title, fontsize=14, fontweight="bold")
    note = ("★ Actual retained geometry in the clean benchmark; boundaries and coincident factors give ties."
            if exact else "Overlap is not diagonal: ★ pairs sorted canonical correlations with spectral axes.\nThese surrogate locations are not the DGP's directional risk. Use total-risk maps for its exact benchmark comparison.")
    if len(coordinates) > len(shown):
        note += f" Showing the first {len(shown)} of {len(coordinates)} directions."
    _footer(fig, note, [Patch(facecolor=c) for c in cmap.colors], ["PCA", "Whiten", "CCA", "Tie"])
    return _save(fig, output_dir, "directional_phase")


def plot_design(draw, estimators, output_dir, penalty_grid=None):
    """Save Corollary 2 boundaries, general-overlap phases, and directional map.

    The default penalty grid is 1e-4 to 10 and expands to include configured
    positive penalties. These figures hold the observed geometry and retained
    target fixed. They do not claim that the noisy endogenous DGP satisfies
    the clean benchmark. With zero retained target, VSR figures are undefined.
    """
    if not estimators:
        raise ValueError("provide at least one estimator")
    prepared = next(iter(estimators.values())).prepared
    if np.linalg.norm(prepared.vx.T @ draw.beta) == 0:
        raise ValueError("VSR and phase maps require a nonzero retained target")
    if draw.sigma_eps <= 0:
        raise ValueError("MSE/PCA and log-scale VSR plots require positive sigma_eps")
    if penalty_grid is None:
        configured = [rule.penalty for rule in estimators.values() if rule.penalty > 0]
        lower = min([1e-4, *(v / 2 for v in configured)])
        upper = max([10.0, *(v * 2 for v in configured)])
        penalty_grid = np.geomspace(lower, upper, 100)
    penalties = np.asarray(penalty_grid, dtype=float)
    if penalties.ndim != 1 or penalties.size < 2 or np.any(~np.isfinite(penalties)) or np.any(penalties <= 0) or np.any(np.diff(penalties) <= 0):
        raise ValueError("figure penalties must be positive, finite, strictly increasing, with at least two values")
    curves = _penalty_curves(draw, prepared, penalties)
    paths = [*_plot_boundaries(draw, estimators, penalties, curves, output_dir),
            *_plot_total_phase(draw, estimators, penalties, curves, output_dir),
            *_plot_directional(draw, prepared, output_dir)]
    records = [{"method": method, "penalty_axis": float(penalty), **row}
               for method in METHODS for penalty, row in zip(penalties, curves[method])]
    coords = directional_coordinates(prepared, draw.beta, draw.sigma_eps)
    for filename, rows in (("corollary2_curve_data.csv", records),
                           ("directional_coordinates.csv", coords)):
        path = Path(output_dir) / filename
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return paths
