#!/usr/bin/env python3
"""Monte Carlo simulation of Meza & Singh (2025) estimators on embeddings.

Factorial DGP grid. Every cell evaluates PENALTY_GRID and one
DGP-specific default penalty chosen on pilot draws. Cells run in parallel.
"""

from pathlib import Path
from itertools import product
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
import sys

# Two BLAS threads per process: 4 workers use 8 of 10 cores.
BLAS_THREADS = "2"
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = BLAS_THREADS

import numpy as np
import pandas as pd

project_home = Path(__file__).resolve().parent.parent
sys.path.append(str(project_home / "code"))

# Line-buffer even when stdout is not a TTY (nohup, tee, some IDE terminals).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from dgp import DGP, process_embeddings, load_block, truncate
from estimators import (
    ESTIMATORS,
    make_matrices,
    REGULARIZED_ESTIMATOR_NAMES,
    pca as pca_est,
)


def default_beta(X, k):
    """mean((X @ beta)^2) = 1."""
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:k].T @ (np.ones(k) * np.sqrt(len(X)) / np.linalg.norm(S[:k]))


def benchmark_risk(matrices, score_map, score_map_pca, beta, sigma_eps):
    """Clean-benchmark risk (Isaac Corollary 2a)."""
    theta = matrices.vx.T @ beta
    target_sq = float(theta @ theta)
    gain = score_map @ matrices.design
    bias_sq = float(np.sum(((gain - np.eye(matrices.k)) @ theta) ** 2))
    noise_mult = float(np.sum(score_map**2))
    pca_mult = float(np.sum(score_map_pca**2))
    variance = sigma_eps**2 * noise_mult
    mse = bias_sq + variance
    vsr = sigma_eps**2 * pca_mult / target_sq if target_sq > 0 else np.nan
    mse_ratio = mse / (sigma_eps**2 * pca_mult) if pca_mult > 0 else np.nan
    var_ratio = noise_mult / pca_mult if pca_mult > 0 else np.nan
    bias_frac = bias_sq / target_sq if target_sq > 0 else np.nan
    if target_sq == 0 or var_ratio >= 1.0 - 1e-12:
        threshold = np.nan
    else:
        threshold = bias_frac / (1.0 - var_ratio)
    return dict(
        benchmark_vsr=vsr,
        benchmark_mse=mse,
        benchmark_mse_ratio=mse_ratio,
        benchmark_bias_sq=bias_sq,
        benchmark_variance=variance,
        benchmark_threshold=threshold,
    )


def choose_default_penalties(dgp, rng, candidates, n_pilot):
    """DGP-specific default: minimize pilot coef-MSE (known beta; Isaac-style)."""
    scores = {name: {lam: [] for lam in candidates} for name in REGULARIZED_ESTIMATOR_NAMES}
    for _ in range(n_pilot):
        z_x, z_w, y, beta = dgp.sample(rng)
        mats = make_matrices(z_x, z_w, dgp.k, dgp.l)
        for name in REGULARIZED_ESTIMATOR_NAMES:
            for lam in candidates:
                out = ESTIMATORS[name](mats, y, lam)
                scores[name][lam].append(float(np.sum((out.beta_hat - beta) ** 2)))
    chosen = {}
    for name in REGULARIZED_ESTIMATOR_NAMES:
        chosen[name] = min(candidates, key=lambda lam: float(np.mean(scores[name][lam])))
    return chosen


_blas_limits = None


def _init_worker():
    """Line-buffered logs, and one BLAS thread even if the library already loaded."""
    global _blas_limits
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    import threadpoolctl
    _blas_limits = threadpoolctl.threadpool_limits(limits=int(BLAS_THREADS))
    _blas_limits.__enter__()


def run_cell(cell_id, cell, X_full, W_full, post, penalty_grid, default_candidates,
             n_pilot, n_reps, seed):
    """One DGP cell → list of result rows."""
    print(f"start cell {cell_id}: k={cell['k']} l={cell['l']} "
          f"sigma_eps_y={cell['sigma_eps_y']} sigma_eps_x={cell['sigma_eps_x']} "
          f"sigma_eps_w={cell['sigma_eps_w']} endogeneity={cell['endogeneity']} "
          f"shared_error_rho={cell['shared_error_rho']}", flush=True)
    k, l = cell["k"], cell["l"]
    X, W = truncate(X_full, k), truncate(W_full, l)
    beta0 = default_beta(X, k)

    dgp = DGP(
        x=X, w=W, beta=beta0, k=k, l=l,
        sigma_eps_y=cell["sigma_eps_y"],
        sigma_eps_x=cell["sigma_eps_x"],
        sigma_eps_w=cell["sigma_eps_w"],
        endogeneity=cell["endogeneity"],
        shared_error_rho=cell["shared_error_rho"],
    )

    pilot_rng = np.random.default_rng(seed + cell_id * 100_000 + 7_000_000)
    default_penalties = choose_default_penalties(
        dgp, pilot_rng, default_candidates, n_pilot
    )

    penalty_jobs = [
        ("grid", lam, {name: lam for name in REGULARIZED_ESTIMATOR_NAMES})
        for lam in penalty_grid
    ]
    penalty_jobs.append(("default", np.nan, default_penalties))

    rows = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed + cell_id * 100_000 + rep)
        z_x, z_w, y, beta = dgp.sample(rng)
        mats = make_matrices(z_x, z_w, k, l)
        A_pca = pca_est(mats, y, 0.0).score_map

        for penalty_mode, grid_penalty, pen_by_method in penalty_jobs:
            for name, fn in ESTIMATORS.items():
                if name in REGULARIZED_ESTIMATOR_NAMES:
                    pen = float(pen_by_method[name])
                else:
                    pen = 0.0
                try:
                    out = fn(mats, y, pen)
                    mse = float(np.sum((out.beta_hat - beta) ** 2))
                    bench = benchmark_risk(
                        mats, out.score_map, A_pca, beta, dgp.sigma_eps_y
                    )
                    status = "ok"
                except Exception as err:
                    mse = np.nan
                    bench = dict(
                        benchmark_vsr=np.nan,
                        benchmark_mse=np.nan,
                        benchmark_mse_ratio=np.nan,
                        benchmark_bias_sq=np.nan,
                        benchmark_variance=np.nan,
                        benchmark_threshold=np.nan,
                    )
                    status = type(err).__name__

                rows.append(dict(
                    cell_id=cell_id,
                    rep=rep,
                    method=name,
                    penalty_mode=penalty_mode,
                    penalty=pen,
                    grid_penalty=grid_penalty,
                    post_process=post,
                    k=k, l=l,
                    sigma_eps_y=dgp.sigma_eps_y,
                    sigma_eps_x=dgp.sigma_eps_x,
                    sigma_eps_w=dgp.sigma_eps_w,
                    endogeneity=dgp.endogeneity,
                    shared_error_rho=dgp.shared_error_rho,
                    snr_x=dgp.snr_x,
                    snr_w=dgp.snr_w,
                    B=dgp.B,
                    sigma_k=dgp.sigma_k,
                    sigma_l=dgp.sigma_l,
                    c_k=dgp.c_k,
                    mse=mse,
                    status=status,
                    **bench,
                ))
    return cell_id, cell, default_penalties, rows


if __name__ == "__main__":
    POST = "demean_rescale"
    print("loading embeddings...", flush=True)
    X_full = process_embeddings(
        load_block(project_home / "data/embeddings/text_embeddings.parquet", "text_"),
        POST,
    )
    W_full = process_embeddings(
        load_block(project_home / "data/embeddings/image_embeddings.parquet", "image_"),
        POST,
    )

    # Finished 300-cell grid. Uncomment this and comment the block below to revert.
    # GRID = dict(
    #     k=[10],
    #     l=[15],
    #     sigma_eps_y=[0.5, 1.0, 2.0, 5.0, 10.0],  # 5
    #     sigma_eps_w=[0.01, 0.02, 0.05, 0.1, 0.2],  # 5; sigma_eps_x is set equal to this
    #     endogeneity=[0.0, 0.25, 0.5, 0.8],       # 4
    #     shared_error_rho=[-0.5, 0.0, 0.5],       # 3
    # )
    # → 5*5*4*3 = 300 cells.
    GRID = dict(
        k=[10],
        l=[15],
        sigma_eps_y=[0.5, 1.0, 2.0, 5.0, 10.0],  # 5
        sigma_eps_w=[0.5, 1.0],                  # 2; sigma_eps_x is set equal to this
        endogeneity=[0.0, 0.25, 0.5, 0.8],       # 4
        shared_error_rho=[-0.5, 0.0, 0.5],       # 3
    )
    # → 5*2*4*3 = 120 cells. sigma_eps_x is not a separate factor.
    cells = []
    for vals in product(*GRID.values()):
        cell = dict(zip(GRID.keys(), vals))
        if cell["k"] > cell["l"]:
            continue
        cell["sigma_eps_x"] = cell["sigma_eps_w"]
        cells.append(cell)
    
    PENALTY_GRID = [0.0, 1e-3, 1e-2, 0.1, 0.5, 1.0, 5.0]
    DEFAULT_CANDIDATES = list(PENALTY_GRID)
    N_PILOT = 15
    N_REPS = 40
    SEED = 42
    N_WORKERS = 4
    # Fresh process per cell. A reused worker keeps numpy/BLAS arenas, so RSS
    # grows across the hundreds of cells this process would otherwise run.
    MAX_TASKS_PER_CHILD = 1
    # Finished run. Uncomment these with the 300-cell grid above to revert.
    # OUT = project_home / "data" / "simulation_run" / "simulation_results.csv"
    # SUMMARY_OUT = project_home / "data" / "simulation_run" / "simulation_summary.csv"
    OUT = project_home / "data" / "simulation_run" / "simulation_results_sigma_w_high.csv"
    SUMMARY_OUT = project_home / "data" / "simulation_run" / "simulation_summary_sigma_w_high.csv"

    print(
        f"{len(cells)} DGP cells × ({len(PENALTY_GRID)} grid + 1 default) "
        f"× {N_REPS} reps × {len(ESTIMATORS)} methods  |  "
        f"pilot={N_PILOT} workers={N_WORKERS} blas_threads={BLAS_THREADS}",
        flush=True,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    wrote_header = False
    done = 0

    print(
        f"starting {N_WORKERS} workers, recycling after each cell...",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_init_worker,
        max_tasks_per_child=MAX_TASKS_PER_CHILD,
    ) as pool:
        # Only keep one cell per worker queued. Submitting all 576 up front
        # pickles X_full and W_full into every pending task.
        pending = set()
        next_id = 0

        def submit_one():
            global next_id
            if next_id >= len(cells):
                return
            pending.add(pool.submit(
                run_cell, next_id, cells[next_id], X_full, W_full, POST,
                PENALTY_GRID, DEFAULT_CANDIDATES, N_PILOT, N_REPS, SEED,
            ))
            next_id += 1

        for _ in range(N_WORKERS):
            submit_one()

        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                cell_id, cell, default_penalties, rows = fut.result()
                done += 1
                print(
                    f"[{done}/{len(cells)}] cell {cell_id}: {cell}\n"
                    f"  default penalties: {default_penalties}",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(
                    OUT, mode="a", header=not wrote_header, index=False
                )
                wrote_header = True
                submit_one()

    print("wrote", OUT, flush=True)

    df = pd.read_csv(OUT)
    ok = df.query("status == 'ok'")
    group_cols = [
        "cell_id", "method", "penalty_mode", "penalty", "grid_penalty",
        "post_process", "k", "l",
        "sigma_eps_y", "sigma_eps_x", "sigma_eps_w",
        "endogeneity", "shared_error_rho",
    ]
    summary = (
        ok.groupby(group_cols, as_index=False, dropna=False)
        .agg(
            mean_mse=("mse", "mean"),
            mean_benchmark_vsr=("benchmark_vsr", "mean"),
            mean_benchmark_mse_ratio=("benchmark_mse_ratio", "mean"),
            n=("mse", "count"),
        )
    )
    # PCA is stored at penalty 0; other methods are stored at their own penalty.
    # Default rows use a missing grid_penalty, which does not match under merge.
    summary["_grid_key"] = summary["grid_penalty"].map(
        lambda value: "default" if pd.isna(value) else f"{value:.12g}"
    )
    pca_key = [c for c in group_cols if c not in {"method", "penalty", "grid_penalty"}]
    pca_key.append("_grid_key")
    pca_mse = summary.loc[summary["method"] == "pca", pca_key + ["mean_mse"]].rename(
        columns={"mean_mse": "pca_mse"}
    )
    summary = summary.merge(pca_mse, on=pca_key, how="left").drop(columns="_grid_key")
    summary["mse_ratio"] = summary["mean_mse"] / summary["pca_mse"]
    summary["mse"] = summary["mean_mse"]
    summary["benchmark_mse_ratio"] = summary["mean_benchmark_mse_ratio"]
    summary.to_csv(SUMMARY_OUT, index=False)
    print("wrote", SUMMARY_OUT, flush=True)