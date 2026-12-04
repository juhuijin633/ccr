from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from dgp import DGP, process_embeddings, load_block, truncate
from estimators import (
    ESTIMATORS,
    make_matrices,
    REGULARIZED_ESTIMATOR_NAMES,
    pca as pca_est,
)

project_home = Path(__file__).resolve().parent.parent

# ---- load & process embeddings (text = X, image = W) ----
POST = "demean_rescale"
X_full = process_embeddings(
    load_block(project_home / "data/embeddings/text_embeddings.parquet", "text_"),
    POST,
)
W_full = process_embeddings(
    load_block(project_home / "data/embeddings/image_embeddings.parquet", "image_"),
    POST,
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


# ---- grid ----
GRID = dict(
    k=[10],
    l=[15],
    sigma_eps_y=[1.0, 5.0],
    sigma_eps_x=[0.02, 0.1],
    sigma_eps_w=[0.02, 0.1],
    endogeneity=[0.0, 0.4],
    shared_error_rho=[0.0, 0.9],
    penalty=[0.0, 0.1],  # only used by regularized estimators
)
N_REPS = 50
SEED = 42
OUT = project_home / "data" / "simulation_run" / "sweep_results.csv"

cells = [dict(zip(GRID.keys(), vals)) for vals in product(*GRID.values())]
print(f"{len(cells)} cells × {N_REPS} reps × {len(ESTIMATORS)} methods")

# ---- run ----
rows = []
for cell_id, cell in enumerate(cells):
    print(f"cell {cell_id + 1}/{len(cells)}: {cell}", flush=True)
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

    for rep in range(N_REPS):
        rng = np.random.default_rng(SEED + cell_id * 100_000 + rep)
        z_x, z_w, y, beta = dgp.sample(rng)
        mats = make_matrices(z_x, z_w, k, l)
        A_pca = pca_est(mats, y, 0.0).score_map

        for name, fn in ESTIMATORS.items():
            pen = cell["penalty"] if name in REGULARIZED_ESTIMATOR_NAMES else 0.0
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
                penalty=pen,
                post_process=POST,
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

# ---- save ----
OUT.parent.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print("wrote", OUT, f"({len(df)} rows)")

ok = df.query("status == 'ok'")
summary = (
    ok.groupby(["cell_id", "method"], as_index=False)
    .agg(
        mean_mse=("mse", "mean"),
        mean_benchmark_vsr=("benchmark_vsr", "mean"),
        mean_benchmark_mse_ratio=("benchmark_mse_ratio", "mean"),
        n=("mse", "count"),
    )
)
# mse / pca within cell
pca_mse = summary.loc[summary["method"] == "pca", ["cell_id", "mean_mse"]].rename(
    columns={"mean_mse": "pca_mse"}
)
summary = summary.merge(pca_mse, on="cell_id", how="left")
summary["mse_ratio"] = summary["mean_mse"] / summary["pca_mse"]
summary_path = OUT.with_name("simulation_results.csv")
summary.to_csv(summary_path, index=False)
print("wrote", summary_path)