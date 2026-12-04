#!/usr/bin/env python3
"""Extra measurement-noise cells. Does not touch simulation_results.csv.

sigma_eps_w in {0.5, 1.0}, with sigma_eps_x set equal to it.
Everything else matches the finished 300-cell grid.
"""

from itertools import product
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import pandas as pd

from simulation import (
    _init_worker,
    load_block,
    process_embeddings,
    project_home,
    run_cell,
)

POST = "demean_rescale"
EXTRA_SIGMA_W = [0.5, 1.0]
PENALTY_GRID = [0.0, 1e-3, 1e-2, 0.1, 0.5, 1.0, 5.0]
DEFAULT_CANDIDATES = list(PENALTY_GRID)
N_PILOT = 15
N_REPS = 40
SEED = 42
N_WORKERS = 4
MAX_TASKS_PER_CHILD = 1
# Continue cell ids after the finished 0..299 run.
FIRST_CELL_ID = 300

OUT = project_home / "data" / "simulation_run" / "simulation_results_sigma_w_high.csv"
SUMMARY_OUT = project_home / "data" / "simulation_run" / "simulation_summary_sigma_w_high.csv"


def main():
    print("loading embeddings...", flush=True)
    X_full = process_embeddings(
        load_block(project_home / "data/embeddings/text_embeddings.parquet", "text_"),
        POST,
    )
    W_full = process_embeddings(
        load_block(project_home / "data/embeddings/image_embeddings.parquet", "image_"),
        POST,
    )

    grid = dict(
        k=[10],
        l=[15],
        sigma_eps_y=[0.5, 1.0, 2.0, 5.0, 10.0],
        sigma_eps_w=EXTRA_SIGMA_W,
        endogeneity=[0.0, 0.25, 0.5, 0.8],
        shared_error_rho=[-0.5, 0.0, 0.5],
    )
    cells = []
    for vals in product(*grid.values()):
        cell = dict(zip(grid.keys(), vals))
        cell["sigma_eps_x"] = cell["sigma_eps_w"]
        cells.append(cell)

    print(
        f"{len(cells)} extra cells | sigma_w={EXTRA_SIGMA_W} | "
        f"pilot={N_PILOT} reps={N_REPS} workers={N_WORKERS}",
        flush=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()

    wrote_header = False
    done = 0
    state = {"next": 0}

    def submit_one(pool, pending):
        i = state["next"]
        if i >= len(cells):
            return
        state["next"] = i + 1
        pending.add(pool.submit(
            run_cell, FIRST_CELL_ID + i, cells[i], X_full, W_full, POST,
            PENALTY_GRID, DEFAULT_CANDIDATES, N_PILOT, N_REPS, SEED,
        ))

    print(f"starting {N_WORKERS} workers, recycling after each cell...", flush=True)
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_init_worker,
        max_tasks_per_child=MAX_TASKS_PER_CHILD,
    ) as pool:
        pending = set()
        for _ in range(N_WORKERS):
            submit_one(pool, pending)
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
                submit_one(pool, pending)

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


if __name__ == "__main__":
    main()
