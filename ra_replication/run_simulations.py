"""Command-line entry point for embedding designs and Gaussian simulation sweeps.

Calls simulation.run_simulation for each parameter setting.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ra_replication.dgp import build_dgp
from ra_replication.estimators import REGULARIZED_METHODS
from ra_replication.figures import plot_design, plot_simulation
from ra_replication.regularization import select_regularization
from ra_replication.simulation import resolve_workers, run_simulation


def load_matrix(path):
    """Read numeric .npy, .csv, or .tsv; text inputs have no header/index column."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError("use .npy, .csv, or .tsv for matrix/vector inputs")
    return np.loadtxt(path, delimiter="\t" if path.suffix.lower() == ".tsv" else ",", ndmin=2)


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", help="paired covariate embeddings (.npy/.csv/.tsv)")
    parser.add_argument("--w", help="paired instrument embeddings (.npy/.csv/.tsv)")
    parser.add_argument("--mode", choices=["embedding", "fixed", "gaussian"], help="default: embedding with inputs, gaussian without; fixed is an alias for design 2")
    parser.add_argument("--design", type=int, choices=[1, 2], help="embedding design: 1 endogenous rotations (default), 2 fixed exogenous rows")
    parser.add_argument("--n", type=int, help="Gaussian sample size; embedding designs use the supplied row count")
    parser.add_argument("--k", type=int, default=2, help="clean covariate rank and estimator truncation rank")
    parser.add_argument("--l", type=int, default=4, help="clean instrument rank and estimator truncation rank")
    parser.add_argument("--rho", type=float, nargs="+", help="Gaussian-mode population correlations; fixed embeddings determine their own overlap")
    parser.add_argument("--embedding-overlap", action="store_true", help="preserve embedding overlap (the default when --rho is omitted)")
    parser.add_argument("--sigma-eps", type=float, nargs="+", default=[1.0])
    parser.add_argument("--delta", type=float, nargs="+", default=[0.0])
    parser.add_argument("--v-x", type=float, nargs="+", default=[0.02])
    parser.add_argument("--v-w", type=float, nargs="+", default=[0.02])
    parser.add_argument("--endogeneity", type=float, help="shared-error loading: design 1 defaults to .4; design 2 requires 0; Gaussian default .4")
    parser.add_argument("--geometry", choices=["mixed", "paired", "diagonal"], default="mixed")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--theta", type=float, nargs="+", help="target coefficients in the k retained loading directions")
    target.add_argument("--beta", help="file containing the target p-vector in original covariate units")
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--workers", default="auto", help="parallel evaluation workers: auto (up to 4) or a positive integer; 1 is serial")
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--pilot", type=int, default=0, help="independent oracle-tuning draws; 0 uses fixed penalties")
    parser.add_argument("--penalty-grid", type=float, nargs="+", default=[0., 0.01, 0.1, 1.])
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    if args.replications < 1 or args.pilot < 0 or args.seed < 0:
        parser.error("replications must be positive; pilot and seed must be nonnegative")
    try:
        worker_count = resolve_workers(args.workers, args.replications)
    except ValueError as error:
        parser.error(str(error))
    if bool(args.x) != bool(args.w) or (args.embedding_overlap and not args.x):
        parser.error("supply both --x and --w; --embedding-overlap requires them")
    args.mode = args.mode or ("embedding" if args.x else "gaussian")
    if args.mode in {"embedding", "fixed"}:
        if not args.x:
            parser.error("embedding designs require --x and --w")
        if args.rho is not None:
            parser.error("embeddings determine clean alignment; omit --rho or choose --mode gaussian")
        if args.mode == "fixed":
            if args.design not in (None, 2):
                parser.error("--mode fixed is an alias for --design 2")
            args.design = 2
        if args.design is None:
            args.design = 2 if args.endogeneity == 0 else 1
        if args.endogeneity is None:
            args.endogeneity = .4 if args.design == 1 else 0.
        if args.design == 1 and args.endogeneity == 0:
            parser.error("design 1 requires nonzero endogeneity; choose --design 2")
        if args.design == 2 and args.endogeneity != 0:
            parser.error("design 2 requires --endogeneity 0")
    else:
        if args.design is not None:
            parser.error("--design selects an embedding experiment; omit it in Gaussian mode")
        if args.endogeneity is None:
            args.endogeneity = .4
    if args.embedding_overlap and args.rho is not None:
        parser.error("choose --rho or --embedding-overlap, not both")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output directory is nonempty; choose a new directory for each experiment")
    X, W = load_matrix(args.x), load_matrix(args.w)
    if args.mode in {"embedding", "fixed"} and args.n is not None and args.n != len(X):
        parser.error("embedding designs retain the supplied row count; --n must match it")
    beta = None if args.beta is None else load_matrix(args.beta).ravel()
    rho_values = args.rho if args.rho is not None else ([None] if X is not None else [0.5])
    cells = list(itertools.product(rho_values, args.sigma_eps, args.delta, args.v_x, args.v_w))
    args.output.mkdir(parents=True, exist_ok=True)
    all_summary = []
    manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest["random_streams"] = "Shared seed across cells; pilot [seed,replication,0], evaluation [seed,replication,1]."
    (args.output / "sweep.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Evaluation uses {worker_count} worker(s); supported numerical libraries are limited to one thread.", flush=True)
    for index, (rho, sigma_eps, delta, v_x, v_w) in enumerate(cells):
        alignment = "preserved from embeddings" if args.mode in {"embedding", "fixed"} else str(rho)
        print(f"Cell {index+1}/{len(cells)}: design={args.design or 'gaussian'}, rho={alignment}, sigma_eps={sigma_eps}, delta={delta}, endogeneity={args.endogeneity}, v_x={v_x}, v_w={v_w}", flush=True)
        dgp = build_dgp(X, W, n=args.n if args.n is not None else (120 if X is None else None),
                        k=args.k, l=args.l, rho=rho, sigma_eps=sigma_eps, delta=delta,
                        v_x=v_x, v_w=v_w, endogeneity=args.endogeneity,
                        mode=args.mode, design=args.design, geometry=args.geometry, beta=beta, theta=args.theta)
        penalties = {name: args.penalty for name in REGULARIZED_METHODS}
        tuning = None
        if args.pilot:
            pilot = (dgp.sample(np.random.default_rng(np.random.SeedSequence([args.seed, r, 0])))
                     for r in range(args.pilot))
            tuning = select_regularization(pilot, dgp.k, dgp.l, grid=args.penalty_grid)
            penalties = tuning.penalties
        output = args.output / f"cell_{index:03d}"
        result = run_simulation(dgp, args.replications, args.seed, penalties,
                                output_dir=output, workers=args.workers)
        if tuning is not None:
            write_csv(output / "pilot_scores.csv", tuning.scores)
        plot_simulation(result.summary, output)
        if result.representative_draw is not None and np.linalg.norm(dgp.beta) > 0 and dgp.sigma_eps > 0:
            plot_design(result.representative_draw, result.representative_estimators, output)
        else:
            print("Phase figures omitted: they require a successful draw, positive noise, and nonzero target.", flush=True)
        for row in result.summary:
            all_summary.append({"cell": index, "mode": dgp.config["mode"], "design": args.design,
                                "rho": rho, "sigma_eps": sigma_eps,
                                "delta": delta, "endogeneity": dgp.endogeneity,
                                "v_x": v_x, "v_w": v_w, **row})
        write_csv(args.output / "summary.csv", all_summary)
    plot_simulation(all_summary, args.output)
    print(f"Saved results and figures to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
