# CCR replication package

## Interactive notebook

Open [walkthrough.ipynb](walkthrough.ipynb) in VS Code or Jupyter and select a
Python kernel with `requirements.txt` installed. **Run All** starts with a small
demo; edit the inputs/parameters cell to use your embeddings. It runs one setting
and displays an MSE table and estimator comparison figure, saved with the CSVs in
`results/`. Optional phase diagrams are available in the final cell. Use
`run_simulations.py` for parameter sweeps and pilot tuning; checks stay outside the notebook.

For JupyterLab, after creating the environment below:

```bash
.venv/bin/python -m pip install jupyterlab
.venv/bin/python -m jupyter lab walkthrough.ipynb
```

## Run

Run `run_simulations.py` from this folder. It calls `run_simulation()` in
`simulation.py` for each parameter setting; the notebook uses the same function.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_simulations.py --x X.npy --w W.npy --design 1 --k 2 --l 4 \
  --sigma-eps 1 5 --delta 0 .85 --endogeneity .4 --v-x .02 --v-w .02 \
  --replications 20 --workers auto --output results/example
```

Supply paired numeric rows as `.npy`, `.csv`, or `.tsv`, without headers/index.
The driver runs all parameter combinations. Twenty replications check the setup;
use 500 or more for final comparisons and inspect Monte Carlo uncertainty.
Choose a new output directory for each run. `--help` lists options.

Evaluation replications run in parallel with `--workers auto` (up to four worker
threads), `--workers 4`, or `run_simulation(..., workers=4)`. Set `WORKERS` in the
notebook; use `1` for serial execution. Workers share the calibrated geometry;
numerical libraries supported by `threadpoolctl` are limited to one thread.
Seeds and result ordering are independent
of worker count. Grid cells and pilot tuning run sequentially. Larger worker counts
need more memory for noisy draws; small runs may see little speedup. The Python
function defaults to `workers=1`; the driver and notebook default to `auto`.

## Two embedding designs

Supply the **original embedding matrices** `X,W`; no SVD preprocessing is required.
`build_dgp` internally keeps the top `k` singular components of `X` and top `l`
of `W`, producing clean matrices `X0,W0` with the same dimensions as the inputs.
"Uncentered" means it does not subtract column means before computing the SVD.
Both designs preserve these approximations' clean spectra and canonical alignment
in every replication; input arrays are not modified. Discarded components are
excluded from the clean design. Added measurement error can change observed spectra.

| Design | Clean matrices and disturbance |
|---|---|
| `design=1` / `--design 1` (default) | Rotate X's residual scores outside W's span; keep W fixed. Shared rotating errors give endogeneity, while `E[epsilon | W]=0` under the actual sampling law. Default `endogeneity=.4`. |
| `design=2` / `--design 2` | Keep X0 and W0 fixed. Independent mean-zero errors give `E[epsilon | X,W]=0`, hence valid instrument moments. Requires `endogeneity=0` (the default for this design). |

For design 2, change the command above to `--design 2 --endogeneity 0`.
In Python: `build_dgp(X, W, design=1, k=2, l=4)` or `design=2`.
Design 1 preserves `X.T @ X`, `X.T @ W`, rank, and `||X @ beta||` by rotating
only the residual component. Its rows are dependent; it is not the paper's
i.i.d. Gaussian experiment. Design 2 additionally fixes the realized X rows,
so comparing the designs changes both endogeneity and residual resampling.

Each draw uses `Y = X_clean @ beta + epsilon`, `Z_X = X_clean + H_X`, and
`Z_W = W_clean + H_W`. Independent instrument measurement error also gives
`E[epsilon | Z_W]=0`. Both designs require full-rank retained alignment for
instrument relevance; design 1 also needs some X variation unexplained by W.

## Design controls

- `sigma_eps`: `mean_i Var(epsilon_i | W) = sigma_eps**2` in both embedding designs.
- `delta`: heteroskedasticity in `[0,1)`, at that fixed average variance.
- `endogeneity`: shared-error loading in `[-1,1]`; nonzero in design 1, zero in design 2.
- `v_x, v_w`: added measurement-error variances per coordinate.
- `k, l`: clean signal and estimator ranks, with `k <= l`; inputs must support them.
- `--beta beta.npy`: target p-vector in original X units, never projected.
  Alternatively, `--theta .1 .2` specifies top-k loading coordinates.
  The default target has `mean((X_clean @ beta)**2)=1` in every draw.
  Explicit beta components outside clean X's row space are unidentifiable.

The disturbance is `epsilon_i = sigma_eps*s_i*(c*r_i + sqrt(1-c*c)*e_i)`,
where `c=endogeneity` and `e_i` are independent standard normals. In design 1,
`r` rotates with X's standardized residual signal (or a residual X direction
if that signal vanishes). Define:

```text
h_i = 1 + delta*cos(sqrt(2*n)*U_W[i,l-1])
a_i = n/(n-l) * (1 - sum(U_W[i,:]**2))  # Var(r_i | W), design 1
s_i**2 = h_i / mean(h * (c*c*a + 1-c*c))
```

Design 2 uses `s_i**2 = h_i/mean(h)`. Design 1 generally has nonzero
`E[epsilon | X,W]`; its conditional innovation variance, shared variance, and
marginal variance are reported separately.

Changing `rho` requires changing the embedding geometry. The optional
`--mode gaussian --rho .2 .8` experiment redraws Gaussian clean factors and
uses the paper's population noise normalization; omit `--design` there.
`--mode fixed` is a compatibility alias for embedding design 2.

## Where to work

| File | Main function / purpose |
|---|---|
| `run_simulations.py` | Terminal entry point: loads inputs, runs parameter sweeps, and produces figures. |
| `dgp.py` | `build_dgp(...)`; `dgp.sample(rng)` generates one draw. |
| `estimators.py` | `build_estimators(Z_X,Z_W,k,l,penalties)`; `rules[name].fit(y)` returns beta. |
| `regularization.py` | `select_regularization(...)` chooses penalties on pilot draws. |
| `simulation.py` | Reusable engine: `run_simulation(dgp,...)` evaluates one setting and saves results. |
| `diagnostics.py` | `diagnose_draw(draw,rules)` computes risk, VSR, and boundaries. |
| `figures.py` | `plot_mse_comparison(...)` compares one run; `plot_design(...)` and `plot_simulation(...)` map risks and VSR. |

`__init__.py` enables Python imports; `requirements.txt` lists dependencies.

## Estimators and penalties

All return coefficients in original X units.

| Name | Operation |
|---|---|
| `pca` | PCA truncation followed by 2SLS. |
| `whiten` | Equalize retained X singular values at their maximum. |
| `cca` | Also reweight instruments by inverse singular strength. |
| `first_stage_ridge` | Ridge first-stage coefficients, then OLS. |
| `covariate_filter` | Shrink PCA coefficients by covariate strength. |
| `alignment_ridge` | Ridge canonical alignment. |
| `projected_design_ridge` | Ridge projected X scores. |

The first three have no penalty. The others use dimensionless **0.1**, as in
the paper; zero recovers PCA. Change `--penalty` or pass, for example,
`penalties={"alignment_ridge": .01}`.
The notebook's `PENALTIES` dictionary lets you set a different value for each
regularized estimator; those values stay fixed across evaluation replications.
To compare several values of one estimator, set, for example,
`PENALTY_GRIDS = {"alignment_ridge": [0, .001, .01, .1, 1]}` in the notebook.
Its optional grid section overlays simulated MSE/PCA (solid) and theoretical
clean-benchmark MSE/PCA (dashed) against the penalty in one plot, using the same
draws. Monte Carlo error bars and an equal-risk line at one are shown.
CSV data and PNG/PDF figures are saved together.

Optional `--pilot 100 --penalty-grid 0 .001 .01 .1 1` selects penalties using
**known-target MSE on independent pilot draws**, then freezes them. This is
simulation-oracle tuning, not a rule for unknown real-world beta. First-stage
ridge cannot improve on PCA in the clean benchmark.

## Outputs

Each cell saves draw/summary CSVs, PNG/PDF figures, configuration with seeds,
source hashes, input/clean ranks and discarded embedding energy, and
`geometry.npz` containing the baseline clean design, target, and arrays defining
the randomization and noise law. Per-draw diagnostics use realized conditional moments.

MSE is `mean(||beta_hat-beta||²)`, without division by p. `mse_ratio` compares mean
losses with PCA; below one is better. Monte Carlo uncertainty and failures are
reported; incomplete results have explicitly labeled successful-subset statistics.

Corollary figures mark the first successful draw's VSR and penalty in the
**clean benchmark**, separate from actual DGP risk. Directional locations are
labeled **surrogate** when the required spectral alignment is absent. Zero target
or noise has no log-scale VSR location.
