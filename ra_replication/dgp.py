"""Two embedding designs with valid instruments and preserved clean geometry.

Design 1 rotates residual X scores and shares them with the disturbance.
Design 2 uses fixed clean rows and exogenous disturbances. Both preserve the
retained spectra and alignment. Gaussian mode retains the Appendix E experiment.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _number(value, name, lower=0, upper=np.inf, upper_open=False):
    value = float(value)
    if not np.isfinite(value) or value < lower or (value >= upper if upper_open else value > upper):
        raise ValueError(f"{name} must be finite and in [{lower}, {upper}{')' if upper_open else ']'}")
    return value


def _integer(value, name, minimum=1):
    try:
        valid = not isinstance(value, (bool, np.bool_)) and np.isfinite(value) and int(value) == value and value >= minimum
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _orthogonal(rng, rows, cols):
    basis, triangular = np.linalg.qr(rng.normal(size=(rows, cols)), mode="reduced")
    signs = np.sign(np.diag(triangular))
    signs[signs == 0] = 1
    return basis * signs


def _spectrum(rank):
    values = np.geomspace(1.0, 0.25, rank)
    return rank * values / values.sum()


def _embedding_svd(value, rank, center, name):
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite two-dimensional matrix")
    if rank > min(value.shape):
        raise ValueError(f"{name} cannot support the requested retained rank")
    matrix = value - value.mean(axis=0) if center else value.copy()
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    if s[rank - 1] <= np.finfo(float).eps * max(matrix.shape) * s[0]:
        raise ValueError(f"{name} has insufficient numerical rank after centering")
    return u[:, :rank], s[:rank] / np.sqrt(len(matrix)), vt[:rank].T


def _disturbance_moments(instrument_score, endogenous_score, sigma_eps, delta, endogeneity):
    """Paper disturbance law conditional on the clean Gaussian factor scores.

    The denominator normalizes the reference population, not a frozen sample.
    Both the shared component and the independent innovation use the same scale.
    """
    scale_sq = (1 + delta * np.cos(np.sqrt(2) * instrument_score)) / (1 + delta / np.e)
    mean = sigma_eps * np.sqrt(scale_sq) * endogeneity * endogenous_score
    variance = sigma_eps**2 * scale_sq * (1 - endogeneity**2)
    return mean, variance


def _residual_frame(rng, instrument_basis, rank):
    """Uniform orthonormal frame in W's orthogonal complement, without an n x n Q."""
    raw = rng.normal(size=(len(instrument_basis), rank))
    # A second projection controls roundoff before the thin QR.
    for _ in range(2):
        raw -= instrument_basis @ (instrument_basis.T @ raw)
    frame, triangular = np.linalg.qr(raw, mode="reduced")
    signs = np.sign(np.diag(triangular))
    signs[signs == 0] = 1
    return frame * signs


@dataclass(frozen=True)
class Draw:
    """One dataset and truth; moments hold clean design and measurement errors fixed."""

    x: np.ndarray
    w: np.ndarray
    z_x: np.ndarray
    z_w: np.ndarray
    y: np.ndarray
    beta: np.ndarray
    epsilon_mean: np.ndarray
    epsilon_variance: np.ndarray
    sigma_eps: float
    delta: float
    endogeneity: float
    k: int
    l: int
    clean_score_x: np.ndarray
    clean_score_w: np.ndarray
    design_mode: str = "gaussian"


@dataclass(frozen=True)
class DGP:
    """Fixed population geometry. Call sample(rng) to generate a replication."""

    n: int
    k: int
    l: int
    loadings_x: np.ndarray
    loadings_w: np.ndarray
    strength_x: np.ndarray
    strength_w: np.ndarray
    gamma: np.ndarray
    residual_sqrt: np.ndarray
    beta: np.ndarray
    endogenous_direction: np.ndarray
    sigma_eps: float
    delta: float
    v_x: float
    v_w: float
    endogeneity: float
    config: dict

    @property
    def p(self):
        return self.loadings_x.shape[0]

    @property
    def q(self):
        return self.loadings_w.shape[0]

    def sample(self, rng: np.random.Generator) -> Draw:
        """Draw clean factors, endogenous outcomes, and independent measurement noise.

        E[epsilon | W]=0 and Var(epsilon)=sigma_eps**2. The mean and
        variance returned here condition additionally on the endogenous factor u.
        Estimation uses observed z_x,z_w; x,w and beta are simulation truth.
        """
        g = rng.normal(size=(self.n, self.l))
        u = rng.normal(size=(self.n, self.k))
        e = rng.normal(size=self.n)
        factors_x = g @ self.gamma.T + u @ self.residual_sqrt.T
        clean_score_x = factors_x * self.strength_x
        clean_score_w = g * self.strength_w
        x = clean_score_x @ self.loadings_x.T
        w = clean_score_w @ self.loadings_w.T
        mean, variance = _disturbance_moments(g[:, -1], u @ self.endogenous_direction,
                                             self.sigma_eps, self.delta, self.endogeneity)
        epsilon = mean + np.sqrt(variance) * e
        z_x = x + np.sqrt(self.v_x) * rng.normal(size=x.shape)
        z_w = w + np.sqrt(self.v_w) * rng.normal(size=w.shape)
        return Draw(x, w, z_x, z_w, x @ self.beta + epsilon, self.beta.copy(),
                    mean, variance, self.sigma_eps, self.delta, self.endogeneity, self.k, self.l,
                    clean_score_x, clean_score_w)

    def metadata(self):
        """JSON-safe design parameters; geometry.npz stores exact arrays separately."""
        return {**self.config, "n": self.n, "p": self.p, "q": self.q, "k": self.k, "l": self.l,
                "sigma_eps": self.sigma_eps, "delta": self.delta, "v_x": self.v_x, "v_w": self.v_w,
                "endogeneity": self.endogeneity,
                "canonical_correlations": np.linalg.svd(self.gamma, compute_uv=False).tolist(),
                "beta_norm_squared": float(self.beta @ self.beta),
                "signal_variance": float(np.sum((self.strength_x * (self.loadings_x.T @ self.beta))**2)),
                "clean_coordinate_variance_x": float(self.strength_x @ self.strength_x / self.p),
                "clean_coordinate_variance_w": float(self.strength_w @ self.strength_w / self.q)}

    def save_geometry(self, path):
        """Save the calibrated population, including its exact target and alignment."""
        np.savez_compressed(Path(path), loadings_x=self.loadings_x, loadings_w=self.loadings_w,
                            strength_x=self.strength_x, strength_w=self.strength_w,
                            gamma=self.gamma, residual_sqrt=self.residual_sqrt,
                            beta=self.beta, endogenous_direction=self.endogenous_direction)


@dataclass(frozen=True)
class EmbeddingDGP:
    """Two embedding designs with exactly preserved clean spectra and alignment.

    Design 1 rotates residual X scores and shares them with the disturbance.
    Design 2 keeps X fixed and uses independent mean-zero disturbances.
    W and beta stay fixed. x/clean_score_x store the baseline, not a design-1 draw.
    """

    n: int
    k: int
    l: int
    design: int
    x: np.ndarray
    w: np.ndarray
    loadings_x: np.ndarray
    loadings_w: np.ndarray
    strength_x: np.ndarray
    strength_w: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray
    clean_score_x: np.ndarray
    clean_score_w: np.ndarray
    instrument_basis: np.ndarray
    fitted_score_x: np.ndarray
    residual_map: np.ndarray
    endogenous_loading: np.ndarray
    noise_scale: np.ndarray
    epsilon_variance: np.ndarray
    marginal_epsilon_variance: np.ndarray
    sigma_eps: float
    delta: float
    v_x: float
    v_w: float
    endogeneity: float
    config: dict

    @property
    def p(self):
        return self.x.shape[1]

    @property
    def q(self):
        return self.w.shape[1]

    def sample(self, rng: np.random.Generator) -> Draw:
        """Draw one dataset; returned error moments condition on its realized X,W."""
        if self.design == 1:
            frame = _residual_frame(rng, self.instrument_basis, len(self.residual_map))
            scores = self.fitted_score_x + frame @ self.residual_map
            x = scores @ self.loadings_x.T
            shared = frame @ self.endogenous_loading
            mean = self.sigma_eps * self.endogeneity * self.noise_scale * shared
        else:
            x, scores = self.x, self.clean_score_x
            mean = np.zeros(self.n)
        epsilon = mean + np.sqrt(self.epsilon_variance) * rng.normal(size=self.n)
        zx = x + np.sqrt(self.v_x) * rng.normal(size=x.shape)
        zw = self.w + np.sqrt(self.v_w) * rng.normal(size=self.w.shape)
        return Draw(x, self.w, zx, zw, x @ self.beta + epsilon,
                    self.beta.copy(), mean, self.epsilon_variance,
                    self.sigma_eps, self.delta, self.endogeneity, self.k, self.l,
                    scores, self.clean_score_w, design_mode=f"design{self.design}")

    def metadata(self):
        """Report baseline geometry and moments under the actual replication law."""
        signal = self.x @ self.beta
        return {**self.config, "mode": "embedding", "design": self.design,
                "n": self.n, "p": self.p, "q": self.q, "k": self.k, "l": self.l,
                "sigma_eps": self.sigma_eps, "delta": self.delta, "v_x": self.v_x, "v_w": self.v_w,
                "endogeneity": self.endogeneity, "rho": None,
                "canonical_correlations": np.linalg.svd(self.gamma, compute_uv=False).tolist(),
                "beta_norm_squared": float(self.beta @ self.beta),
                "baseline_signal_variance": float(np.var(signal)),
                "signal_second_moment": float(np.mean(signal**2)),
                "average_conditional_variance": float(np.mean(self.epsilon_variance)),
                "average_shared_variance": float(np.mean(self.marginal_epsilon_variance-self.epsilon_variance)),
                "average_marginal_variance": float(np.mean(self.marginal_epsilon_variance)),
                "clean_coordinate_second_moment_x": float(np.mean(self.x**2)),
                "clean_coordinate_second_moment_w": float(np.mean(self.w**2))}

    def save_geometry(self, path):
        """Save the baseline, residual map, target and disturbance scales for replay."""
        arrays = {key: value for key, value in vars(self).items() if isinstance(value, np.ndarray)}
        np.savez_compressed(Path(path), **arrays)


# Compatibility for imports; mode="fixed" now selects the exogenous design 2.
FixedDGP = EmbeddingDGP


def _build_embeddings(X, W, *, design, n, p, q, rho, sigma_eps, delta, v_x, v_w,
                      beta, theta, k, l, center_embeddings, endogeneity, strength_x, strength_w):
    if rho is not None:
        raise ValueError("embeddings determine alignment; omit rho (use mode='gaussian' to change it)")
    if center_embeddings:
        raise ValueError("embedding designs use uncentered SVD; center X,W yourself before supplying them")
    if strength_x is not None or strength_w is not None:
        raise ValueError("embedding designs preserve retained singular values; omit strength_x,strength_w")

    def decompose(value, rank, name):
        matrix = np.array(value, dtype=float, copy=True)
        if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or rank > min(matrix.shape):
            raise ValueError(f"{name} must be a finite matrix supporting the requested rank")
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        threshold = np.finfo(float).eps * max(matrix.shape) * s[0]
        numerical_rank = int(np.count_nonzero(s > threshold))
        if numerical_rank < rank:
            raise ValueError(f"{name} has insufficient numerical rank")
        tail_fraction = float(np.sum(s[rank:]**2) / np.sum(s**2))
        clean = (u[:, :rank] * s[:rank]) @ vt[:rank]
        return clean, u[:, :rank], s[:rank], vt[:rank].T, numerical_rank, tail_fraction

    x, ux, sx, vx, rx, tx = decompose(X, k, "X")
    w, uw, sw, vw, rw, tw = decompose(W, l, "W")
    if len(x) != len(w):
        raise ValueError("X,W must have the same number of paired rows")
    for supplied, actual, name in ((n, len(x), "n"), (p, x.shape[1], "p"), (q, w.shape[1], "q")):
        if supplied is not None and _integer(supplied, name) != actual:
            raise ValueError(f"embedding designs require {name} to match the supplied matrices")
    n = len(x)
    gamma = ux.T @ uw
    correlations = np.linalg.svd(gamma, compute_uv=False)
    relevance_tolerance = np.finfo(float).eps * max(n, k, l)
    if np.count_nonzero(correlations > relevance_tolerance) < k:
        raise ValueError("clean W must identify all k retained X directions; choose different embeddings/ranks")
    default_target = beta is None and theta is None
    if beta is not None and theta is not None:
        raise ValueError("choose beta or theta, not both")
    if theta is not None:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (k,) or not np.all(np.isfinite(theta)):
            raise ValueError("theta must be a finite k-vector in the retained loading basis")
        beta = vx @ theta
    elif beta is None:
        beta = vx @ (np.ones(k) * np.sqrt(n) / np.linalg.norm(sx))
    beta = np.array(beta, dtype=float, copy=True)
    if beta.shape != (x.shape[1],) or not np.all(np.isfinite(beta)):
        raise ValueError("beta must be a finite p-vector")
    unidentified = beta - vx @ (vx.T @ beta)
    clean_score_x, clean_score_w = ux*sx, uw*sw
    fitted = uw @ (uw.T @ clean_score_x)
    residual_map, loading = np.empty((0, k)), np.empty(0)
    direction, shared_row_variance = "inactive", np.zeros(n)
    if design == 1:
        residual = clean_score_x - fitted
        _, values, right_t = np.linalg.svd(residual, full_matrices=False)
        tolerance = np.finfo(float).eps * max(n, k) * sx[0]
        residual_rank = int(np.count_nonzero(values > tolerance))
        if residual_rank == 0 or n <= l:
            raise ValueError("design 1 needs clean X variation unexplained by W; use design=2 or different embeddings/ranks")
        if residual_rank > n-l:
            raise ValueError("numerically inconsistent residual rank; check embedding scaling")
        residual_map = values[:residual_rank, None] * right_t[:residual_rank]
        loading = residual_map @ (vx.T @ beta)
        norm = np.linalg.norm(loading)
        if norm > 1e-10 * np.linalg.norm(clean_score_x @ (vx.T @ beta)):
            loading *= np.sqrt(n) / norm
            direction = "target_residual"
        else:
            loading = np.sqrt(n) * np.eye(residual_rank)[0]
            direction = "leading_residual_factor"
        shared_row_variance = n/(n-l) * np.maximum(0., 1-np.sum(uw**2, axis=1))
    # Normalize the actual law, including the rotating shared component.
    h = 1 + delta * np.cos(np.sqrt(2*n) * uw[:, -1])
    mixture_variance = endogeneity**2 * shared_row_variance + (1-endogeneity**2)
    scale_sq = h / np.mean(h * mixture_variance)
    variance = sigma_eps**2 * (1-endogeneity**2) * scale_sq
    marginal_variance = variance + sigma_eps**2 * endogeneity**2 * scale_sq * shared_row_variance
    config = {"source": "embeddings", "mode": "embedding", "design": design,
              "center_embeddings": False,
              "clean_construction": "uncentered rank-k/l SVD approximations; exact clean Gram and cross-Gram preservation",
              "clean_rank_x": k, "clean_rank_w": l,
              "input_rank_x": rx, "input_rank_w": rw,
              "discarded_energy_fraction_x": tx, "discarded_energy_fraction_w": tw,
              "target_unidentified_sq": float(unidentified @ unidentified),
              "target": "unit_signal_second_moment" if default_target else ("beta" if theta is None else "theta"),
              "target_default": default_target, "endogeneity_direction": direction,
              "instrument_relevance_rank": k,
              "alignment_definition": "singular values of U_W[:,:l].T @ U_X[:,:k], without centering",
              "row_sampling": "dependent residual rotations" if design == 1 else "fixed clean rows, independent innovations",
              "disturbance": "shared rotating score plus independent Gaussian innovation" if design == 1 else "independent mean-zero Gaussian",
              "sigma_eps_definition": "mean_i Var(epsilon_i | W) = sigma_eps**2 under actual replication law",
              "instrument_exogeneity": "E[epsilon|W]=0 under actual replication law; independent instrument measurement errors preserve E[epsilon|Z_W]=0"}
    result = EmbeddingDGP(
        n=n, k=k, l=l, design=design, x=x, w=w, loadings_x=vx, loadings_w=vw,
        strength_x=sx/np.sqrt(n), strength_w=sw/np.sqrt(n), gamma=gamma, beta=beta,
        clean_score_x=clean_score_x, clean_score_w=clean_score_w, instrument_basis=uw,
        fitted_score_x=fitted, residual_map=residual_map, endogenous_loading=loading,
        noise_scale=np.sqrt(scale_sq), epsilon_variance=variance,
        marginal_epsilon_variance=marginal_variance, sigma_eps=sigma_eps,
        delta=delta, v_x=v_x, v_w=v_w, endogeneity=endogeneity, config=config)
    for value in vars(result).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


def build_dgp(X=None, W=None, *, design=None, mode=None, n=None, p=None, q=None, rho=None, sigma_eps=1.0,
              delta=0.0, v_x=0.02, v_w=0.02, beta=None, theta=None, k=2, l=4,
              geometry_seed=7419, geometry="mixed", center_embeddings=None,
              endogeneity=None, strength_x=None, strength_w=None) -> DGP | EmbeddingDGP:
    """Build design 1 (endogenous), design 2 (exogenous), or a Gaussian population.

    X,W: paired embeddings; uncentered rank-k/l SVD approximations define X0,W0.
      Both numbered designs preserve X.T X, X.T W and W exactly at this clean
      baseline. Preservation excludes discarded input directions and added noise.
    design: 1 (default with embeddings) rotates residual X scores in W's
      orthogonal complement and shares them with epsilon. Thus E[epsilon|W]=0
      but E[epsilon|X] is generally nonzero; rows are dependent. Design 2 keeps
      X0,W0 fixed and uses independent mean-zero disturbances (endogeneity=0).
      Exclusion holds in the actual sampling law; full-rank clean alignment is
      also required for instrument relevance. beta stays fixed in both designs.
    mode: 'embedding' with inputs by default; 'gaussian' without them. 'fixed'
      is an alias for design 2. Gaussian mode resamples independent factor rows
      and does not impose exact sample spectra; numbered designs do not apply.
    rho: embedding designs require None and report measured retained alignment.
      Gaussian mode sets all correlations to rho in [0,1); without embeddings
      default .5, with embeddings None preserves their empirical overlap.
    sigma_eps: average marginal disturbance variance given W is sigma_eps**2
      in numbered designs. Conditional variance given realized X,W excludes the
      shared component; metadata reports both. Gaussian mode uses population
      variance. delta in [0,1) varies heteroskedasticity at the same noise scale.
    v_x,v_w: independent isotropic measurement-error VARIANCES per coordinate.
    beta: any target p-vector in embedding mode (never projected); Gaussian mode
      requires its retained row space. theta alternatively specifies k loading
      coordinates. Default signal has mean square one (variance one in Gaussian).
      Embedding-target components outside the clean row space are unidentifiable;
      metadata records their squared norm as target_unidentified_sq.
    k,l: clean signal ranks and estimator retained ranks, 1 <= k <= l.
      Input ranks and discarded energy fractions are recorded.
    n,p,q: embedding mode must match supplied dimensions; Gaussian defaults are
      500,2n,3n, or embedding dimensions. Only Gaussian mode can change n.
    geometry: synthetic 'mixed' (paper MSE), 'paired' (paper inference; l>=2k),
      or 'diagonal' (matched population directions for Corollary 2b).
    strength_x,strength_w: optional positive decreasing factor standard
      deviations; otherwise paper spectra or embedding singular values/sqrt(n_ref).
    endogeneity: design 1 requires a nonzero loading in [-1,1], default .4;
      design 2 requires/defaults to 0. If design is omitted, an explicit 0
      selects design 2. Gaussian mode defaults to .4. Design 1 uses the target
      residual direction, or the leading residual direction when that vanishes;
      it requires some X variation unexplained by W. The clean benchmark uses
      design 2, delta=v_x=v_w=0 and a target in the clean row space.
    """
    k, l = _integer(k, "k"), _integer(l, "l")
    if l < k:
        raise ValueError("require k <= l")
    if (X is None) != (W is None):
        raise ValueError("supply both embedding matrices X,W or neither")
    mode = ("embedding" if X is not None else "gaussian") if mode is None else mode
    if mode not in {"embedding", "fixed", "gaussian"}:
        raise ValueError("mode must be embedding, fixed (design 2), or gaussian")
    if mode != "gaussian" and X is None:
        raise ValueError("embedding designs require supplied X,W")
    if mode == "gaussian" and design is not None:
        raise ValueError("design=1/2 applies to embedding mode, not Gaussian mode")
    if mode != "gaussian":
        if mode == "fixed":
            if design is not None and design != 2:
                raise ValueError("mode='fixed' is design 2; use mode='embedding' for design 1")
            design = 2
        design = (2 if endogeneity == 0 else 1) if design is None else _integer(design, "design")
        if design not in (1, 2):
            raise ValueError("design must be 1 or 2")
    if geometry not in {"mixed", "paired", "diagonal"}:
        raise ValueError("geometry must be mixed, paired, or diagonal")
    if X is not None and geometry != "mixed":
        raise ValueError("supplied embeddings determine directions; omit geometry")
    sigma_eps = _number(sigma_eps, "sigma_eps")
    delta = _number(delta, "delta", upper=1, upper_open=True)
    v_x, v_w = _number(v_x, "v_x"), _number(v_w, "v_w")
    default_endogeneity = 0.0 if mode != "gaussian" and design == 2 else 0.4
    endogeneity = _number(default_endogeneity if endogeneity is None else endogeneity,
                         "endogeneity", lower=-1, upper=1)
    geometry_seed = _integer(geometry_seed, "geometry_seed", minimum=0)
    if mode != "gaussian":
        if (design == 1 and endogeneity == 0) or (design == 2 and endogeneity != 0):
            raise ValueError("design 1 requires nonzero endogeneity; design 2 requires endogeneity=0")
        return _build_embeddings(X, W, design=design, n=n, p=p, q=q, rho=rho, sigma_eps=sigma_eps, delta=delta,
                            v_x=v_x, v_w=v_w, beta=beta, theta=theta, k=k, l=l,
                            center_embeddings=center_embeddings, endogeneity=endogeneity,
                            strength_x=strength_x, strength_w=strength_w)
    center_embeddings = True if center_embeddings is None else center_embeddings
    rho = 0.5 if rho is None and X is None else rho
    rho = None if rho is None else _number(rho, "rho", upper=1, upper_open=True)

    def geometry_rng(tag):
        return np.random.default_rng(np.random.SeedSequence([geometry_seed, tag]))

    if X is None:
        n = _integer(500 if n is None else n, "n")
        p, q = _integer(2*n if p is None else p, "p"), _integer(3*n if q is None else q, "q")
        if k > p or l > q:
            raise ValueError("signal ranks cannot exceed feature dimensions")
        # The extra loading column keeps the original paper geometry seed convention.
        vx = _orthogonal(geometry_rng(101), p, min(k + 1, p))[:, :k]
        vw = _orthogonal(geometry_rng(102), q, l)
        sx = np.sqrt(p / k * _spectrum(k))
        sw = np.sqrt(q / l * _spectrum(l))
        if geometry == "mixed":
            rng = geometry_rng(103)
            gamma = rho * _orthogonal(rng, k, k) @ _orthogonal(rng, l, k).T
        elif geometry == "paired":
            if l < 2*k:
                raise ValueError("paired geometry requires l >= 2*k")
            gamma = np.zeros((k, l))
            gamma[np.arange(k), np.arange(k)] = rho / np.sqrt(2)
            gamma[np.arange(k), l - 1 - np.arange(k)] = rho / np.sqrt(2)
        else:
            gamma = rho * np.eye(k, l)
        source = {"source": "synthetic", "geometry": geometry}
    else:
        ux, sx, vx = _embedding_svd(X, k, center_embeddings, "X")
        uw, sw, vw = _embedding_svd(W, l, center_embeddings, "W")
        if ux.shape[0] != uw.shape[0]:
            raise ValueError("X,W must have the same number of paired rows")
        if (p is not None and p != vx.shape[0]) or (q is not None and q != vw.shape[0]):
            raise ValueError("p,q must match the supplied embedding columns")
        n = _integer(len(ux) if n is None else n, "n")
        gamma = ux.T @ uw
        empirical_correlations = np.linalg.svd(gamma, compute_uv=False)
        if rho is not None:
            left, _, right_t = np.linalg.svd(gamma, full_matrices=False)
            gamma = rho * left @ right_t
        source = {"source": "embedding_calibration", "reference_rows": len(ux),
                  "center_embeddings": bool(center_embeddings),
                  "embedding_correlations": empirical_correlations.tolist()}
    if n < l:
        raise ValueError("n must be at least l")

    def strengths(value, default, rank, name):
        result = default if value is None else np.asarray(value, dtype=float)
        if result.shape != (rank,) or not np.all(np.isfinite(result)) or np.any(result <= 0) or np.any(np.diff(result) > 0):
            raise ValueError(f"{name} must contain {rank} positive decreasing values")
        return result.copy()

    sx, sw = strengths(strength_x, sx, k, "strength_x"), strengths(strength_w, sw, l, "strength_w")
    values, vectors = np.linalg.eigh(np.eye(k) - gamma @ gamma.T)
    if values.min() < -1e-10:
        raise ValueError("population overlap exceeds one")
    residual_sqrt = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    default_target = beta is None and theta is None
    if beta is not None and theta is not None:
        raise ValueError("choose beta or theta, not both")
    if theta is not None:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (k,) or not np.all(np.isfinite(theta)):
            raise ValueError("theta must be a finite k-vector in the retained loading basis")
        beta = vx @ theta
    elif beta is None:
        beta = vx @ (np.ones(k) / np.linalg.norm(sx))
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (vx.shape[0],) or not np.all(np.isfinite(beta)):
        raise ValueError("beta must be a finite p-vector")
    if np.linalg.norm(beta - vx @ (vx.T @ beta)) > 1e-9 * max(np.linalg.norm(beta), np.finfo(float).tiny):
        raise ValueError("beta must lie in the retained row space of X; use theta to specify its coordinates")
    direction = residual_sqrt @ (sx * (vx.T @ beta))
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction /= norm
    else:
        direction = np.eye(k)[0]  # Well-defined zero-target or perfect-overlap experiment.
    config = {**source, "mode": "gaussian", "rho": rho, "geometry_seed": geometry_seed,
              "target": "unit_signal" if default_target else ("beta" if theta is None else "theta"),
              "target_default": default_target,
              "reference": "ccr2_arxiv_v2/E_simulations.tex (Appendix E)"}
    return DGP(n, k, l, vx, vw, sx, sw, gamma, residual_sqrt, beta.copy(), direction,
               sigma_eps, delta, v_x, v_w, endogeneity, config)
