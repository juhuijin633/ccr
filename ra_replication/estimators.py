"""The seven coefficient estimators in Section 3 of the manuscript.

Start with ``build_estimators(Z_X, Z_W, k, l)`` and call ``rule.fit(y)``.
All rules share retained SVDs, use the paper's largest-singular-value scaling,
and return coefficients in the original X units. Inputs are not recentered.
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from scipy import linalg


METHODS = ("pca", "whiten", "cca", "first_stage_ridge", "covariate_filter",
           "alignment_ridge", "projected_design_ridge")
REGULARIZED_METHODS = METHODS[3:]
DEFAULT_PENALTIES = {name: 0.1 for name in REGULARIZED_METHODS}


class NumericalFailure(RuntimeError):
    """A prescribed rank or numerical solve failed; do not silently change it."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Prepared:
    """Shared retained geometry; m = U_W.T @ U_X, design = m @ diag(sx)."""

    n: int
    p: int
    q: int
    k: int
    l: int
    ux: np.ndarray
    vx: np.ndarray
    uw: np.ndarray
    vw: np.ndarray
    sx: np.ndarray
    sw: np.ndarray
    m: np.ndarray
    design: np.ndarray


@dataclass(frozen=True)
class Estimator:
    """A Y-independent linear rule: beta_hat = V_X @ score_map @ U_W.T @ y."""

    name: str
    penalty: float
    prepared: Prepared
    score_map: np.ndarray

    def fit(self, y) -> np.ndarray:
        """Estimate the p-vector beta from a finite response of length n."""
        outcome = _array(y, "y", 1)
        if outcome.shape != (self.prepared.n,):
            raise ValueError("y must have one entry per observed row")
        coefficient = self.prepared.vx @ (self.score_map @ (self.prepared.uw.T @ outcome))
        if not np.all(np.isfinite(coefficient)):
            raise NumericalFailure("nonfinite", f"{self.name}: nonfinite coefficient")
        return coefficient


def _array(value, name, ndim):
    array = np.asarray(value, dtype=float)
    if array.ndim != ndim or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


def _rank(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _penalty(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("penalties must be finite and nonnegative")
    return value


def resolve_penalties(penalties=None) -> dict[str, float]:
    """Merge explicit dimensionless penalties into the paper's 0.1 defaults.

    Only the four regularized names are accepted. Set all four to zero to
    recover PCA for every regularized rule.
    """
    result = DEFAULT_PENALTIES.copy()
    if penalties is None:
        return result
    if not isinstance(penalties, Mapping):
        raise ValueError("penalties must be a mapping from regularized method to value")
    unknown = set(penalties) - set(REGULARIZED_METHODS)
    if unknown:
        raise ValueError(f"unknown regularized methods: {sorted(unknown)}")
    result.update({name: _penalty(value) for name, value in penalties.items()})
    return result


def _retained_svd(z, rank, name):
    """Exact leading SVD via the smaller Gram matrix; no randomized truncation."""
    rows, cols = z.shape
    smaller = min(rows, cols)
    gram = z @ z.T if rows <= cols else z.T @ z
    try:
        values, vectors = linalg.eigh(
            gram, subset_by_index=(smaller - rank, smaller - 1),
            driver="evr", check_finite=False)
    except linalg.LinAlgError as error:
        raise NumericalFailure("svd_failure", f"{name}: eigensolve failed") from error
    values, vectors = values[::-1], vectors[:, ::-1]
    threshold = np.finfo(float).eps * max(z.shape) * max(float(values[0]), 0.0)
    if values[-1] <= threshold:
        raise NumericalFailure("retained_rank", f"{name}: prescribed rank is not numerically positive")
    singular = np.sqrt(values)
    if rows <= cols:
        return vectors, singular, (z.T @ vectors) / singular
    return (z @ vectors) / singular, singular, vectors


def _left_inverse(matrix, name):
    try:
        left, singular, right_t = linalg.svd(matrix, full_matrices=False, check_finite=False)
    except linalg.LinAlgError as error:
        raise NumericalFailure("inverse_failure", f"{name}: SVD failed") from error
    threshold = np.finfo(float).eps * max(matrix.shape) * singular[0]
    if matrix.shape[0] < matrix.shape[1] or singular[-1] <= threshold:
        raise NumericalFailure("retained_overlap", f"{name}: full column rank is required")
    return (right_t.T / singular) @ left.T


def _spd_solve(matrix, rhs, name):
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise NumericalFailure("nonfinite", f"{name}: nonfinite system")
    try:
        factor = linalg.cho_factor((matrix + matrix.T) / 2, lower=True, check_finite=False)
        solution = linalg.cho_solve(factor, rhs, check_finite=False)
    except linalg.LinAlgError as error:
        raise NumericalFailure("nonpositive_inverse", f"{name}: positive definiteness failed") from error
    if not np.all(np.isfinite(solution)):
        raise NumericalFailure("nonfinite", f"{name}: nonfinite solution")
    return solution


def prepare(z_x, z_w, k, l) -> Prepared:
    """Retain k covariate and l instrument components from observed matrices.

    Rows must correspond to the same observations. Ranks must satisfy
    1 <= k <= min(n,p), k <= l <= min(n,q), and retained overlap must be full
    column rank. Difficult draws are reported, never dropped or repaired here.
    """
    zx, zw = _array(z_x, "z_x", 2), _array(z_w, "z_w", 2)
    k, l = _rank(k, "k"), _rank(l, "l")
    n, p = zx.shape
    q = zw.shape[1]
    if zw.shape[0] != n or not (1 <= k <= min(n, p) and k <= l <= min(n, q)):
        raise ValueError("require matching row counts and ranks 1 <= k <= l within matrix dimensions")
    ux, sx, vx = _retained_svd(zx, k, "covariates")
    uw, sw, vw = _retained_svd(zw, l, "instruments")
    m = uw.T @ ux
    _left_inverse(m, "retained overlap")
    return Prepared(n, p, q, k, l, ux, vx, uw, vw, sx, sw, m, m * sx)


def _pca(prepared, penalty):
    """PCA-2SLS: regress on the instrument projection of retained X scores."""
    return _left_inverse(prepared.design, "PCA projected design")


def _whiten(prepared, penalty):
    """Whiten: replace retained X singular values by their largest value."""
    return _left_inverse(prepared.m * prepared.sx[0], "Whiten design")


def _cca(prepared, penalty):
    """CCA: additionally weight instrument directions by sw[0] / sw[j]."""
    return _left_inverse((prepared.sw[0] / prepared.sw)[:, None]
                         * prepared.m * prepared.sx[0], "CCA design")


def _first_stage_ridge(prepared, penalty):
    """Ridge the first stage, then OLS; shrinking its design can inflate beta."""
    shrink = prepared.sw**2 / (prepared.sw**2 + penalty * prepared.sw[0]**2)
    return _left_inverse(shrink[:, None] * prepared.design, "first-stage ridge design")


def _covariate_filter(prepared, penalty):
    """Shrink PCA coefficients by sx[j]^2 / (sx[j]^2 + eta*sx[0]^2)."""
    shrink = prepared.sx**2 / (prepared.sx**2 + penalty * prepared.sx[0]**2)
    return shrink[:, None] * _left_inverse(prepared.design, "PCA projected design")


def _alignment_ridge(prepared, penalty):
    """Ridge the overlap matrix M, then restore covariate singular-value units."""
    m = prepared.m
    return _spd_solve(m.T @ m + penalty * np.eye(prepared.k), m.T,
                      "alignment ridge") / prepared.sx[:, None]


def _projected_design_ridge(prepared, penalty):
    """Ridge the projected X-score design D=M*diag(sx), in original X units."""
    design = prepared.design
    return _spd_solve(design.T @ design + penalty * prepared.sx[0]**2 * np.eye(prepared.k),
                      design.T, "projected-design ridge")


_BUILDERS = dict(zip(METHODS, (_pca, _whiten, _cca, _first_stage_ridge,
                              _covariate_filter, _alignment_ridge, _projected_design_ridge)))


def estimator_from_prepared(prepared: Prepared, name: str, penalty=0.0) -> Estimator:
    """Build one rule from shared geometry; penalty is dimensionless.

    PCA, Whiten, and CCA require zero penalty. The remaining rules accept
    any nonnegative penalty and equal PCA at zero.
    """
    if name not in _BUILDERS:
        raise ValueError(f"unknown estimator: {name}")
    penalty = _penalty(penalty)
    if name not in REGULARIZED_METHODS and penalty != 0:
        raise ValueError(f"{name} has no regularization penalty")
    score_map = _BUILDERS[name](prepared, penalty)
    return Estimator(name, penalty, prepared, score_map)


def build_estimators(z_x, z_w, k, l, penalties=None) -> dict[str, Estimator]:
    """Build all seven rules from one pair of observed matrices and fixed ranks.

    ``penalties`` may override any of the four regularized defaults (0.1).
    Fit with ``rules = build_estimators(...); beta_hat = rules['pca'].fit(y)``.
    For per-method numerical-failure handling, call ``prepare`` once and
    ``estimator_from_prepared`` separately for each desired rule.
    """
    penalties = resolve_penalties(penalties)
    prepared = prepare(z_x, z_w, k, l)
    return {name: estimator_from_prepared(prepared, name, penalties.get(name, 0.0))
            for name in METHODS}
