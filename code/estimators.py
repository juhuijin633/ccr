"""
@ author: juhui 

script that defines the estimators. 
- make_matrices: takes Z_X, Z_W |--> returns a set of relevant matrices
- Matrices: class that holds all the relevant matrices 
- pca, cca, etc.: estimators that take Matrices |--> return the Beta hat 
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from scipy import linalg


ESTIMATOR_NAMES = ("pca", "whiten", "cca", "first_stage_ridge", "covariate_filter",
           "alignment_ridge", "projected_design_ridge")
REGULARIZED_ESTIMATOR_NAMES = ESTIMATOR_NAMES[3:]
DEFAULT_PENALTIES = {name: 0.1 for name in REGULARIZED_ESTIMATOR_NAMES}

@dataclass(frozen=True)
class Matrices:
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

def truncated_svd(z, rank):
    """ 
    SVD, and then truncate to 'rank' dimensions
    """
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    u, s, v = u[:, :rank], s[:rank], vt[:rank].T
    
    if s[-1] <= np.finfo(float).eps * max(z.shape) * s[0]:
        raise ValueError("retained_rank: prescribed rank is not numerically positive")
    return u, s, v

def left_inverse(matrix, name):
    """ 
    Returns the Moore-Penrose left inverse of a matrix 
    """ 
    
    try:
    # SVD
        left, singular, right_t = linalg.svd(matrix, full_matrices=False, check_finite=False)
    # throw an error if it fails 
    except linalg.LinAlgError as error:
        raise ValueError("inverse_failure", f"{name}: SVD failed") from error
    threshold = np.finfo(float).eps * max(matrix.shape) * singular[0]
    # matrix must be full rank
    if matrix.shape[0] < matrix.shape[1] or singular[-1] <= threshold:
        raise ValueError("retained_overlap", f"{name}: full column rank is required")
        
    return (right_t.T / singular) @ left.T

def spd_solve(matrix, rhs):
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("nonfinite system")
    try:
        factor = linalg.cho_factor((matrix + matrix.T) / 2, lower=True, check_finite=False)
        solution = linalg.cho_solve(factor, rhs, check_finite=False)
    except linalg.LinAlgError as error:
        raise ValueError("positive definiteness failed") from error
    if not np.all(np.isfinite(solution)):
        raise ValueError("nonfinite solution")
    return solution


def make_matrices(z_x, z_w, k, l) -> Matrices:
    """Retain k covariate and l instrument components from observed matrices.

    Rows must correspond to the same observations. Ranks must satisfy
    1 <= k <= min(n,p), k <= l <= min(n,q), and retained overlap must be full
    column rank. Difficult draws are reported, never dropped or repaired here.
    """
    zx, zw = np.asarray(z_x, dtype=float), np.asarray(z_w, dtype=float)
    k, l = int(k), int(l)
    n, p = zx.shape
    q = zw.shape[1]
    if zw.shape[0] != n or not (1 <= k <= min(n, p) and k <= l <= min(n, q)):
        raise ValueError("require matching row counts and ranks 1 <= k <= l within matrix dimensions")
    ux, sx, vx = truncated_svd(zx, k)  # covariates 
    uw, sw, vw = truncated_svd(zw, l)  # instruments 
    m = uw.T @ ux
    left_inverse(m, "retained overlap")
    return Matrices(n, p, q, k, l, ux, vx, uw, vw, sx, sw, m, m * sx)

def pca(matrices, y, penalty=0.0):
    """PCA-2SLS: β̂ = V_X Δ⁺ U_Wᵀ y with Δ = M diag(s_X)."""
    A = left_inverse(matrices.design, "PCA projected design")
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def whiten(matrices, y, penalty=0.0):
    """Whiten: replace retained X singular values by their largest value."""
    A = left_inverse(matrices.m * matrices.sx[0], "Whiten design")
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def cca(matrices, y, penalty=0.0):
    """CCA: also reweight instruments by s_W[0] / s_W[j]."""
    Delta = (matrices.sw[0] / matrices.sw)[:, None] * matrices.m * matrices.sx[0]
    A = left_inverse(Delta, "CCA design")
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def first_stage_ridge(matrices, y, penalty=0.1):
    """Ridge the first stage, then OLS."""
    shrink = matrices.sw**2 / (matrices.sw**2 + penalty * matrices.sw[0]**2)
    A = left_inverse(shrink[:, None] * matrices.design, "first-stage ridge design")
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def covariate_filter(matrices, y, penalty=0.1):
    """Shrink PCA coefficients by s_X strength."""
    shrink = matrices.sx**2 / (matrices.sx**2 + penalty * matrices.sx[0]**2)
    A = shrink[:, None] * left_inverse(matrices.design, "PCA projected design")
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def alignment_ridge(matrices, y, penalty=0.1):
    """Ridge the overlap M, then restore X singular-value units."""
    m = matrices.m
    A = spd_solve(m.T @ m + penalty * np.eye(matrices.k), m.T,
                   "alignment ridge") / matrices.sx[:, None]
    return matrices.vx @ (A @ (matrices.uw.T @ y))


def projected_design_ridge(matrices, y, penalty=0.1):
    """Ridge the projected design D = M diag(s_X)."""
    d = matrices.design
    A = spd_solve(
        d.T @ d + penalty * matrices.sx[0]**2 * np.eye(matrices.k),
        d.T,
        "projected-design ridge",
    )
    return matrices.vx @ (A @ (matrices.uw.T @ y))


ESTIMATORS = dict(zip(ESTIMATOR_NAMES, (pca, whiten, cca, first_stage_ridge,
                                        covariate_filter, alignment_ridge, projected_design_ridge)))

