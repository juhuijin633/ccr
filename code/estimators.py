"""
@ author: juhui

Estimators for CCR.
- make_matrices: Z_X, Z_W → Matrices (shared SVD geometry)
- pca, cca, ...: Matrices, y → Result(beta_hat, score_map)
  where beta_hat = V_X @ score_map @ U_W.T @ y
  and score_map = Δ⁺ (for theory / Corollary plots)
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg


ESTIMATOR_NAMES = ("pca", "whiten", "cca", "first_stage_ridge", "covariate_filter", "alignment_ridge", "projected_design_ridge",)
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


@dataclass(frozen=True)
class Result:
    beta_hat: np.ndarray
    score_map: np.ndarray  # A = Δ⁺ in β̂ = V_X A U_Wᵀ y


def truncated_svd(z, rank):
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    u, s, v = u[:, :rank], s[:rank], vt[:rank].T
    if s[-1] <= np.finfo(float).eps * max(z.shape) * s[0]:
        raise ValueError("retained_rank: prescribed rank is not numerically positive")
    return u, s, v


def left_inverse(matrix):
    """Moore-Penrose left inverse (full column rank)."""
    try:
        left, singular, right_t = linalg.svd(
            matrix, full_matrices=False, check_finite=False
        )
    except linalg.LinAlgError as error:
        raise ValueError("SVD failed in left_inverse") from error
    threshold = np.finfo(float).eps * max(matrix.shape) * singular[0]
    if matrix.shape[0] < matrix.shape[1] or singular[-1] <= threshold:
        raise ValueError("full column rank is required")
    return (right_t.T / singular) @ left.T


def spd_solve(matrix, rhs):
    """Solve A x = b for SPD A via Cholesky."""
    matrix = (matrix + matrix.T) / 2
    try:
        factor = linalg.cho_factor(matrix, lower=True, check_finite=False)
        solution = linalg.cho_solve(factor, rhs, check_finite=False)
    except linalg.LinAlgError as error:
        raise ValueError("positive definiteness failed") from error
    return solution


def fit(matrices, y, score_map):
    y = np.asarray(y, dtype=float)
    beta_hat = matrices.vx @ (score_map @ (matrices.uw.T @ y))
    return Result(beta_hat=beta_hat, score_map=score_map)


def make_matrices(z_x, z_w, k, l) -> Matrices:
    zx = np.asarray(z_x, dtype=float)
    zw = np.asarray(z_w, dtype=float)
    k, l = int(k), int(l)
    n, p = zx.shape
    q = zw.shape[1]
    if zw.shape[0] != n or not (1 <= k <= min(n, p) and k <= l <= min(n, q)):
        raise ValueError("need matching rows and ranks 1 <= k <= l within dimensions")
    ux, sx, vx = truncated_svd(zx, k)
    uw, sw, vw = truncated_svd(zw, l)
    m = uw.T @ ux
    left_inverse(m)  # check full-rank overlap
    return Matrices(n, p, q, k, l, ux, vx, uw, vw, sx, sw, m, m * sx)


def pca(matrices, y, penalty=0.0):
    A = left_inverse(matrices.design)
    return fit(matrices, y, A)


def whiten(matrices, y, penalty=0.0):
    A = left_inverse(matrices.m * matrices.sx[0])
    return fit(matrices, y, A)


def cca(matrices, y, penalty=0.0):
    Delta = (matrices.sw[0] / matrices.sw)[:, None] * matrices.m * matrices.sx[0]
    A = left_inverse(Delta)
    return fit(matrices, y, A)


def first_stage_ridge(matrices, y, penalty=0.1):
    shrink = matrices.sw**2 / (matrices.sw**2 + penalty * matrices.sw[0]**2)
    A = left_inverse(shrink[:, None] * matrices.design)
    return fit(matrices, y, A)


def covariate_filter(matrices, y, penalty=0.1):
    shrink = matrices.sx**2 / (matrices.sx**2 + penalty * matrices.sx[0]**2)
    A = shrink[:, None] * left_inverse(matrices.design)
    return fit(matrices, y, A)


def alignment_ridge(matrices, y, penalty=0.1):
    m = matrices.m
    A = spd_solve(m.T @ m + penalty * np.eye(matrices.k), m.T) / matrices.sx[:, None]
    return fit(matrices, y, A)


def projected_design_ridge(matrices, y, penalty=0.1):
    d = matrices.design
    A = spd_solve(
        d.T @ d + penalty * matrices.sx[0]**2 * np.eye(matrices.k),
        d.T,
    )
    return fit(matrices, y, A)


ESTIMATORS = dict(zip(
    ESTIMATOR_NAMES,
    (pca, whiten, cca, first_stage_ridge,
     covariate_filter, alignment_ridge, projected_design_ridge),
))