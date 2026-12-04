"""
@ author: juhui

Essential parameters that define a DGP for Y:
- x, w: clean (demeaned or demeaned-rescaled) embeddings
- oracle beta
- assumed k and l
- sigma_eps_y: structural outcome noise
- sigma_eps_x, sigma_eps_w: measurement-error std on X and W
- endogeneity: degree of endogeneity of eps with X (in [-1, 1])
- shared_error_rho: Corr(H_X, H_W) on shared coordinates (in [-1, 1])

Derived:
- snr_x, snr_w
- B = ||beta||_2
- sigma_k = σ_k(X), sigma_l = σ_ℓ(W)
- c_k = k-th (smallest retained) canonical correlation
"""

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class DGP:
    x: np.ndarray
    w: np.ndarray
    beta: np.ndarray
    k: int
    l: int
    sigma_eps_y: float
    sigma_eps_x: float
    sigma_eps_w: float
    endogeneity: float = 0.0  # in [-1, 1]
    shared_error_rho: float = 0.0  # Corr(H_X, H_W); in [-1, 1]

    def __post_init__(self):
        if not (-1.0 <= self.endogeneity <= 1.0):
            raise ValueError("endogeneity must be in [-1, 1]")
        if not (-1.0 <= self.shared_error_rho <= 1.0):
            raise ValueError("shared_error_rho must be in [-1, 1]")
        if self.k > self.l:
            raise ValueError("require k <= l")
        if len(self.x) != len(self.w):
            raise ValueError("x and w must have the same number of rows")
        if self.beta.shape != (self.x.shape[1],):
            raise ValueError("beta must have length p = x.shape[1]")

        self.snr_x = (
            float(np.mean(self.x**2)) / self.sigma_eps_x**2
            if self.sigma_eps_x > 0 else np.inf
        )
        self.snr_w = (
            float(np.mean(self.w**2)) / self.sigma_eps_w**2
            if self.sigma_eps_w > 0 else np.inf
        )

        self.B = float(np.linalg.norm(self.beta))
        ux, sx, _ = np.linalg.svd(self.x, full_matrices=False)
        uw, sw, _ = np.linalg.svd(self.w, full_matrices=False)
        self.sigma_k = float(sx[self.k - 1])
        self.sigma_l = float(sw[self.l - 1])
        self.canonical_correlations = np.linalg.svd(
            uw[:, : self.l].T @ ux[:, : self.k], compute_uv=False
        )
        self.c_k = float(self.canonical_correlations[self.k - 1])

        self._uw = uw[:, : self.l]

    def measurement_errors(self, rng):
        n, p = self.x.shape
        q = self.w.shape[1]
        rho = self.shared_error_rho
        hx = self.sigma_eps_x * rng.normal(size=(n, p))
        hw = self.sigma_eps_w * rng.normal(size=(n, q))
        m = min(p, q)
        z1 = rng.normal(size=(n, m))
        z2 = rng.normal(size=(n, m))
        hx[:, :m] = self.sigma_eps_x * z1
        hw[:, :m] = self.sigma_eps_w * (
            rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2
        )
        return hx, hw

    def sample(self, rng):
        n = len(self.x)
        c = self.endogeneity
        e = rng.normal(size=n)

        r = self.x @ self.beta
        r = r - self._uw @ (self._uw.T @ r)
        r = r / (np.linalg.norm(r) + 1e-15)

        eps = c * r + np.sqrt(max(0.0, 1.0 - c * c)) * e
        eps = eps - self._uw @ (self._uw.T @ eps)
        eps *= self.sigma_eps_y / (np.sqrt(np.mean(eps**2)) + 1e-15)

        hx, hw = self.measurement_errors(rng)
        z_x = self.x + hx
        z_w = self.w + hw
        y = self.x @ self.beta + eps
        return z_x, z_w, y, self.beta


def process_embeddings(x, name):
    x = np.asarray(x, dtype=float)
    if name == "demean":
        return x - x.mean(axis=0, keepdims=True)
    if name == "demean_rescale":
        x = x - x.mean(axis=0, keepdims=True)
        sd = x.std(axis=0, ddof=1, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        return x / sd
    raise ValueError(f"unknown processing: {name}")


def load_block(path, prefix):
    df = pl.read_parquet(path).filter(pl.col("period") == 0)
    cols = [c for c in df.columns if c.startswith(prefix)]
    return df.select(cols).to_numpy()


def truncate(M, rank):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vt[:rank]