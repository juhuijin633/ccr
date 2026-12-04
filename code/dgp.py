"""
@ author: juhui 

Essential parameters that define a DGP for Y:
- x, w: clean (demeaned or demeaned-rescaled) embeddings
- oracle beta
- assumed k and l
- sigma_eps: structural outcome noise
- sigma_x, sigma_w: measurement-error std on X and W
- endogeneity: degree of endogeneity of eps with X (in [-1, 1])
- shared_error_rho: Corr(H_X, H_W) on shared coordinates (in [-1, 1])
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class DGP:
    x: np.ndarray
    w: np.ndarray
    beta: np.ndarray
    k: int
    l: int
    sigma_eps: float
    sigma_x: float  # measurement-error std on X
    sigma_w: float  # measurement-error std on W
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

        # SNR = mean(clean^2) / sigma^2
        self.snr_x = float(np.mean(self.x**2)) / self.sigma_x**2 if self.sigma_x > 0 else np.inf
        self.snr_w = float(np.mean(self.w**2)) / self.sigma_w**2 if self.sigma_w > 0 else np.inf

        self._uw, _, _ = np.linalg.svd(self.w, full_matrices=False)
        self._uw = self._uw[:, : self.l]

    def measurement_errors(self, rng):
        """H_X, H_W with Corr = shared_error_rho on the first min(p, q) columns."""
        n, p = self.x.shape
        q = self.w.shape[1]
        rho = self.shared_error_rho
        hx = self.sigma_x * rng.normal(size=(n, p))
        hw = self.sigma_w * rng.normal(size=(n, q))
        m = min(p, q)
        z1 = rng.normal(size=(n, m))
        z2 = rng.normal(size=(n, m))
        hx[:, :m] = self.sigma_x * z1
        hw[:, :m] = self.sigma_w * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2)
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
        eps *= self.sigma_eps / (np.sqrt(np.mean(eps**2)) + 1e-15)

        hx, hw = self.measurement_errors(rng)
        z_x = self.x + hx
        z_w = self.w + hw
        y = self.x @ self.beta + eps
        return z_x, z_w, y, self.beta
    
    
    
    
    