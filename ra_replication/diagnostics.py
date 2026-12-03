"""Map a draw to actual conditional risk and the paper's clean benchmark.

``diagnose_draw(draw, estimators)`` returns one flat record per method. The
benchmark uses the observed retained geometry and retained target; it is a
counterfactual diagnostic unless ``benchmark_assumptions_hold`` is true.
The actual conditional risk integrates only the independent outcome noise,
holding the saved clean factors and measurement errors fixed (Corollary 1).
"""

import numpy as np

from .estimators import estimator_from_prepared


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else float("nan")


def benchmark_risk(estimator, beta, sigma_eps):
    """Corollary 2(a): VSR, MSE/PCA, and the strict-improvement boundary.

    Arbitrary full-column-rank overlap is allowed. A threshold of infinity
    means no strict improvement; NaN means that VSR is undefined (zero target).
    This is the clean, mean-zero, isotropic-score benchmark, not the actual
    measurement-error/endogenous DGP risk.
    """
    p = estimator.prepared
    theta = p.vx.T @ np.asarray(beta)
    target_sq = float(theta @ theta)
    score = estimator.score_map
    pca = estimator_from_prepared(p, "pca").score_map
    gain = score @ p.design
    distortion = (gain - np.eye(p.k)) @ theta
    bias_sq = float(distortion @ distortion)
    noise_multiplier = float(np.sum(score**2))
    pca_multiplier = float(np.sum(pca**2))
    variance_ratio = noise_multiplier / pca_multiplier
    bias_fraction = _ratio(bias_sq, target_sq)
    vsr = _ratio(float(sigma_eps)**2 * pca_multiplier, target_sq)
    variance = float(sigma_eps)**2 * noise_multiplier
    mse = bias_sq + variance
    # Equality, including zero-penalty ridge, has no strict-improvement region.
    threshold = (bias_fraction / (1.0 - variance_ratio)
                 if variance_ratio < 1.0 - 1e-12 else float("inf"))
    if target_sq == 0:
        threshold = float("nan")
    return {
        "benchmark_vsr": vsr,
        "benchmark_target_sq": target_sq,
        "benchmark_bias_sq": bias_sq,
        "benchmark_variance": variance,
        "benchmark_mse": mse,
        "benchmark_mse_ratio": _ratio(mse, float(sigma_eps)**2 * pca_multiplier),
        "benchmark_bias_fraction": bias_fraction,
        "benchmark_variance_ratio": variance_ratio,
        "benchmark_threshold": float(threshold),
    }


def conditional_risk(draw, estimator):
    """Exact coefficient risk conditional on this draw's factors and errors.

    Uses the saved E[epsilon | factors] and diagonal Var(epsilon | factors).
    It retains endogenous conditional mean, heteroskedasticity, measurement
    error, and the target outside the estimated covariate space.
    """
    p = estimator.prepared
    theta = p.vx.T @ draw.beta
    outside = draw.beta - p.vx @ theta
    response_mean = draw.x @ draw.beta + draw.epsilon_mean
    retained_mean = estimator.score_map @ (p.uw.T @ response_mean)
    bias_sq = float(np.sum((retained_mean - theta)**2) + outside @ outside)
    response_map = estimator.score_map @ p.uw.T
    variance = float(np.sum(response_map**2 * np.asarray(draw.epsilon_variance)[None, :]))
    return {"conditional_bias_sq": bias_sq, "conditional_variance": variance,
            "conditional_mse": bias_sq + variance,
            "target_outside_retained_sq": float(outside @ outside)}


def directional_coordinates(prepared, beta, sigma_eps, tolerance=1e-8):
    """Corollary 2(b) coordinates, or explicitly identified matched surrogates.

    The exact condition is diagonal overlap in the *ordered spectral bases*,
    allowing harmless SVD signs. For a general overlap, sorting canonical
    correlations and pairing them with the spectral axes defines a surrogate,
    not the original DGP. The returned ``exact`` flag must be preserved.
    """
    p = prepared
    diagonal = np.zeros_like(p.m)
    diagonal[np.arange(p.k), np.arange(p.k)] = np.diag(p.m[:p.k])
    exact = bool(np.linalg.norm(p.m - diagonal) <= tolerance * max(np.linalg.norm(p.m), 1e-15))
    correlations = (np.abs(np.diag(p.m[:p.k])) if exact
                    else np.linalg.svd(p.m, compute_uv=False))
    theta = p.vx.T @ np.asarray(beta)
    rows = []
    for j in range(p.k):
        x, w = float(p.sx[j] / p.sx[0]), float(p.sw[j] / p.sw[0])
        denominator = float(p.sx[j]**2 * correlations[j]**2 * theta[j]**2)
        r = _ratio(float(sigma_eps)**2, denominator)
        rows.append({"direction": j + 1, "exact": exact, "x_ratio": x,
                     "w_ratio": w, "rho": float(correlations[j]), "r": r,
                     "pca_whiten_boundary": (1.0 - x) / (1.0 + x),
                     "whiten_cca_boundary": 2.0 / (x * (1.0 + w)) - 1.0})
    return rows


def _clean_geometry(draw):
    """Use the DGP's small clean factor scores when available."""
    if hasattr(draw, "clean_score_x") and hasattr(draw, "clean_score_w"):
        x, w = draw.clean_score_x, draw.clean_score_w
    else:
        x, w = draw.x, draw.w
    ux, sx, _ = np.linalg.svd(x, full_matrices=False)
    uw, sw, _ = np.linalg.svd(w, full_matrices=False)
    cc = np.linalg.svd(uw[:, :draw.l].T @ ux[:, :draw.k], compute_uv=False)
    return sx[:draw.k], sw[:draw.l], cc


def diagnose_draw(draw, estimators):
    """Return ``{method: flat_record}``, ready to merge into simulation CSVs.

    ``benchmark_vsr`` is shared, whereas conditional variance / target norm
    uses each rule's actual conditional variance. Finite-sample canonical
    correlations need not equal the population input ``rho``.
    """
    if not estimators:
        return {}
    p = next(iter(estimators.values())).prepared
    pca = estimators.get("pca", estimator_from_prepared(p, "pca"))
    pca_risk = conditional_risk(draw, pca)["conditional_mse"]
    observed_cc = np.linalg.svd(p.m, compute_uv=False)
    clean_sx, clean_sw, clean_cc = _clean_geometry(draw)
    retained_x = (p.ux * p.sx) @ p.vx.T
    theta = p.vx.T @ draw.beta
    outside = draw.beta - p.vx @ theta
    mu = p.uw.T @ draw.epsilon_mean
    omega = p.uw.T @ (np.asarray(draw.epsilon_variance)[:, None] * p.uw)
    clean_matches = np.allclose(draw.x, retained_x, atol=1e-9, rtol=1e-8)
    target_matches = np.linalg.norm(outside) <= 1e-8 * max(np.linalg.norm(draw.beta), 1e-15)
    mean_zero = np.linalg.norm(mu) <= 1e-8 * max(float(draw.sigma_eps), 1e-15)
    isotropic = np.allclose(omega, float(draw.sigma_eps)**2 * np.eye(p.l), atol=1e-10, rtol=1e-8)
    shared = {
        "design_mode": getattr(draw, "design_mode", "gaussian"),
        "alignment_definition": "retained SVD subspace overlap; no sample centering",
        "benchmark_assumptions_hold": bool(draw.sigma_eps > 0 and clean_matches and target_matches and mean_zero and isotropic),
        "benchmark_clean_retained_design": bool(clean_matches),
        "benchmark_retained_target": bool(target_matches),
        "benchmark_centered_scores": bool(mean_zero),
        "benchmark_isotropic_scores": bool(isotropic),
        "observed_sigma_x_min": float(p.sx[-1]),
        "observed_sigma_x_max": float(p.sx[0]),
        "observed_sigma_w_min": float(p.sw[-1]),
        "observed_sigma_w_max": float(p.sw[0]),
        "observed_canonical_min": float(observed_cc[-1]),
        "observed_canonical_max": float(observed_cc[0]),
        "clean_sigma_x_min": float(clean_sx[-1]),
        "clean_sigma_x_max": float(clean_sx[0]),
        "clean_sigma_w_min": float(clean_sw[-1]),
        "clean_sigma_w_max": float(clean_sw[0]),
        "clean_canonical_min": float(clean_cc[-1]),
        "clean_canonical_max": float(clean_cc[0]),
        "directional_exact": directional_coordinates(p, draw.beta, draw.sigma_eps)[0]["exact"],
    }
    # All individual correlations are scalar columns, usable in ordinary CSVs.
    shared.update({f"observed_canonical_{j+1}": float(v) for j, v in enumerate(observed_cc)})
    shared.update({f"clean_canonical_{j+1}": float(v) for j, v in enumerate(clean_cc)})
    rows = {}
    for name, estimator in estimators.items():
        actual = conditional_risk(draw, estimator)
        rows[name] = {**shared, **benchmark_risk(estimator, draw.beta, draw.sigma_eps), **actual,
                      "conditional_mse_ratio": _ratio(actual["conditional_mse"], pca_risk),
                      "conditional_variance_to_target": _ratio(actual["conditional_variance"], float(draw.beta @ draw.beta))}
    return rows
