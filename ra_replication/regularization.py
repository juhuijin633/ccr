"""Fixed penalties or independent-pilot coefficient-MSE tuning for simulations.

The paper uses 0.1 for each regularized MSE estimator. Tuning below knows the
simulation's true beta: it is an oracle design exercise, not a feasible tuning
rule for real outcomes. Use independent pilot draws; freeze the choices before
the reported simulation. Outcome prediction CV is not an IV coefficient-loss
criterion when the covariates are endogenous.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .estimators import (REGULARIZED_METHODS, NumericalFailure, _penalty,
                         estimator_from_prepared, prepare)


@dataclass(frozen=True)
class TuningResult:
    """Chosen dimensionless penalties and per-candidate pilot loss records."""

    penalties: dict[str, float]
    scores: list[dict]
    replications: int


def _field(draw, name):
    return draw[name] if isinstance(draw, Mapping) else getattr(draw, name)


def select_regularization(pilot_draws, k, l, grid=(0.0, 0.01, 0.1, 1.0),
                          methods=REGULARIZED_METHODS) -> TuningResult:
    """Choose each rule's penalty by mean ||beta_hat-beta||^2 on pilot draws.

    Each draw has ``z_x, z_w, y, beta`` attributes (or dictionary entries).
    ``grid`` is a shared iterable or a mapping from method to its own iterable.
    All candidates use identical pilot datasets. A candidate with any numerical
    failure has infinite score; if every candidate fails, raise NumericalFailure.
    Ties select the smaller penalty. Rank choices k,l remain fixed.
    """
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or any(
            name not in REGULARIZED_METHODS for name in methods):
        raise ValueError("methods must be distinct regularized estimator names")
    if isinstance(grid, Mapping):
        if set(grid) != set(methods):
            raise ValueError("a grid mapping must contain exactly the requested methods")
        grids = {name: sorted(set(_penalty(value) for value in grid[name])) for name in methods}
    else:
        shared = sorted(set(_penalty(value) for value in grid))
        grids = {name: shared for name in methods}
    if any(not values for values in grids.values()):
        raise ValueError("each penalty grid must be nonempty")
    losses = {(name, value): [] for name in methods for value in grids[name]}
    failures = {candidate: 0 for candidate in losses}
    replications = 0
    for draw in pilot_draws:
        replications += 1
        zx, zw, y = (_field(draw, name) for name in ("z_x", "z_w", "y"))
        beta = np.asarray(_field(draw, "beta"), dtype=float)
        if beta.ndim != 1 or not np.all(np.isfinite(beta)) or beta.shape != (np.shape(zx)[1],):
            raise ValueError("pilot beta must be finite and match the number of X columns")
        try:
            prepared = prepare(zx, zw, k, l)
        except NumericalFailure:
            for candidate in losses:
                failures[candidate] += 1
            continue
        for candidate in losses:
            name, value = candidate
            try:
                estimate = estimator_from_prepared(prepared, name, value).fit(y)
                loss = float(np.sum((estimate - beta)**2))
                if not np.isfinite(loss):
                    raise NumericalFailure("nonfinite", "nonfinite pilot loss")
                losses[candidate].append(loss)
            except NumericalFailure:
                failures[candidate] += 1
    if replications == 0:
        raise ValueError("pilot_draws must contain at least one draw")
    scores = []
    choices = {}
    for name in methods:
        candidates = []
        for value in grids[name]:
            candidate = (name, value)
            mse = float(np.mean(losses[candidate])) if failures[candidate] == 0 else float("inf")
            scores.append({"method": name, "penalty": value, "mse": mse,
                           "n_valid": len(losses[candidate]), "n_failed": failures[candidate],
                           "replications": replications})
            candidates.append((mse, value))
        mse, value = min(candidates)
        if not np.isfinite(mse):
            raise NumericalFailure("tuning_failure", f"all penalty candidates failed for {name}")
        choices[name] = value
    return TuningResult(choices, scores, replications)
