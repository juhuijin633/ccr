"""Paired Monte Carlo evaluation, summaries, and reproducible CSV output.

Called by run_simulations.py and the notebook for one parameter setting.
``run_simulation`` draws one dataset per replication and fits every estimator
to that same dataset. The loss is squared Euclidean coefficient error (not
divided by p). Failed fits remain in the records and are counted explicitly.
"""

from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from .diagnostics import diagnose_draw
from .estimators import (METHODS, NumericalFailure, estimator_from_prepared,
                         prepare, resolve_penalties)


@dataclass
class SimulationResult:
    """CSV-ready records plus one retained draw for the separate figure module."""

    draws: list[dict]
    summary: list[dict]
    config: dict
    representative_draw: object | None
    representative_estimators: dict


def _integer(value, name, minimum):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def replication_rng(seed, replication):
    """Independent evaluation stream indexed by replication, stable under extension.

    Stream tag 1 is reserved here for evaluation. Use a different seed or
    stream tag for pilot tuning; never tune on these evaluation outcomes.
    """
    seed = _integer(seed, "seed", 0)
    replication = _integer(replication, "replication", 0)
    return np.random.default_rng(np.random.SeedSequence([seed, replication, 1]))


def _available_cpus():
    count = (getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, count)


def resolve_workers(workers, replications):
    """Resolve a positive worker count or 'auto', capped by CPUs and draws.

    Auto uses at most four threads and leaves one CPU free where possible.
    Each thread needs memory for its own noisy draw and matrix decompositions.
    """
    replications = _integer(replications, "replications", 1)
    if isinstance(workers, str):
        workers = workers.strip()
        if workers != "auto":
            try:
                workers = int(workers)
            except ValueError as error:
                raise ValueError("workers must be 'auto' or a positive integer") from error
    cpus = _available_cpus()
    requested = min(4, max(1, cpus - 1)) if workers == "auto" else _integer(workers, "workers", 1)
    return min(requested, cpus, replications)


def _mcse(values):
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


def _ratio(numerator, denominator):
    """Ratio of paired means and its paired delta-method Monte Carlo SE."""
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    if len(numerator) == 0 or float(np.mean(denominator)) <= 0:
        return np.nan, np.nan
    mean_denominator = float(np.mean(denominator))
    ratio = float(np.mean(numerator) / mean_denominator)
    mcse = _mcse((numerator - ratio * denominator) / mean_denominator)
    return ratio, mcse


def summarize(draws, replications, penalties=None):
    """Summarize paired draws without hiding numerical failures.

    ``mse`` and ``mse_ratio`` require every requested fit to succeed. The
    explicitly named ``valid_mse`` and ``paired_valid_mse_ratio`` describe
    successful subsets and must be read with their counts. Ratio uncertainty
    uses paired draws, accounting for their common simulated data.
    """
    replications = _integer(replications, "replications", 1)
    penalties = resolve_penalties(penalties)
    by_method = {name: {} for name in METHODS}
    for row in draws:
        name, replication = row["method"], row["replication"]
        if name not in by_method or replication in by_method[name]:
            raise ValueError("draws contain unknown methods or duplicate replications")
        by_method[name][replication] = row
    expected = set(range(replications))
    if any(set(rows) != expected for rows in by_method.values()):
        raise ValueError("draws must include every method and requested replication")
    summaries = []
    for name in METHODS:
        rows = [by_method[name][r] for r in range(replications)]
        valid = [row for row in rows if row["status"] == "ok"
                 and np.isfinite(row["squared_error"])]
        losses = [row["squared_error"] for row in valid]
        valid_mse = float(np.mean(losses)) if losses else np.nan
        paired = [(row, by_method["pca"][row["replication"]]) for row in valid
                  if by_method["pca"][row["replication"]]["status"] == "ok"
                  and np.isfinite(by_method["pca"][row["replication"]]["squared_error"])]
        ratio, ratio_mcse = _ratio([r["squared_error"] for r, _ in paired],
                                  [p["squared_error"] for _, p in paired])
        complete = len(valid) == replications
        paired_complete = len(paired) == replications
        summary = {
            "method": name, "penalty": penalties.get(name, 0.0),
            "replications": replications, "valid_fits": len(valid),
            "failures": replications - len(valid),
            "mse": valid_mse if complete else np.nan,
            "mse_mcse": _mcse(losses) if complete else np.nan,
            "valid_mse": valid_mse, "valid_mse_mcse": _mcse(losses),
            "mse_ratio": ratio if paired_complete else np.nan,
            "mse_ratio_mcse": ratio_mcse if paired_complete else np.nan,
            "paired_valid_count": len(paired),
            "paired_valid_mse_ratio": ratio,
            "paired_valid_mse_ratio_mcse": ratio_mcse,
        }
        excluded = {"replication", "seed", "penalty", "squared_error"}
        numeric = {key for row in rows for key, value in row.items()
                   if key not in excluded and isinstance(value, (int, float, bool, np.number))}
        for key in sorted(numeric):
            values = [float(row[key]) for row in rows
                      if key in row and np.isfinite(row[key])]
            summary[f"mean_{key}"] = float(np.mean(values)) if values else np.nan
        # These compare averages over the DGP. Averaging draw-specific risk
        # ratios would instead overweight draws with a small PCA denominator.
        for field in ("benchmark_mse", "conditional_mse"):
            usable = [(row, pca) for row, pca in paired
                      if np.isfinite(row.get(field, np.nan))
                      and np.isfinite(pca.get(field, np.nan))]
            risk_ratio, _ = _ratio([row[field] for row, _ in usable],
                                   [pca[field] for _, pca in usable])
            summary[f"{field}_ratio"] = risk_ratio if len(usable) == replications else np.nan
            summary[f"{field}_paired_count"] = len(usable)
        summaries.append(summary)
    return summaries


def _provenance(dgp, replications, seed, penalties):
    directory = Path(__file__).resolve().parent
    sources = (list(directory.glob("*.py")) + list(directory.glob("*.ipynb"))
               + list(directory.glob("requirements.txt")))
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "matplotlib"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {
        "dgp": dgp.metadata(), "replications": replications, "seed": seed,
        "rng": "numpy.default_rng(SeedSequence([seed, replication, 1]))",
        "penalties": penalties, "versions": versions,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(sources)},
        "loss": "sum((beta_hat - beta)**2); no division by p",
        "failure_policy": "Failed fits are retained; full-sample MSE and ratio are undefined if incomplete.",
        "ratio": "Ratio of paired mean losses, not mean of draw-specific ratios.",
        "diagnostics": "Corollary 2 benchmark and actual DGP conditional risk are distinct.",
    }


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_results(result, dgp, output_dir):
    """Write CSVs, configuration, and the calibrated geometry to a new directory.

    The geometry file includes every DGP ndarray attribute (loadings, spectra,
    target, and alignment). Embedding mode saves the clean baseline and rotation
    maps once; design-1 realized X and shared disturbance means vary by draw.
    It does not save large per-replication observed datasets.
    """
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output_dir must be new or empty; use a separate directory for each run")
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "draws.csv", result.draws)
    _write_csv(output / "summary.csv", result.summary)
    (output / "config.json").write_text(
        json.dumps(result.config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    arrays = {key: value for key, value in vars(dgp).items() if isinstance(value, np.ndarray)}
    np.savez_compressed(output / "geometry.npz", **arrays)


def _prepare_estimators(draw, penalties):
    estimators, failures = {}, {}
    try:
        prepared = prepare(draw.z_x, draw.z_w, draw.k, draw.l)
    except NumericalFailure as error:
        return {}, {name: error for name in METHODS}
    for name in METHODS:
        try:
            estimators[name] = estimator_from_prepared(prepared, name, penalties.get(name, 0.0))
        except NumericalFailure as error:
            failures[name] = error
    return estimators, failures


def _run_replication(dgp, replication, seed, penalties):
    """One independent draw; return small records, not the large data matrices."""
    draw = dgp.sample(replication_rng(seed, replication))
    estimators, failures = _prepare_estimators(draw, penalties)
    complete = len(estimators) == len(METHODS)
    diagnostic_status = "ok"
    try:
        diagnostics = diagnose_draw(draw, estimators) if "pca" in estimators else {}
    except NumericalFailure as error:
        diagnostics = {}
        diagnostic_status = error.code
    records = []
    for name in METHODS:
        row = {"replication": replication, "seed": seed, "method": name,
               "penalty": penalties.get(name, 0.0), "status": "ok",
               "failure_message": "", "squared_error": np.nan,
               "diagnostic_status": diagnostic_status if name in diagnostics else "unavailable"}
        row.update(diagnostics.get(name, {}))
        if name not in failures:
            try:
                estimate = estimators[name].fit(draw.y)
                row["squared_error"] = float(np.sum((estimate - draw.beta)**2))
                if not np.isfinite(row["squared_error"]):
                    raise NumericalFailure("nonfinite", "coefficient loss is not finite")
            except NumericalFailure as error:
                failures[name] = error
        if name in failures:
            row.update(status=failures[name].code, failure_message=str(failures[name]),
                       squared_error=np.nan)
        records.append(row)
    return records, complete


def _parallel_replications(dgp, replications, seed, penalties, workers):
    """Bound outstanding work and restore replication order before aggregation."""
    results = [None] * replications
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ccr") as pool:
        pending, next_replication = {}, 0
        while next_replication < replications or pending:
            while next_replication < replications and len(pending) < 2 * workers:
                future = pool.submit(_run_replication, dgp, next_replication, seed, penalties)
                pending[future] = next_replication
                next_replication += 1
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                results[pending.pop(future)] = future.result()
    return results


def run_simulation(dgp, replications=100, seed=20261104, penalties=None,
                   output_dir=None, workers=1) -> SimulationResult:
    """Run paired coefficient-MSE comparisons, optionally across worker threads.

    ``workers=1`` is serial; an integer or ``'auto'`` enables parallel draws.
    NumPy/SciPy perform the expensive linear algebra outside the Python GIL.
    Threads share the design geometry; each owns its RNG and generated draw.
    Requests a process-wide thread limit of one for libraries supported by
    threadpoolctl, avoiding nested numerical parallelism where supported.
    Increasing workers uses more memory and may not speed up small experiments.

    Penalties are fixed before drawing evaluation outcomes. To tune them, use
    ``select_regularization`` on independent pilot draws and pass its choices.
    Seeds, result order, and representative draw do not depend on worker count.
    Earlier draws are preserved when ``replications`` is increased.
    """
    replications = _integer(replications, "replications", 1)
    seed = _integer(seed, "seed", 0)
    worker_count = resolve_workers(workers, replications)
    penalties = resolve_penalties(penalties)
    if output_dir is not None:
        output = Path(output_dir)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("output_dir must be new or empty; use a separate directory for each run")
    # threadpool_limits is process-global: enter once in the parent, never
    # independently inside worker tasks, which could restore conflicting limits.
    with threadpool_limits(limits=1):
        if worker_count == 1:
            results = [_run_replication(dgp, r, seed, penalties) for r in range(replications)]
        else:
            results = _parallel_replications(dgp, replications, seed, penalties, worker_count)
        records = [row for rows, _ in results for row in rows]
        representative_draw, representative_estimators = None, {}
        first_complete = next((r for r, (_, complete) in enumerate(results) if complete), None)
        if first_complete is not None:
            # Regenerate only this draw; workers never retain/return every large
            # noisy matrix merely to choose one representative for plotting.
            representative_draw = dgp.sample(replication_rng(seed, first_complete))
            representative_estimators, _ = _prepare_estimators(representative_draw, penalties)
        config = _provenance(dgp, replications, seed, penalties)
        config["runtime"] = {
            "requested_workers": int(workers) if isinstance(workers, np.integer) else workers,
            "workers": worker_count,
            "backend": "threads" if worker_count > 1 else "serial",
            "requested_blas_threads": 1,
        }
        result = SimulationResult(records, summarize(records, replications, penalties), config,
                                  representative_draw, representative_estimators)
    if output_dir is not None:
        save_results(result, dgp, output_dir)
    return result
