"""Reproducible CPU benchmark on a designated training-scenario prefix only."""

from __future__ import annotations

import os
import platform
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy

from .core import (
    Bond,
    ZeroCurve,
    batch_portfolio_values,
    portfolio_value,
    prepare_portfolio,
    price_prepared,
)


def _settings(settings: dict) -> dict:
    required = {"portfolio_sizes", "scenario_count", "repetitions", "warmups", "seed", "atol", "rtol"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f"benchmark settings require exactly {sorted(required)}")
    for key in ("scenario_count", "repetitions", "warmups", "seed"):
        minimum = 1 if key in ("scenario_count", "repetitions") else 0
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    sizes = settings["portfolio_sizes"]
    if not isinstance(sizes, list) or not sizes:
        raise ValueError("portfolio_sizes must be a nonempty list")
    if any(isinstance(size, bool) or not isinstance(size, Integral) or size < 1 for size in sizes):
        raise ValueError("portfolio sizes must be positive integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("portfolio sizes must be unique")
    for key in ("atol", "rtol"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    return settings


def _environment() -> dict:
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.partition(":")[2].strip()
                break
    thread_names = (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    )
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {name: os.environ.get(name) for name in thread_names},
    }


def _timing_summary(samples: list[float]) -> dict:
    values = np.asarray(samples)
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "samples_seconds": samples,
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "iqr_seconds": float(q75 - q25),
    }


def _portfolio(size: int, curve: ZeroCurve, seed: int) -> list[Bond]:
    if curve.tenors[0] > 1 or curve.tenors[-1] < 1:
        raise ValueError("benchmark annual-coupon cashflows require curve support at year 1")
    max_maturity = min(10, int(np.floor(curve.tenors[-1])))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(size)]))
    maturities = rng.integers(1, max_maturity + 1, size=size)
    coupons = rng.uniform(0.01, 0.06, size=size)
    notionals = rng.uniform(100_000, 1_000_000, size=size)
    return [Bond(f"benchmark-{i}", int(maturities[i]), float(coupons[i]), float(notionals[i]))
            for i in range(size)]


def run_benchmark(curve: ZeroCurve, train_shocks: np.ndarray, settings: dict) -> dict:
    """Measure scalar, preparation, prepared repricing and batch end-to-end paths.

    Caller supplies training shocks, ordered chronologically.  Only its first
    scenario_count rows are used.  Data IO, portfolio generation and verification
    are outside timed regions.  Every path is warmed up; measured execution
    order is reproducibly shuffled within each repetition.
    """
    settings = _settings(settings)
    shocks = np.asarray(train_shocks, dtype=float)
    count = settings["scenario_count"]
    if shocks.ndim != 2 or shocks.shape[1] != len(curve.tenors) or shocks.shape[0] < count:
        raise ValueError("training shocks must contain at least scenario_count rows and one column per node")
    selected = np.array(shocks[:count], copy=True)
    if not np.all(np.isfinite(selected)):
        raise ValueError("selected training shocks must be finite")
    results = []
    order_rng = np.random.default_rng(settings["seed"])
    for size in settings["portfolio_sizes"]:
        bonds = _portfolio(size, curve, settings["seed"])
        prepared = prepare_portfolio(bonds, curve)

        def scalar():
            return np.array([portfolio_value(bonds, curve.shifted(row)) for row in selected])

        functions = {
            "scalar_end_to_end": scalar,
            "prepare": lambda: prepare_portfolio(bonds, curve),
            "prepared_reprice": lambda: price_prepared(prepared, selected),
            "batch_end_to_end": lambda: batch_portfolio_values(bonds, curve, selected),
        }
        reference = scalar()
        maximum_absolute_error = 0.0
        all_within_tolerance = True

        def check(values):
            nonlocal maximum_absolute_error, all_within_tolerance
            error = np.abs(values - reference)
            maximum_absolute_error = max(maximum_absolute_error, float(np.max(error)))
            all_within_tolerance = bool(all_within_tolerance and np.allclose(
                values, reference, atol=settings["atol"], rtol=settings["rtol"]
            ))

        check(price_prepared(prepared, selected))
        check(batch_portfolio_values(bonds, curve, selected))
        method_names = list(functions)
        for _ in range(settings["warmups"]):
            for name in order_rng.permutation(method_names):
                functions[str(name)]()
        timings = {name: [] for name in method_names}
        measured_orders = []
        for _ in range(settings["repetitions"]):
            order = [str(name) for name in order_rng.permutation(method_names)]
            measured_orders.append(order)
            for name in order:
                start = perf_counter_ns()
                value = functions[name]()
                elapsed = (perf_counter_ns() - start) * 1e-9
                timings[name].append(elapsed)
                if name != "prepare":
                    check(value)
        summaries = {name: _timing_summary(samples) for name, samples in timings.items()}
        scalar_median = summaries["scalar_end_to_end"]["median_seconds"]
        batch_median = summaries["batch_end_to_end"]["median_seconds"]
        prepared_median = summaries["prepared_reprice"]["median_seconds"]
        results.append({
            "portfolio_size": int(size),
            "aggregated_cashflow_times": len(prepared.times),
            "scenario_count": int(count),
            "total_face_usd": float(sum(bond.notional for bond in bonds)),
            "execution_orders": measured_orders,
            "timings": summaries,
            "speedup_scalar_over_batch_end_to_end": scalar_median / batch_median if batch_median else None,
            "speedup_scalar_over_prepared_reprice": scalar_median / prepared_median if prepared_median else None,
            "max_absolute_error_usd": maximum_absolute_error,
            "tolerance_passed": all_within_tolerance,
        })
    return {
        "settings": settings,
        "scenario_source": "first scenario_count rows of supplied training shocks; no evaluation rows used",
        "environment": _environment(),
        "methodology": {
            "clock": "perf_counter_ns wall time, reported in seconds",
            "excluded": ["data IO", "portfolio generation", "numeric comparisons"],
            "end_to_end": "each algorithm includes its own cashflow preparation and curve repricing",
            "prepared_reprice": "excludes reusable cashflow preparation; reported separately",
            "acceleration_scope": "same-currency fixed-cashflow aggregation plus NumPy scenario batching",
            "error_rule": "abs(batch-scalar) <= atol + rtol*abs(scalar), for every scenario",
            "portfolio_generation": "SeedSequence([seed, portfolio_size]); maturity uniform integer in curve-supported 1..10, coupon U(0.01,0.06), USD face U(100000,1000000)",
            "limitations": "local wall-time measurement, no CPU affinity or exclusive machine access; no claim about optional products or live trading throughput",
        },
        "cases": results,
        "all_tolerances_passed": all(case["tolerance_passed"] for case in results),
    }
