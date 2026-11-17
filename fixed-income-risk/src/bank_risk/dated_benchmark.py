"""Same-output benchmarks for heterogeneous dated contracts and full quote risk.

This module never reads or rewrites the earlier annual benchmark/report. The
public entry returns one JSON-safe result for the caller's canonical store.
Independent, fixed-module subprocesses measure per-path peak process RSS.
"""

from __future__ import annotations

import calendar
import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import date
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import QuantLib as ql
import scipy

from . import __version__
from .compiled import (
    _quote_curve_grid,
    compile_dated_portfolio,
    quote_risk_compiled,
    reprice_compiled,
)
from .core import BP, ZeroCurve
from .dated import DateCurve, DatedBond, parse_date, settlement_date, value_dated_bond
from .quote_risk import quote_risk
from .treasury import build_par_curve

_KEYS = {
    "benchmark_id", "reference_date", "settlement_days", "portfolio_sizes", "scenario_count",
    "repetitions", "warmups", "seed", "scenario_shock_bps", "risk_bump_bps", "chunk_size",
    "value_atol", "value_rtol", "risk_atol", "risk_rtol", "jacobian_atol", "jacobian_rtol",
    "par_rates",
}
_VALUE_FIELDS = {
    "dirty_values": "dirty_value", "clean_values": "clean_value", "valuation_pv": "valuation_pv",
    "dirty_prices": "dirty_price", "clean_prices": "clean_price",
}
_RISK_FIELDS = {"dirty_values", "quote_dv01", "quote_parallel_dv01", "zero_jacobian",
                "analytic_zero_dv01", "chain_quote_dv01"}
_MEMORY_METHODS = ("scalar_scenarios", "compiled_scenarios_end_to_end",
                   "scalar_quote_risk", "compiled_quote_risk_end_to_end")


def _settings(config: dict) -> dict:
    if not isinstance(config, dict) or set(config) != _KEYS:
        raise ValueError(f"dated benchmark config requires exactly {sorted(_KEYS)}")
    if not isinstance(config["benchmark_id"], str) or not config["benchmark_id"].strip():
        raise ValueError("benchmark_id must be a nonempty string")
    for key in ("settlement_days", "scenario_count", "repetitions", "warmups", "seed", "chunk_size"):
        value = config[key]
        minimum = 0 if key in {"settlement_days", "warmups", "seed"} else 1
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    reference = parse_date(config["reference_date"])
    settlement_date(reference, config["settlement_days"])
    if not 1903 <= reference.year <= 2191:
        raise ValueError("benchmark reference year must allow two past and eight future years")
    sizes = config["portfolio_sizes"]
    if (not isinstance(sizes, list) or not sizes
            or any(isinstance(size, bool) or not isinstance(size, Integral) or not 1 <= size <= 500
                   for size in sizes) or len(set(sizes)) != len(sizes)):
        raise ValueError("portfolio_sizes must be unique integers in 1..500")
    for key in ("scenario_shock_bps", "risk_bump_bps", "value_atol", "value_rtol",
                "risk_atol", "risk_rtol", "jacobian_atol", "jacobian_rtol"):
        value = config[key]
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["risk_bump_bps"] <= 0 or config["risk_bump_bps"] * BP == 0:
        raise ValueError("risk_bump_bps must be a representable positive step")
    build_par_curve(config["par_rates"])
    # Detach all nested settings from a caller that could mutate them mid-run.
    return copy.deepcopy(config)


def _portfolio(size: int, reference: date, seed: int) -> list[DatedBond]:
    """Sample distinct maturity/coupon calendars, with explicit month-end cases."""
    candidates = []
    for year in range(reference.year + 1, reference.year + 9):
        for month in range(1, 13):
            last = calendar.monthrange(year, month)[1]
            for day in (1, 5, 10, 15, 20, 25, last):
                candidates.append((date(year, month, day), day == last))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(size)]))
    leap_year = next(year for year in range(reference.year + 1, reference.year + 9)
                     if calendar.isleap(year))
    fixed = [(date(leap_year, 2, 29), True),
             (date(reference.year + 3, 11, 15), False),
             (date(reference.year + 4, 8, 31), True)]
    remaining = [item for item in candidates if item not in fixed]
    selection = fixed[:size]
    if size > len(selection):
        chosen = rng.choice(len(remaining), size=size - len(selection), replace=False)
        selection.extend(remaining[int(index)] for index in chosen)
    bonds = []
    for index, (maturity, month_end) in enumerate(selection):
        start_year = reference.year - 2
        last_start = calendar.monthrange(start_year, maturity.month)[1]
        start_day = last_start if month_end else min(maturity.day, last_start)
        start = date(start_year, maturity.month, start_day)
        bonds.append(DatedBond(
            f"dated-benchmark-{index}", start, maturity,
            float(rng.uniform(.01, .06)), float(rng.uniform(100_000, 1_000_000)), month_end,
        ))
    return bonds


def _case_inputs(settings: dict, size: int):
    reference = parse_date(settings["reference_date"])
    settlement = settlement_date(reference, settings["settlement_days"])
    bonds = _portfolio(size, reference, settings["seed"])
    zero, _ = build_par_curve(settings["par_rates"])
    rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], size, 32]))
    shocks = rng.uniform(-settings["scenario_shock_bps"], settings["scenario_shock_bps"],
                         (settings["scenario_count"], len(zero.tenors)))
    shocks[0] = 0
    if len(shocks) > 1:
        shocks[1] = settings["scenario_shock_bps"]
    if len(shocks) > 2:
        shocks[2] = -settings["scenario_shock_bps"]
    return bonds, reference, settlement, zero, np.asarray(zero.rates) + shocks * BP


def _scalar_prices(bonds, reference, settlement, tenors, rows):
    fields = {key: [] for key in _VALUE_FIELDS}
    factors, accruals = [], None
    for rates in rows:
        curve = DateCurve(reference, ZeroCurve(tenors, rates))
        values = [value_dated_bond(bond, curve, settlement) for bond in bonds]
        for key, source in _VALUE_FIELDS.items():
            fields[key].append([value[source] for value in values])
        factors.append(values[0]["settlement_discount_factor"])
        accruals = np.array([value["accrued_interest"] for value in values])
    return {**{key: np.asarray(value) for key, value in fields.items()},
            "accrued_interest": accruals, "settlement_discount_factors": np.asarray(factors)}


def _timing_summary(samples):
    return {
        "samples_seconds": samples, "median_seconds": float(np.median(samples)),
        "min_seconds": min(samples), "max_seconds": max(samples),
        "iqr_seconds": float(np.percentile(samples, 75) - np.percentile(samples, 25)),
    }


def _check_array(actual, reference, atol, rtol, label, checks):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape or not np.all(np.isfinite(actual)):
        raise ValueError(f"dated benchmark equivalence failed for {label}: shape/finite values")
    error = np.abs(actual - reference)
    tolerance = atol + rtol * np.abs(reference)
    if not np.all(error <= tolerance):
        raise ValueError(f"dated benchmark equivalence failed for {label}: "
                         f"max error {float(np.max(error))}")
    ratio = np.divide(error, tolerance, out=np.zeros_like(error), where=tolerance > 0)
    record = checks.setdefault(label, {"max_absolute_error": 0.0, "max_tolerance_ratio": 0.0,
                                       "atol": atol, "rtol": rtol})
    record["max_absolute_error"] = max(record["max_absolute_error"], float(np.max(error)))
    record["max_tolerance_ratio"] = max(record["max_tolerance_ratio"], float(np.max(ratio)))


def _check_values(actual, reference, settings, label, checks):
    if set(actual) != set(reference):
        raise ValueError("compiled value output keys differ from scalar reference")
    for field in reference:
        prefix = "jacobian" if field == "settlement_discount_factors" else "value"
        _check_array(actual[field], reference[field], settings[f"{prefix}_atol"],
                     settings[f"{prefix}_rtol"], f"{label}.{field}", checks)


def _check_risk(actual, reference, settings, label, checks):
    if set(actual) != set(reference):
        raise ValueError("compiled quote-risk keys differ from complete scalar reference")
    for field in _RISK_FIELDS:
        prefix = "jacobian" if field == "zero_jacobian" else (
            "value" if field == "dirty_values" else "risk")
        _check_array(actual[field], reference[field], settings[f"{prefix}_atol"],
                     settings[f"{prefix}_rtol"], f"{label}.{field}", checks)
    for field in set(reference) - _RISK_FIELDS:
        if actual[field] != reference[field]:
            raise ValueError(f"compiled quote-risk metadata differs for {field}")


def _array_bytes(result) -> int:
    storages = {}
    if isinstance(result, dict):
        values = result.values()
    else:
        values = [result]
    for value in values:
        if isinstance(value, np.ndarray):
            storage = value
            while isinstance(storage.base, np.ndarray):
                storage = storage.base
            if isinstance(storage.base, bytes):
                storages[id(storage.base)] = len(storage.base)
            else:
                storages[id(storage)] = storage.nbytes
    return sum(storages.values())


def _rss_bytes() -> int:
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _run_memory_child(payload: dict) -> dict:
    method = payload["method"]
    if method not in _MEMORY_METHODS:
        raise ValueError("unregistered benchmark memory method")
    settings = _settings(payload["settings"])
    size = payload["portfolio_size"]
    if size not in settings["portfolio_sizes"]:
        raise ValueError("memory probe size must be in the protocol")
    bonds, reference, settlement, zero, rows = _case_inputs(settings, size)
    baseline = _rss_bytes()
    compiled = None
    if method == "scalar_scenarios":
        result = _scalar_prices(bonds, reference, settlement, zero.tenors, rows)
    elif method == "scalar_quote_risk":
        result = quote_risk(bonds, reference, settlement, settings["par_rates"],
                            bump_bps=settings["risk_bump_bps"])
    else:
        compiled = compile_dated_portfolio(bonds, reference, settlement, zero.tenors)
        if method == "compiled_scenarios_end_to_end":
            result = reprice_compiled(compiled, rows, chunk_size=settings["chunk_size"])
        else:
            result = quote_risk_compiled(compiled, settings["par_rates"],
                                         bump_bps=settings["risk_bump_bps"])
    peak = _rss_bytes()
    return {
        "method": method, "pid": os.getpid(), "peak_rss_bytes": peak,
        "baseline_peak_rss_bytes": baseline, "peak_rss_growth_bytes": max(0, peak - baseline),
        "compiled_array_bytes": compiled.array_bytes if compiled is not None else 0,
        "returned_array_storage_bytes": _array_bytes(result),
    }


def _memory_probe(settings: dict, size: int, method: str) -> dict:
    payload = {"settings": settings, "portfolio_size": size, "method": method}
    completed = subprocess.run(
        [sys.executable, "-m", "bank_risk.dated_benchmark", "--memory-probe"],
        input=json.dumps(payload, allow_nan=False), text=True, capture_output=True,
        timeout=180, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"isolated RSS probe failed for {method}: {completed.stderr[-1000:]}")
    try:
        result = json.loads(completed.stdout)
    except ValueError as exc:
        raise RuntimeError("isolated RSS probe returned invalid JSON") from exc
    if result.get("method") != method or not isinstance(result.get("peak_rss_bytes"), int):
        raise RuntimeError("isolated RSS probe returned inconsistent metadata")
    return result


def _environment() -> dict:
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.partition(":")[2].strip()
                break
    threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
    return {
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "quantlib_version": ql.__version__,
        "platform": platform.platform(), "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {key: os.environ.get(key) for key in threads},
    }


def run_dated_benchmark(config: dict) -> dict:
    """Validate equal outputs, then time pricing/risk and isolate peak-RSS probes.

    Portfolio generation, base input construction and comparisons are outside
    timings. Every end-to-end compiled path includes contract compilation; every
    quote-risk path performs 25 complete bootstraps and all reference diagnostics.
    Numerical failure raises before any result can be published by the caller.
    """
    settings = _settings(config)
    order_rng = np.random.default_rng(settings["seed"])
    cases = []
    for size in settings["portfolio_sizes"]:
        bonds, reference, settlement, zero, rows = _case_inputs(settings, size)

        def prepare():
            return compile_dated_portfolio(bonds, reference, settlement, zero.tenors)

        compiled = prepare()
        functions = {
            "scalar_scenarios": lambda: _scalar_prices(bonds, reference, settlement, zero.tenors, rows),
            "prepare": prepare,
            "prepared_scenarios": lambda: reprice_compiled(compiled, rows, chunk_size=settings["chunk_size"]),
            "compiled_scenarios_end_to_end": lambda: reprice_compiled(
                prepare(), rows, chunk_size=settings["chunk_size"]),
            "quote_calibration_only": lambda: _quote_curve_grid(
                settings["par_rates"], bump_bps=settings["risk_bump_bps"]),
            "scalar_quote_risk": lambda: quote_risk(
                bonds, reference, settlement, settings["par_rates"], bump_bps=settings["risk_bump_bps"]),
            "prepared_quote_risk": lambda: quote_risk_compiled(
                compiled, settings["par_rates"], bump_bps=settings["risk_bump_bps"]),
            "compiled_quote_risk_end_to_end": lambda: quote_risk_compiled(
                prepare(), settings["par_rates"], bump_bps=settings["risk_bump_bps"]),
        }
        reference_values = functions["scalar_scenarios"]()
        reference_risk = functions["scalar_quote_risk"]()
        checks = {}

        def verify(name, result):
            if name in {"scalar_scenarios", "prepared_scenarios", "compiled_scenarios_end_to_end"}:
                _check_values(result, reference_values, settings, name, checks)
            elif name in {"scalar_quote_risk", "prepared_quote_risk", "compiled_quote_risk_end_to_end"}:
                _check_risk(result, reference_risk, settings, name, checks)
            elif name == "quote_calibration_only":
                if len(result["curves"]) != reference_risk["calibration_count"]:
                    raise ValueError("calibration-only timing differs from full risk calibration count")

        for name in functions:
            verify(name, functions[name]())
        names = list(functions)
        for _ in range(settings["warmups"]):
            for name in order_rng.permutation(names):
                functions[str(name)]()
        samples = {name: [] for name in names}
        orders = []
        for _ in range(settings["repetitions"]):
            order = [str(name) for name in order_rng.permutation(names)]
            orders.append(order)
            for name in order:
                start = perf_counter_ns()
                result = functions[name]()
                elapsed = (perf_counter_ns() - start) * 1e-9
                samples[name].append(elapsed)
                verify(name, result)
        timings = {name: _timing_summary(values) for name, values in samples.items()}

        def speedup(scalar, accelerated):
            denominator = timings[accelerated]["median_seconds"]
            return timings[scalar]["median_seconds"] / denominator if denominator else None

        contracts = [{
            "name": bond.name, "dated_date": bond.dated_date.isoformat(),
            "maturity_date": bond.maturity_date.isoformat(), "coupon_rate": bond.coupon_rate,
            "notional": bond.notional, "end_of_month": bond.end_of_month,
        } for bond in bonds]
        cases.append({
            "portfolio_size": int(size), "scenario_count": int(len(rows)),
            "unique_contract_schedules": len({(bond.dated_date, bond.maturity_date, bond.end_of_month)
                                              for bond in bonds}),
            "unique_payment_dates": len(compiled.payment_dates),
            "included_cashflows": len(compiled.flow_amounts),
            "compiled_array_bytes": compiled.array_bytes,
            "returned_scenario_array_bytes": _array_bytes(reference_values),
            "portfolio_sha256": hashlib.sha256(json.dumps(contracts, sort_keys=True).encode()).hexdigest(),
            "scenario_rates_sha256": hashlib.sha256(rows.astype("<f8").tobytes()).hexdigest(),
            "quote_calibrations_per_risk_call": reference_risk["calibration_count"],
            "execution_orders": orders, "timings": timings,
            "speedups": {
                "scalar_scenarios_over_compiled_end_to_end": speedup("scalar_scenarios", "compiled_scenarios_end_to_end"),
                "scalar_scenarios_over_prepared": speedup("scalar_scenarios", "prepared_scenarios"),
                "scalar_quote_risk_over_compiled_end_to_end": speedup("scalar_quote_risk", "compiled_quote_risk_end_to_end"),
                "scalar_quote_risk_over_prepared": speedup("scalar_quote_risk", "prepared_quote_risk"),
            },
            "errors": checks, "tolerance_passed": True,
            "memory": {method: _memory_probe(settings, size, method) for method in _MEMORY_METHODS},
        })
    output = {
        "benchmark_id": settings["benchmark_id"], "engine_version": __version__,
        "settings": settings,
        "settings_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True,
                                                      allow_nan=False).encode()).hexdigest(),
        "environment": _environment(),
        "methodology": {
            "source": "deterministic synthetic contracts and par quotes; no historical observations",
            "output": "per-scenario, per-bond settlement dirty/clean values and per-100 quotes; complete quote-risk diagnostics",
            "portfolio_generation": "SeedSequence([seed,size]); distinct future maturity grids including EOM/leap/Nov15; regular semiannual contracts start two calendar years before reference; coupon U(.01,.06), face U(100000,1000000)",
            "scenario_generation": "SeedSequence([seed,size,32]); independent bounded zero-node bp shocks, first rows replaced by base/up/down parallel",
            "timing_clock": "perf_counter_ns wall time in seconds; randomized interleaving after warmup",
            "excluded_from_timing": ["input generation", "base curve input construction", "equivalence checks", "process launch", "RSS probes", "data IO"],
            "end_to_end": "compiled end-to-end includes all cashflow/date preparation; quote risk includes 25 full bootstraps, direct repricing, Jacobian, analytic zero risk and chain diagnostic",
            "quote_calibration_only": "separate measurement of the same 25 bootstraps; do not subtract medians to infer pricing time",
            "memory": "one fresh subprocess per method/case; ru_maxrss converted to bytes, includes imports/input; growth is additional high-water mark, not total live allocation; returned arrays may share compiled storage",
            "workspace": "scenario discounting is chunked; compiled caches dates/ownership/grid only, never rate-dependent values",
            "scope": "fixed regular dated contracts and full project-model quote bootstrap, not trading throughput or optional cashflows; old annual benchmark is neither run nor modified",
        },
        "cases": cases, "all_tolerances_passed": True,
    }
    json.dumps(output, allow_nan=False)
    return output


if __name__ == "__main__":
    if sys.argv[1:] != ["--memory-probe"]:
        raise SystemExit("Only the internal --memory-probe entry is supported; use bank-risk for tasks")
    print(json.dumps(_run_memory_child(json.load(sys.stdin)), allow_nan=False))
