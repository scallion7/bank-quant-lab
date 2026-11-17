"""ALM scale measurements with a fixed full-output workload and isolated RSS.

This measures capacity, not a speedup over the dated-bond or annual benchmark.
Portfolio construction, full analysis and JSON serialization are separate.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import QuantLib as ql

from .alm import _month_date, analyze_alm
from .cashflows import exact_keys, finite_number
from .dated import parse_date
from .dated_benchmark import _environment, _rss_bytes, _timing_summary

PROTOCOL = "alm-full-output-v1"


def _settings(config):
    exact_keys(config, {"benchmark_id", "protocol_version", "as_of", "portfolio_sizes",
                        "scenario_count", "repetitions", "warmups", "seed", "memory_timeout_seconds"},
               set(), "ALM benchmark config")
    if config["protocol_version"] != PROTOCOL:
        raise ValueError("unknown ALM benchmark protocol_version")
    if not isinstance(config["benchmark_id"], str) or not config["benchmark_id"].strip():
        raise ValueError("benchmark_id must be nonempty text")
    day = parse_date(config["as_of"])
    if day.year > 2189 or not ql.China(ql.China.IB).isBusinessDay(ql.Date(day.day, day.month, day.year)):
        raise ValueError("benchmark as_of must be a CN_IB business date with ten-year coverage")
    for key, low, high in (("scenario_count", 1, 100), ("repetitions", 1, 20),
                           ("warmups", 0, 10), ("seed", 0, 2**32 - 1),
                           ("memory_timeout_seconds", 1, 3600)):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"{key} must be an integer in {low}..{high}")
    sizes = config["portfolio_sizes"]
    if (not isinstance(sizes, list) or not sizes or len(set(sizes)) != len(sizes)
            or any(type(size) is not int or not 1 <= size <= 10000 for size in sizes)):
        raise ValueError("portfolio_sizes must be unique integers in 1..10000")
    return copy.deepcopy(config)


def make_benchmark_book(config, size):
    """Distinct seeded contracts, not repeated copies of a single cashflow row."""
    day = parse_date(config["as_of"])
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], size]))
    contracts, spreads = [], {}
    asset_face = 0.
    for index in range(size):
        side = "asset" if index % 10 < 6 else "liability"
        rate_type = "fixed" if index % 3 else "floating"
        months = int(rng.choice([12, 24, 36, 60]))
        payment = int(rng.choice([1, 3, 6]))
        reset = int(rng.choice([1, 3, 6, 12]))
        notional = float(rng.uniform(100_000, 1_000_000))
        name = f"contract_{index}"
        contract = {"name": name, "side": side, "notional": notional,
                    "start_date": day.isoformat(), "maturity_date": _month_date(day, months).isoformat(),
                    "payment_months": payment, "reset_months": reset,
                    "principal_profile": "equal_principal" if index % 2 else "bullet",
                    "rate_type": rate_type, "calendar": "CN_IB",
                    "day_count": "ACT/360" if index % 4 == 0 else "ACT/365F"}
        if rate_type == "fixed":
            contract["fixed_rate"] = float(rng.uniform(.025, .06) if side == "asset" else rng.uniform(.005, .025))
            spreads[name] = .01 if side == "asset" else -.002
        else:
            contract.update(historical_fixings={day.isoformat(): .015}, spread=.008 if side == "asset" else .002)
        if side == "asset":
            asset_face += notional
            contract["annual_prepayment"] = float(rng.uniform(0., .08))
        else:
            contract.update(annual_withdrawal=float(rng.uniform(0., .05)), withdrawal_interest_rate=.003)
        contracts.append(contract)
    cohort_count = max(1, size // 10)
    deposits = [{"name": f"nmd_{index}", "balance": .2 * asset_face / cohort_count,
                 "initial_rate": .003, "initial_reference_rate": .015,
                 "beta": float(rng.uniform(.1, .8)), "lag_months": int(rng.integers(0, 4)),
                 "core_fraction": float(rng.uniform(.6, .9)), "core_runoff_annual": .08,
                 "noncore_runoff_annual": .5, "terminal_months": 60,
                 "runoff_sensitivity_per_100bp": .04, "rate_floor": 0., "rate_cap": .04,
                 "calendar": "CN_IB", "day_count": "ACT/365F"}
                for index in range(cohort_count)]
    scenarios = []
    for index in range(config["scenario_count"]):
        shocks = rng.uniform(-100., 100., 5).tolist()
        if index < 2:
            shocks = [100. if index == 0 else -100.] * 5
        scenarios.append({"name": f"workload_{index}", "tenors": [1 / 365, 1., 3., 5., 10.],
                          "shocks_bps": shocks, "target": "joint"})
    return {
        "book_name": f"heterogeneous synthetic ALM size {size}", "currency": "CNY", "as_of": day.isoformat(),
        "curve": {"source": "synthetic", "description": "Artificial benchmark continuous zero curve",
                  "tenors": [1 / 365, .25, 1., 3., 5., 10.], "rates": [.014, .0145, .015, .017, .018, .02]},
        "contracts": contracts, "non_maturity_deposits": deposits,
        "scenario_set": "model_v2", "scenarios": scenarios,
        "balance_sheet": {"mode": "constant", "borrowing_rate": .025, "lending_rate": .01,
                          "renewal_spreads": spreads},
        "risk": {"key_tenors": [.25, 1., 3., 5., 10.], "bump_bps": 1., "nii_basis": "constant",
                 "behavior_modes": ["dynamic"], "floor_rate": None},
        "hedging": {"instruments": [
            {"name": f"{kind}_{years}y", "type": kind, "maturity_date": _month_date(day, years * 12).isoformat(),
             "first_fixing": .015, "calendar": "CN_IB", "day_count": "ACT/365F",
             **({"fixed_rate": .025} if kind == "bond" else {})}
            for kind, years in (("bond", 2), ("swap", 3), ("swap", 5))],
            "settings": {"gross_limit": 6., "per_instrument_limit": 3., "cost_bps": 2., "ridge": .0001},
            "joint_weights": [0., .5, 1.]},
    }


def _near(actual, expected, label):
    actual = finite_number(actual, label)
    expected = finite_number(expected, label)
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-6):
        raise ValueError(f"ALM benchmark accounting check failed: {label}")
    return abs(actual - expected)


def _checks(result):
    base = result["base"]
    residuals = {
        "eve": _near(base["eve"], base["asset_pv"] - base["liability_pv"], "EVE"),
        "nii": _near(base["nii_12m"], base["interest_income_12m"] - base["interest_expense_12m"], "NII"),
        "monthly_nii": _near(sum(row["nii"] for row in result["monthly"]), base["nii_12m"], "monthly NII"),
        "contract_pv": _near(sum(row["signed_pv"] for row in result["contracts"]), base["eve"], "contract PV"),
        "operating_monthly": _near(sum(row["nii"] for row in result["operating"]["monthly"]),
                                   result["operating"]["nii_12m"], "operating monthly"),
    }
    _near(result["operating"]["nii_12m"], base["nii_12m"] + result["operating"]["incremental_nii"], "renewal NII")
    if result["operating"]["max_balance_residual"] > 1e-6:
        raise ValueError("ALM benchmark renewal balance check failed")
    for scenario in result["scenarios"]:
        for metric in ("delta_eve", "delta_nii"):
            _near(sum(row[metric] for row in scenario["contributions"]), scenario[metric], metric)
    _near(result["hedging"]["methods"]["none"]["base_eve_after_cost"], base["eve"], "unhedged EVE")
    _near(result["hedging"]["methods"]["none"]["base_nii_12m"], result["operating"]["nii_12m"], "unhedged operating NII")
    return residuals


def _analytic_probe(as_of):
    """A separate one-coupon formula checks actual-day interest and paid-date PV."""
    day = parse_date(as_of)
    maturity = _month_date(day, 12)
    qday = ql.China(ql.China.IB).adjust(ql.Date(maturity.day, maturity.month, maturity.year), ql.Following)
    paid = type(day)(qday.year(), qday.month(), qday.dayOfMonth())
    interest = 1000 * .05 * (maturity - day).days / 365
    expected = (1000 + interest) * math.exp(-.02 * (paid - day).days / 365)
    book = {"book_name": "independent fixed bullet formula", "currency": "CNY", "as_of": as_of,
            "curve": {"source": "synthetic", "description": "flat 2% analytic probe",
                      "tenors": [1 / 365, 10.], "rates": [.02, .02]},
            "contracts": [{"name": "probe", "side": "asset", "notional": 1000,
                           "start_date": as_of, "maturity_date": maturity.isoformat(), "payment_months": 12,
                           "principal_profile": "bullet", "rate_type": "fixed", "fixed_rate": .05,
                           "calendar": "CN_IB", "day_count": "ACT/365F"}]}
    result = analyze_alm(book)
    return {"pv_absolute_error": _near(result["base"]["eve"], expected, "independent fixed-bullet PV"),
            "nii_absolute_error": _near(result["base"]["nii_12m"], interest, "independent fixed-bullet NII")}


def _serialize(result):
    return json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _memory_child(payload):
    config = _settings(payload["config"])
    size = payload["size"]
    if size not in config["portfolio_sizes"]:
        raise ValueError("memory size must belong to the declared benchmark")
    book = make_benchmark_book(config, size)
    baseline = _rss_bytes()
    result = analyze_alm(book)
    _checks(result)
    encoded = _serialize(result)
    return {"term_contracts": size, "pid": os.getpid(), "peak_rss_bytes": _rss_bytes(),
            "baseline_peak_rss_bytes": baseline, "output_bytes": len(encoded.encode("utf-8"))}


def _memory_probe(config, size):
    completed = subprocess.run([sys.executable, "-m", "bank_risk.alm_benchmark", "--memory-probe"],
                               input=json.dumps({"config": config, "size": size}), text=True,
                               capture_output=True, timeout=config["memory_timeout_seconds"], check=False)
    if completed.returncode:
        raise RuntimeError(f"ALM memory probe failed: {completed.stderr[-1000:]}")
    try:
        result = json.loads(completed.stdout)
    except ValueError as exc:
        raise RuntimeError("ALM memory probe returned invalid JSON") from exc
    if (result.get("term_contracts") != size or type(result.get("peak_rss_bytes")) is not int
            or result["peak_rss_bytes"] <= 0):
        raise RuntimeError("ALM memory probe metadata does not match workload")
    return result


def run_alm_benchmark(config: dict) -> dict:
    """Check financial identities, then time the same full-output computation."""
    settings = _settings(config)
    analytic = _analytic_probe(settings["as_of"])
    cases = []
    for size in settings["portfolio_sizes"]:
        started = perf_counter()
        book = make_benchmark_book(settings, size)
        preparation = perf_counter() - started
        reference = analyze_alm(book)
        checks = _checks(reference)
        encoded = _serialize(reference)
        output_bytes = len(encoded.encode("utf-8"))
        cashflows = sum(len(row["remaining_cashflows"]) for row in reference["contracts"])
        renewal_events = len(reference["operating"]["renewal_events"])
        # Keep only the reference serialization while sampling; no report copies.
        del reference
        for _ in range(settings["warmups"]):
            analyze_alm(book)
        times, serializations = [], []
        for _ in range(settings["repetitions"]):
            started = perf_counter()
            result = analyze_alm(book)
            times.append(perf_counter() - started)
            started = perf_counter()
            repeated = _serialize(result)
            serializations.append(perf_counter() - started)
            if repeated != encoded:
                raise ValueError("ALM benchmark repeats changed model output")
            del result, repeated
        memory = _memory_probe(settings, size)
        if memory["output_bytes"] != output_bytes:
            raise ValueError("ALM isolated memory probe changed output size")
        cases.append({"term_contracts": size, "nmd_cohorts": len(book["non_maturity_deposits"]),
                      "base_cashflow_count": cashflows, "renewal_event_count": renewal_events,
                      "configured_scenarios": settings["scenario_count"], "preparation_seconds": preparation,
                      "analysis": _timing_summary(times), "serialization": _timing_summary(serializations),
                      "output_bytes": output_bytes, "memory": memory, "checks": checks,
                      "repeat_outputs_identical": True})
    return {"schema_version": 1, "benchmark_id": settings["benchmark_id"], "protocol_version": PROTOCOL,
            "as_of": settings["as_of"], "seed": settings["seed"], "environment": _environment(),
            "analytic_probe": analytic, "cases": cases,
            "conventions": {
                "population": "synthetic heterogeneous CNY contracts; independent seeded workload by size",
                "output": "full analyze_alm: cashflows/monthly/contributions, behavior, recursive renewal, dynamic risk and funded hedge comparisons",
                "timing": "input preparation outside analysis; JSON serialization separate; verification outside measured intervals",
                "memory": "isolated subprocess absolute peak process RSS includes imports, input, computation and full JSON; baseline is earlier high-water mark, not live heap",
                "repeats": "one checked reference, configured warmups then repetitions; complete serialized model results must agree",
                "scope": "local capacity measurement only; no speedup baseline and no comparison with fixed-income benchmark timings",
            }}


if __name__ == "__main__":
    if sys.argv[1:] != ["--memory-probe"]:
        raise SystemExit("only the fixed --memory-probe helper is supported")
    print(json.dumps(_memory_child(json.load(sys.stdin)), allow_nan=False))
