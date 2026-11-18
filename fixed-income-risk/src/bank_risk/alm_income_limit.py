"""Scenario-constrained incremental hedging of the CNY book including its held swap."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .alm_quote_risk import _prepare
from .alm_risk import hedge_report
from .cashflows import exact_keys, finite_number
from .hedging import UNIT_NOTIONAL
from .hedging import _settings as hedge_settings

LIMIT_TOLERANCE = 1e-5


def _minimax(book_losses, tool_changes, gross, cap, *, income_floor=None):
    """Variables are signed tool units, absolute envelopes, and nonnegative worst loss."""
    n = tool_changes.shape[1]
    rows, rhs = [], []
    for i in range(n):
        for sign in (1, -1):
            row = np.zeros(2*n+1)
            row[i], row[n+i] = sign, -1
            rows.append(row)
            rhs.append(0.)
    rows.append([*np.zeros(n), *np.ones(n), 0.])
    rhs.append(gross)
    for loss, change in zip(book_losses, tool_changes, strict=True):
        rows.append([*-change, *np.zeros(n), -1.])
        rhs.append(-loss)
    if income_floor is not None:
        base, design, limit = income_floor
        for b, h in zip(base, design, strict=True):
            rows.append([*-h, *np.zeros(n), 0.])
            rhs.append(limit + b)

    bounds = [(-cap, cap)] * n + [(0, cap)] * n + [(0, None)]
    def solve(target):
        fit = linprog(target, A_ub=rows, b_ub=rhs, bounds=bounds, method="highs")
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError(f"income-limit optimization failed: {fit.message}")
        return fit.x

    primary = solve([*np.zeros(2*n), 1.])
    # Among equally protective portfolios prefer the smallest traded face.
    rows.append([*np.zeros(2*n), 1.])
    rhs.append(primary[-1] + 1e-7)
    return solve([*np.zeros(n), *np.ones(n), 0.])[:n]


def limit_frontier(stresses, settings, limit):
    eve = np.array([s["book_eve"] for s in stresses])
    nii = np.array([s["book_nii"] for s in stresses])
    he = np.array([s["tool_eve"] for s in stresses])
    hn = np.array([s["tool_nii"] for s in stresses])
    gross, cap = settings["gross_limit"], settings["per_instrument_limit"]
    witness = _minimax(-nii, hn, gross, cap)
    minimum = max(0., -float(min(nii + hn @ witness)))
    feasible = minimum <= limit + LIMIT_TOLERANCE
    positions = {"minimum_nii_loss": witness}
    if feasible:
        positions["income_limited"] = _minimax(-eve, he, gross, cap, income_floor=(nii, hn, max(limit, minimum)))
    return feasible, minimum, positions


def analyze_income_limit(book, swap, market, groups, inputs):
    exact_keys(inputs, {"max_nii_loss", "gross_budget_cny", "fee_budget_cny", "joint_eve_weight"}, set(),
               "income limit protocol")
    params = {k: finite_number(v, k, minimum=0) for k, v in inputs.items()}
    settings = hedge_settings(book["hedging"]["settings"])
    gross = min(settings["gross_limit"], params["gross_budget_cny"]/UNIT_NOTIONAL)
    cost_per_unit = settings["cost_bps"] * 1e-4 * UNIT_NOTIONAL
    if cost_per_unit:
        gross = min(gross, params["fee_budget_cny"] / cost_per_unit)
    settings["gross_limit"] = gross
    weight, limit = params["joint_eve_weight"], params["max_nii_loss"]
    if weight > 1:
        raise ValueError("joint_eve_weight must be in [0,1]")
    curve, _, evaluate, *_ = _prepare(book, swap, market, groups)

    def portfolio(dc, pc, paths, mode):
        amounts, value, _ = evaluate(dc, projection=pc, detailed=True)
        asset_pv = value["base"]["asset_pv"] + max(0., amounts[-3, 0])
        liability_pv = value["base"]["liability_pv"] + max(0., -amounts[-3, 0])
        return {"base": {"asset_pv": asset_pv, "liability_pv": liability_pv,
                         "eve": amounts[-1, 0], "nii_12m": amounts[-1, 1]}}

    report = hedge_report(portfolio, discount_curve=curve, projection_curve=curve,
                          index_paths=book.get("index_paths", {}), currency="CNY",
                          key_tenors=book["risk"]["key_tenors"], instrument_specs=book["hedging"]["instruments"],
                          settings=settings, behavior_mode=book.get("behavior_mode", "dynamic"),
                          joint_weights=sorted({0., weight, 1.}), floor_rate=book["risk"].get("floor_rate"),
                          include_stress_design=True)
    stresses = report["stress_design"]
    feasible, minimum, optimized = limit_frontier(stresses, settings, limit)
    joint = next(row for row in report["joint_grid"] if row["eve_weight"] == weight)
    positions = {"no_additional_hedge": report["methods"]["none"]["weights"],
                 "parallel_dv01": report["methods"]["parallel"]["weights"],
                 "joint_weight": joint["weights"], **optimized}
    solutions = []
    for name, position in positions.items():
        w = np.array(position)
        gross_units = sum(abs(w))
        if gross_units > gross + 1e-6 or max(abs(w)) > settings["per_instrument_limit"] + 1e-6:
            raise ValueError("solution exceeds notional budget")
        values = [{"scenario": s["name"], "delta_eve": s["book_eve"] + w @ s["tool_eve"],
                   "delta_nii": s["book_nii"] + w @ s["tool_nii"]} for s in stresses]
        worst_e = min(values, key=lambda s: s["delta_eve"])
        worst_n = min(values, key=lambda s: s["delta_nii"])
        nii_loss = max(0., -worst_n["delta_nii"])
        satisfies = nii_loss <= limit + LIMIT_TOLERANCE
        if name == "income_limited" and not satisfies:
            raise ValueError("full revaluation failed the optimized NII limit")
        solutions.append({"strategy": name, "positions_million_cny": w.tolist(),
                          "gross_notional_cny": gross_units * UNIT_NOTIONAL, "fee_cny": gross_units * cost_per_unit,
                          "worst_eve_loss": max(0., -worst_e["delta_eve"]), "worst_eve_scenario": worst_e["scenario"],
                          "worst_nii_loss": nii_loss, "worst_nii_scenario": worst_n["scenario"],
                          "satisfies_nii_limit": bool(satisfies), "scenarios": values})
    return {"schema_version": 1, "task": "alm_income_limit", "currency": "CNY", "as_of": book["as_of"],
            "inputs": params, "effective_settings": settings, "feasible": bool(feasible), "minimum_nii_loss": minimum,
            "limit_shortfall": max(0., minimum-limit), "instruments": [r["name"] for r in report["instruments"]],
            "stress_design": stresses, "strategies": solutions, "base": report["base"],
            "provenance": {"market_sha256": market["sha256"]},
            "basis": "existing reference swap held; incremental funded-model tools, million CNY. Worst loss over six joint zero and two basis scenarios, fees reported separately. In-design stress results."}
