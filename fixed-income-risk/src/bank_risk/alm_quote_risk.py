"""Whole-book FR007 quote shocks on a standard weekly-reset single curve."""

from __future__ import annotations

import copy
import math
from collections import defaultdict

import numpy as np

from .alm import _evaluate_book, _flows_from_rows, _index_paths, _inputs, _nmd_specs
from .alm_fr007 import _fixings, calibrate_fr007, quantlib_reference, value_fr007
from .alm_market import bind_lpr_fixings
from .cashflows import exact_keys, interest_accrual
from .dated import parse_date


def _swap_income(value, contract, start, end):
    """Difference of earned compounded coupon amounts at the two window boundaries."""
    face = contract["notional"]
    income = []
    for row in value["cashflows"]:
        left = max(start, parse_date(row["accrual_start"]))
        right = min(end, parse_date(row["accrual_end"]))
        if left >= right:
            continue

        def earned_factor(day):
            factor = 1.
            for reset in row["resets"]:
                days = (min(day, parse_date(reset["end"])) - parse_date(reset["start"])).days
                if days <= 0:
                    break
                factor *= 1 + reset["rate"] * days / 365
            return factor

        floating = face * (earned_factor(right) - earned_factor(left))
        fixed = face * contract["fixed_rate"] * (right-left).days / 365
        income.append(fixed - floating)
    return math.fsum(income) * (1 if contract["receive_fixed"] else -1)


def _book_values(value, as_of, horizon):
    """Attribute replacement interest and bridge funding to the originating product."""
    operating = value["operating"]
    cashflows, bridges = defaultdict(list), defaultdict(list)
    for row in operating["new_cashflows"]:
        cashflows[row["product"]].append(row)
    for event in operating["renewal_events"]:
        bridges[event["product"]].append(event["bridge_nii"])
    products = []
    for row in value["contracts"]:
        name = row["name"]
        interest = interest_accrual(_flows_from_rows(cashflows[name]), as_of, horizon)
        nii = math.fsum([row["signed_interest_12m"], interest if row["side"] == "asset" else -interest,
                         *bridges[name]])
        products.append((row["signed_pv"], nii))
    return products, (value["base"]["eve"], operating["nii_12m"])


def _prepare(book, swap, market, groups):
    book = copy.deepcopy(book)
    day = book["as_of"]
    book_market = book.pop("market_data", None)
    exact_keys(book_market, {"observation_date"}, {"path", "short_end_spread_bps", "include_history"},
               "book market_data")
    exact_keys(swap.get("market_data"), {"observation_date"}, {"path"}, "swap market_data")
    if (book["currency"] != "CNY" or day != swap["as_of"]
            or book_market["observation_date"] != day
            or swap["market_data"]["observation_date"] != day or day not in market["fr007"]):
        raise ValueError("CNY book, swap and retained FR007 observation must share the exact as_of")
    if "projection_curve" in book or "projection_curve" in swap or "curve" in swap:
        raise ValueError("whole-book quote risk requires standard single-curve calibration")
    exact_keys(swap["calibration"], {"short_rate", "quote_risk"}, {"quote_bump_bps"}, "swap calibration")
    if book.get("balance_sheet", {}).get("mode") != "constant":
        raise ValueError("operating NII requires a constant balance sheet")
    as_of = parse_date(day)
    evidence = bind_lpr_fixings(book["contracts"], as_of, market["lpr"])
    fixings = _fixings(swap["fixings"], as_of)
    quotes = market["fr007"][day]
    short_rate = swap["calibration"]["short_rate"]
    curve, diagnostic = calibrate_fr007(as_of, quotes, fixings, short_rate)
    book["curve"] = {"source": "cfets_model", "description": diagnostic["method"],
                     "tenors": list(curve.zero_curve.tenors), "rates": list(curve.zero_curve.rates)}
    contracts, _, horizon = _inputs(book)
    specs = _nmd_specs(book)
    names = [contract.name for contract in contracts] + [spec["name"] for spec, _, _ in specs]
    exact_keys(groups, set(names), set(), "product_groups")
    if any(not isinstance(group, str) or not group.strip() for group in groups.values()):
        raise ValueError("product group labels must be nonempty")
    contract = swap["contract"]
    if contract["name"] in names:
        raise ValueError("hedge and book product names must be distinct")
    products = [{"scope": "product", "product": name, "group": groups[name]} for name in names]
    products.append({"scope": "hedge", "product": contract["name"], "group": "对冲工具"})
    products += [{"scope": "unhedged_book", "product": "未叠加互换", "group": "账簿"},
                 {"scope": "whole_book", "product": "含互换整本", "group": "账簿"}]
    paths = _index_paths(book.get("index_paths"), as_of)
    mode = book.get("behavior_mode", "dynamic")

    def evaluate(dc, *, projection=None, detailed=False):
        pc = dc if projection is None else projection
        value = _evaluate_book(book, contracts, specs, dc, pc, paths, horizon, mode,
                               trace_bridges=detailed)
        rows, unhedged = _book_values(value, as_of, horizon)
        leg = value_fr007(contract, dc, pc, fixings)
        reference = quantlib_reference(contract, dc, pc, fixings)
        error = abs(leg["npv"] - reference["npv"])
        if not math.isfinite(error) or error > 1e-7 + 1e-10 * contract["notional"]:
            raise ValueError("FR007 hedge NPV differs from QuantLib")
        hedge = (leg["npv"], _swap_income(leg, contract, as_of, horizon))
        whole = np.add(unhedged, hedge)
        amounts = np.array([*rows, hedge, unhedged, whole])
        residual = check_attribution(amounts)
        if detailed:
            return amounts, value, leg
        return amounts, residual, error

    return curve, diagnostic, evaluate, products, quotes, fixings, evidence


def check_attribution(amounts):
    products = amounts[:-3]
    unhedged, whole = amounts[-2:]
    maximum = 0.
    for components, total in ((products, unhedged), (amounts[:-2], whole)):
        summed = np.array([math.fsum(column) for column in components.T])
        residual = np.abs(summed - total)
        if not np.isfinite(amounts).all() or np.any(residual > 1e-6 + 1e-12 * np.abs(total)):
            raise ValueError("product contributions do not reconcile to the book")
        maximum = max(maximum, float(max(residual)))
    return maximum


def analyze_quote_risk(book, swap, market, groups):
    """Recalibrate each observed par quote at both signs and both step sizes."""
    curve, diagnostics, evaluate, products, quotes, fixings, evidence = _prepare(book, swap, market, groups)
    as_of = curve.reference_date
    base, max_residual, max_reference_error = evaluate(curve)
    max_repricing_error = diagnostics["max_abs_quote_error_bps"]
    short_rate = diagnostics["short_rate"]
    rows, unstable, unresolved = [], 0, 0
    curve_count = 1
    max_step = np.zeros(2)

    def pair(quote, size):
        nonlocal curve_count, max_residual, max_reference_error, max_repricing_error
        changes = []
        for step in (size, -size):
            shifted = {**quotes, quote: quotes[quote] + step * 1e-4}
            bumped, stats = calibrate_fr007(as_of, shifted, fixings, short_rate)
            values, residual, reference_error = evaluate(bumped)
            change = values - base
            changes.append(change)
            max_residual = max(max_residual, residual, check_attribution(change))
            max_reference_error = max(max_reference_error, reference_error)
            max_repricing_error = max(max_repricing_error, stats["max_abs_quote_error_bps"])
            curve_count += 1
        up, down = changes
        return up, down, (up - down) / (2 * size)

    for quote in (row["term"] for row in diagnostics["quote_repricing"]):
        up, down, full = pair(quote, 1.)
        _, _, half = pair(quote, .5)
        differences = np.abs(full - half)
        max_step = np.maximum(max_step, differences.max(axis=0))
        initial_pass = differences <= .02 + .005 * np.abs(half)
        step = .5
        previous, local = full, half
        converged = initial_pass
        if not initial_pass.all():
            last_pass = initial_pass
            while step > 1/128:
                step /= 2
                previous = local
                _, _, local = pair(quote, step)
                passed = np.abs(previous - local) <= .02 + .005 * np.abs(local)
                converged = last_pass & passed
                if converged.all():
                    break
                last_pass = passed
        for index, product in enumerate(products):
            row = {"quote_tenor": quote, "local_step_bps": step, **product}
            for col, metric in enumerate(("eve", "operating_nii")):
                row.update({f"up_{metric}": up[index, col],
                            f"down_{metric}": down[index, col],
                            f"slope_{metric}": full[index, col],
                            f"half_slope_{metric}": half[index, col],
                            f"previous_local_slope_{metric}": previous[index, col],
                            f"local_slope_{metric}": local[index, col],
                            f"local_converged_{metric}": bool(converged[index, col])})
                stable = bool(initial_pass[index, col])
                row[f"stable_{metric}"] = stable
                unstable += int(not stable)
                unresolved += int(not converged[index, col])
            rows.append(row)
    return {
        "schema_version": 1, "task": "alm_quote_risk", "currency": "CNY", "as_of": book["as_of"],
        "book_name": book["book_name"], "bump_bps": 1., "half_bump_bps": .5,
        "base": [{**product, "eve": float(amount[0]), "operating_nii": float(amount[1])}
                 for product, amount in zip(products, base, strict=True)],
        "risk": rows, "calibration": diagnostics,
        "checks": {"curves_valued": curve_count, "max_attribution_error_cny": max_residual,
                   "max_swap_ql_npv_error_cny": max_reference_error,
                   "max_quote_repricing_error_bps": max_repricing_error,
                   "unstable_cells": unstable, "unresolved_local_cells": unresolved, "max_eve_step_difference": float(max_step[0]),
                   "max_nii_step_difference": float(max_step[1]),
                   "minimum_refinement_step_bps": 1/128, "step_absolute_tolerance": .02, "step_relative_tolerance": .005},
        "provenance": {"market_sha256": market["sha256"], "fixing_source": swap["fixing_source"],
                       "known_fr007_fixings": swap["fixings"], "lpr_fixing_selections": evidence,
                       "fixed_index_paths": book.get("index_paths", {}), "hedge_contract": swap["contract"],
                       "behavior_mode": book.get("behavior_mode", "dynamic")},
        "conventions": {
            "coordinate": "Standard weekly-reset FR007 par quotes; common discount/forward curve. Short zero anchor, known fixings and future index paths frozen.",
            "amounts": "Signed stressed minus base, CNY. Central slope for an upward 1bp move, CNY/bp.",
            "book": "Hypothetical CNY book plus one unchanged reference swap. Unhedged subtotal excludes that position. Hedge candidates are not positions.",
            "income": "12-month constant-balance accrued NII including replacement and bridge interest by originating product; swap earned fixed less weekly-compounded floating with contractual sign.",
        },
    }
