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
    if (book["currency"] != "CNY" or day != swap["as_of"]
            or book.pop("market_data")["observation_date"] != day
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

    def evaluate(dc):
        value = _evaluate_book(book, contracts, specs, dc, dc, paths, horizon, mode)
        rows, unhedged = _book_values(value, as_of, horizon)
        leg = value_fr007(contract, dc, dc, fixings)
        reference = quantlib_reference(contract, dc, dc, fixings)
        error = abs(leg["npv"] - reference["npv"])
        if error > 1e-7 + 1e-10 * contract["notional"]:
            raise ValueError("FR007 hedge NPV differs from QuantLib")
        hedge = (leg["npv"], _swap_income(leg, contract, as_of, horizon))
        whole = np.add(unhedged, hedge)
        amounts = np.array([*rows, hedge, unhedged, whole])
        residual = check_attribution(amounts)
        return amounts, residual, error

    return curve, diagnostic, evaluate, products, quotes, fixings, evidence


def check_attribution(amounts):
    products = amounts[:-3]
    hedge, unhedged, whole = amounts[-3:]
    maximum = 0.
    for components, total in ((products, unhedged), (amounts[:-2], whole)):
        summed = np.array([math.fsum(column) for column in components.T])
        residual = np.abs(summed - total)
        if not np.isfinite(amounts).all() or np.any(residual > 1e-6 + 1e-12 * np.abs(total)):
            raise ValueError("product contributions do not reconcile to the book")
        maximum = max(maximum, float(max(residual)))
    return maximum
