"""Monthly signed income across FR007 quote shocks and origination cohorts."""

from __future__ import annotations

import math
from collections import defaultdict

from .alm import _flows_from_rows
from .alm_fr007 import calibrate_fr007
from .alm_quote_risk import _prepare, _swap_income
from .cashflows import interest_accrual
from .dated import parse_date

SOURCES = ("original", "replacement", "bridge", "swap")


def reconcile(actual, expected):
    residual = abs(actual - expected)
    if not math.isfinite(residual) or residual > 1e-6 + 1e-12 * abs(expected):
        raise ValueError(f"ALM attribution failed to reconcile: {actual} versus {expected}")
    return residual


def quote_scenarios(prepared, terms):
    curve, diagnostics, _, _, quotes, fixings, _ = prepared
    yield "base", 0, curve
    for term in terms:
        if term not in quotes:
            raise ValueError(f"missing FR007 quote tenor {term}")
        for shift in (1, -1):
            bumped = {**quotes, term: quotes[term] + shift * 1e-4}
            dc, _ = calibrate_fr007(curve.reference_date, bumped, fixings, diagnostics["short_rate"])
            yield term, shift, dc


def monthly_income(detail, swap):
    amounts, value, leg = detail
    operating = value["operating"]
    new_rows, bridge_rows = defaultdict(list), defaultdict(list)
    for row in operating["new_cashflows"]:
        new_rows[row["product"]].append(row)
    for row in operating["bridge_cashflows"]:
        bridge_rows[row["product"]].append(row)
    months = [(parse_date(row["start"]), parse_date(row["end"])) for row in value["monthly"]]
    rows, max_residual = [], 0.
    totals = [0.] * len(months)
    for i, product in enumerate(value["contracts"]):
        name = product["name"]
        sign = 1 if product["side"] == "asset" else -1
        new_flows = _flows_from_rows(new_rows[name])
        bridges = _flows_from_rows(bridge_rows[name])
        year = []
        for m, (start, end) in enumerate(months):
            parts = {"original": sign * product["monthly"][m]["interest"],
                     "replacement": sign * interest_accrual(new_flows, start, end),
                     "bridge": -sign * interest_accrual(bridges, start, end), "swap": 0.}
            rows.append({"month_start": start.isoformat(), "month_end": end.isoformat(),
                         "product": name, **parts})
            amount = math.fsum(parts.values())
            totals[m] += amount
            year.append(amount)
        max_residual = max(max_residual, reconcile(math.fsum(year), amounts[i, 1]))
    swap_year = []
    for m, (start, end) in enumerate(months):
        earned = _swap_income(leg, swap["contract"], start, end)
        swap_year.append(earned)
        rows.append({"month_start": start.isoformat(), "month_end": end.isoformat(),
                     "product": swap["contract"]["name"], "original": 0., "replacement": 0.,
                     "bridge": 0., "swap": earned})
        max_residual = max(max_residual, reconcile(totals[m], operating["monthly"][m]["nii"]))
    max_residual = max(max_residual, reconcile(math.fsum(swap_year), amounts[-3, 1]),
                       reconcile(math.fsum(totals + swap_year), amounts[-1, 1]))
    return rows, max_residual


def analyze_attribution(book, swap, market, groups):
    prepared = _prepare(book, swap, market, groups)
    _, diagnostics, evaluate, labels, _, _, _ = prepared
    baseline, scenarios, max_error = [], [], 0.
    for term, shift, curve in quote_scenarios(prepared, [r["term"] for r in diagnostics["quote_repricing"]]):
        detail = evaluate(curve, detailed=True)
        rows, residual = monthly_income(detail, swap)
        max_error = max(max_error, residual)
        if shift == 0:
            baseline = rows
            base_values = detail[0]
            continue
        deltas = detail[0] - base_values
        for row, base in zip(rows, baseline, strict=True):
            for source in SOURCES:
                row[source] -= base[source]
        # Independently match each product's stressed-minus-base annual figure.
        by_product = defaultdict(list)
        for row in rows:
            by_product[row["product"]].append(math.fsum(row[s] for s in SOURCES))
        for product, amount in zip(labels[:-2], deltas[:-2], strict=True):
            max_error = max(max_error, reconcile(math.fsum(by_product[product["product"]]), amount[1]))
        summary = [{"scope": r["scope"], "product": r["product"], "delta_eve": v[0], "delta_nii": v[1]}
                   for r, v in zip(labels, deltas, strict=True)]
        scenarios.append({"quote_tenor": term, "shift_bps": shift, "annual": summary, "months": rows})
    return {"schema_version": 1, "task": "alm_attribution", "as_of": book["as_of"], "currency": "CNY",
            "products": labels[:-2], "base_months": baseline, "scenarios": scenarios,
            "max_reconciliation_error": max_error,
            "provenance": {"market_sha256": market["sha256"]},
            "income_basis": "signed accrued CNY; origination, replacement, bridge and fixed-position swap; month windows anchored on as_of"}
