"""Explicit deposit behaviour and constant-balance NII projections.

These are deterministic research assumptions, not estimated customer models.
Term contracts remain in ``alm``; callbacks keep future business separate from
the validation rules for the existing book. New business never enters EVE here.
"""

from __future__ import annotations

import calendar
import heapq
import math
from collections.abc import Callable, Iterable
from datetime import date
from numbers import Integral

from .cashflows import (
    ScheduledCashflow,
    exact_keys,
    finite_number,
    finite_sum,
    interest_accrual,
    valid_date,
)


def _month_date(anchor: date, offset: int) -> date:
    year, month = divmod(anchor.year * 12 + anchor.month - 1 + offset, 12)
    if not 1901 <= year <= 2199:
        raise ValueError("behaviour date is outside 1901..2199")
    return date(year, month + 1, min(anchor.day, calendar.monthrange(year, month + 1)[1]))


def _integer(value, label: str, minimum: int, maximum: int) -> int:
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or not minimum <= value <= maximum):
        raise ValueError(f"{label} must be an integer in {minimum}..{maximum}")
    return int(value)


def _probability(value, label: str) -> float:
    number = finite_number(value, label, minimum=0)
    if number > 1:
        raise ValueError(f"{label} must be <= 1")
    return number


def project_nmd(
    spec: dict,
    as_of: date,
    reference_rate: Callable[[date, date], float],
    payment_date: Callable[[date], date],
    *,
    behavior_mode: str = "dynamic",
) -> tuple[tuple[ScheduledCashflow, ...], list[dict]]:
    """Project one liability pool from its current balance, on monthly resets.

    The first month's customer rate is known. Later months use the reference
    rate observed ``lag_months`` earlier; observations before as_of use the
    explicitly supplied initial reference rate. A zero lag still does not
    rewrite the first known customer rate. Rates are simple annual rates on
    the selected contractual ACT/365F or ACT/360 basis.

    Core and noncore annual runoff probabilities are converted by ACT/365F
    survival, independently of the interest basis. Dynamic runoff adds a
    specified probability per 100bp widening of the market/customer spread
    relative to its initial value, capped at one. Fixed behaviour disables
    this balance response but retains beta pricing. All terminal principal is
    repaid, so the truncation date cannot silently destroy deposit principal.
    """
    required = {
        "name", "balance", "initial_rate", "initial_reference_rate", "beta",
        "lag_months", "core_fraction", "core_runoff_annual", "noncore_runoff_annual",
        "terminal_months",
    }
    optional = {"day_count", "rate_floor", "rate_cap", "runoff_sensitivity_per_100bp"}
    exact_keys(spec, required, optional, "non-maturity deposit")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise ValueError("NMD name must be nonempty text")
    valid_date(as_of, "NMD as_of")
    if behavior_mode not in ("fixed", "dynamic"):
        raise ValueError("behavior_mode must be fixed or dynamic")
    if not callable(reference_rate) or not callable(payment_date):
        raise ValueError("NMD reference_rate and payment_date must be callable")
    balance = finite_number(spec["balance"], "NMD balance", minimum=0)
    if balance == 0:
        raise ValueError("NMD balance must be strictly positive")
    initial_rate = finite_number(spec["initial_rate"], "initial_rate")
    initial_reference = finite_number(spec["initial_reference_rate"], "initial_reference_rate")
    beta = finite_number(spec["beta"], "beta", minimum=0)
    lag = _integer(spec["lag_months"], "lag_months", 0, 1200)
    months = _integer(spec["terminal_months"], "terminal_months", 1, 1200)
    fraction = _probability(spec["core_fraction"], "core_fraction")
    runoff_core = _probability(spec["core_runoff_annual"], "core_runoff_annual")
    runoff_noncore = _probability(spec["noncore_runoff_annual"], "noncore_runoff_annual")
    response = finite_number(
        spec.get("runoff_sensitivity_per_100bp", 0), "runoff_sensitivity_per_100bp", minimum=0,
    )
    day_count = spec.get("day_count", "ACT/365F")
    if day_count not in ("ACT/365F", "ACT/360"):
        raise ValueError("NMD day_count must be ACT/365F or ACT/360")
    denominator = 365 if day_count == "ACT/365F" else 360
    floor = (finite_number(spec["rate_floor"], "rate_floor")
             if "rate_floor" in spec else None)
    cap = finite_number(spec["rate_cap"], "rate_cap") if "rate_cap" in spec else None
    if floor is not None and cap is not None and floor > cap:
        raise ValueError("rate_floor must be <= rate_cap")
    if ((floor is not None and initial_rate < floor)
            or (cap is not None and initial_rate > cap)):
        raise ValueError("known initial_rate must lie within rate_floor/rate_cap")

    core, noncore = balance * fraction, balance * (1 - fraction)
    flows, details, references = [], [], []
    initial_spread = initial_reference - initial_rate
    for month in range(months):
        start, end = _month_date(as_of, month), _month_date(as_of, month + 1)
        reference = finite_number(reference_rate(start, end), "NMD reference rate")
        references.append(reference)
        observed = month - lag
        lagged = references[observed] if observed >= 0 else initial_reference
        rate = (initial_rate if month == 0 else finite_number(
            initial_rate + beta * (lagged - initial_reference), "NMD customer rate",
        ))
        if month > 0:
            if floor is not None:
                rate = max(rate, floor)
            if cap is not None:
                rate = min(rate, cap)
        widening = max(reference - rate - initial_spread, 0.0) / 0.01
        extra = (finite_number(response * widening, "NMD runoff adjustment")
                 if behavior_mode == "dynamic" else 0.0)
        effective_core, effective_noncore = min(runoff_core + extra, 1), min(runoff_noncore + extra, 1)
        opening_core, opening_noncore = core, noncore
        opening = finite_sum((core, noncore), "NMD opening balance")
        survival_time = (end - start).days / 365
        if month == months - 1:
            core = noncore = 0.0
        else:
            core *= (1 - effective_core) ** survival_time
            noncore *= (1 - effective_noncore) ** survival_time
        closing = finite_sum((core, noncore), "NMD closing balance")
        principal = finite_number(opening - closing, "NMD principal", minimum=0)
        interest = finite_number(opening * rate * (end - start).days / denominator, "NMD interest")
        paid = valid_date(payment_date(end), "NMD payment date")
        flow = ScheduledCashflow(start, end, paid, interest, principal)
        flows.append(flow)
        details.append({
            **flow.as_dict(), "opening_principal": opening, "closing_principal": closing,
            "opening_core": opening_core, "opening_noncore": opening_noncore,
            "closing_core": core, "closing_noncore": noncore,
            "coupon_rate": rate, "reference_rate": reference,
            "pricing_reference_rate": initial_reference if month == 0 else lagged,
            "rate_source": "known_administered_rate" if month == 0 else "administered_beta_lag",
            "core_runoff_annual": effective_core, "noncore_runoff_annual": effective_noncore,
            "behavior_mode": behavior_mode, "terminal_payment": month == months - 1,
            "next_reset_date": end.isoformat(), "day_count": day_count,
        })
        if closing == 0:
            break
    residual = finite_sum((flow.principal_amount for flow in flows), "NMD repaid principal") - balance
    if abs(residual) > 1e-7 + 1e-10 * balance:
        raise ValueError("NMD principal conservation failed")
    return tuple(flows), details


def _checked_flows(value: Iterable[ScheduledCashflow], label: str) -> tuple[ScheduledCashflow, ...]:
    try:
        flows = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must contain ScheduledCashflow values") from exc
    if not all(isinstance(flow, ScheduledCashflow) for flow in flows):
        raise ValueError(f"{label} must contain ScheduledCashflow values")
    return flows


def constant_balance_projection(
    products: list[dict],
    as_of: date,
    horizon: date,
    new_business: Callable[[str, date, float], tuple[tuple[ScheduledCashflow, ...], list[dict]]],
    *,
    borrowing_rate: float,
    lending_rate: float,
    trace_bridges: bool = False,
) -> dict:
    """Compute incremental NII for immediate, like-for-like principal replacement.

    Products contain name, side, current accruing opening_principal and the
    existing remaining flows. New business starts at unadjusted accrual_end,
    not at a delayed payment date, and its own principal exits are replaced
    recursively within [as_of, horizon). Initial already-ended receivables are
    excluded. Asset replacement borrows until old principal is paid; liability
    replacement lends the early proceeds. Bridge rates are explicit ACT/365F
    simple rates and bridge income/expense is included only in operating NII.

    The return value contains incremental interest, not the original runoff
    interest. Its ``incremental_nii`` is to be added to runoff NII by the caller.
    This function neither values nor adds any of this future business to EVE.
    """
    valid_date(as_of, "constant-balance as_of")
    valid_date(horizon, "constant-balance horizon")
    if as_of >= horizon:
        raise ValueError("constant-balance horizon must be after as_of")
    if not callable(new_business):
        raise ValueError("new_business must be callable")
    borrowing = finite_number(borrowing_rate, "borrowing_rate")
    lending = finite_number(lending_rate, "lending_rate")
    if borrowing < lending:
        raise ValueError("borrowing_rate must be >= lending_rate")
    if not isinstance(products, list) or not products:
        raise ValueError("products must be a nonempty list")

    parsed = []
    for product in products:
        exact_keys(product, {"name", "side", "opening_principal", "flows"}, set(), "renewal product")
        if not isinstance(product["name"], str) or not product["name"].strip():
            raise ValueError("renewal product name must be nonempty text")
        if product["side"] not in ("asset", "liability"):
            raise ValueError("renewal side must be asset or liability")
        opening = finite_number(product["opening_principal"], "opening_principal", minimum=0)
        flows = _checked_flows(product["flows"], "existing flows")
        future_principal = finite_sum(
            (flow.principal_amount for flow in flows if flow.accrual_end > as_of), "accruing principal",
        )
        if abs(future_principal - opening) > 1e-7 + 1e-10 * opening:
            raise ValueError("opening_principal must equal not-yet-ended principal cashflows")
        parsed.append({"name": product["name"], "side": product["side"],
                       "opening_principal": opening, "flows": flows})
    if len({row["name"] for row in parsed}) != len(parsed):
        raise ValueError("renewal product names must be unique")

    # Group repayments sharing a date and product to avoid exponential cohorts.
    queue, pending = [], {}

    def enqueue(index, flow):
        if flow.principal_amount <= 0 or not as_of < flow.accrual_end < horizon:
            return
        key = (flow.accrual_end, index)
        if key not in pending:
            pending[key] = []
            heapq.heappush(queue, key)
        pending[key].append((flow.principal_amount, flow.payment_date))

    for index, product in enumerate(parsed):
        for flow in product["flows"]:
            enqueue(index, flow)

    new_flows = [[] for _ in parsed]
    bridge_flows, bridge_detail = [], []
    events, ledger, cashflows = [], [], []
    returned, replaced = [0.0] * len(parsed), [0.0] * len(parsed)
    while queue:
        start, index = heapq.heappop(queue)
        redemptions = pending.pop((start, index))
        amount = finite_sum((item[0] for item in redemptions), "replacement principal")
        product = parsed[index]
        generated = new_business(product["name"], start, amount)
        if not isinstance(generated, tuple) or len(generated) != 2:
            raise ValueError("new_business must return (flows, details)")
        flows = _checked_flows(generated[0], "new-business flows")
        if not isinstance(generated[1], list) or len(generated[1]) != len(flows):
            raise ValueError("new-business details must align with its flows")
        if not flows:
            raise ValueError("new business must have nonempty cashflows")
        covered = start
        for flow in sorted(flows, key=lambda item: (item.accrual_start, item.accrual_end)):
            if flow.accrual_start != covered:
                raise ValueError("new-business accrual must cover issuance onward without gaps or overlap")
            covered = flow.accrual_end
        principal = finite_sum((flow.principal_amount for flow in flows), "new-business principal")
        if abs(principal - amount) > 1e-7 + 1e-10 * amount:
            raise ValueError("new-business cashflows must repay replacement principal exactly")
        for flow in flows:
            new_flows[index].append(flow)
            enqueue(index, flow)
            cashflows.append({"product": product["name"], "issue_date": start.isoformat(),
                              "side": product["side"], **flow.as_dict()})
        bridge_signed = 0.0
        for principal_paid, payment in redemptions:
            if payment == start:
                continue
            rate = borrowing if product["side"] == "asset" else lending
            factor = 1 + rate * (payment - start).days / 365
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError("bridge simple growth factor must be positive and finite")
            interest = finite_number(principal_paid * rate * (payment - start).days / 365,
                                     "bridge interest")
            bridge = ScheduledCashflow(start, payment, payment, interest, 0)
            bridge_side = "expense" if product["side"] == "asset" else "income"
            bridge_flows.append((bridge_side, bridge))
            if trace_bridges:
                bridge_detail.append({"product": product["name"], "side": bridge_side, **bridge.as_dict()})
            recognized = interest_accrual((bridge,), as_of, horizon)
            bridge_signed += recognized * (-1 if bridge_side == "expense" else 1)
        returned[index] = finite_sum((returned[index], amount), "cumulative runoff")
        replaced[index] = finite_sum((replaced[index], amount), "cumulative replacements")
        opening = product["opening_principal"]
        closing = finite_sum(
            (flow.principal_amount for flow in (*product["flows"], *new_flows[index])
             if flow.accrual_end > start), "actual post-renewal balance",
        )
        residual = finite_sum((closing, -opening), "balance residual")
        if abs(residual) > 1e-7 + 1e-10 * opening:
            raise ValueError("constant-balance principal conservation failed")
        event = {"product": product["name"], "side": product["side"],
                 "start_date": start.isoformat(), "principal_replaced": amount,
                 "bridge_nii": bridge_signed}
        events.append(event)
        ledger.append({"product": product["name"], "date": start.isoformat(),
                       "opening_principal": opening, "principal_exit": amount,
                       "new_principal": amount, "closing_principal": closing,
                       "cumulative_principal_exit": returned[index],
                       "cumulative_new_principal": replaced[index], "residual": residual})

    def interest_totals(start, end):
        income = finite_sum((interest_accrual(new_flows[i], start, end)
                             for i, row in enumerate(parsed) if row["side"] == "asset"),
                            "new-business interest income")
        expense = finite_sum((interest_accrual(new_flows[i], start, end)
                              for i, row in enumerate(parsed) if row["side"] == "liability"),
                             "new-business interest expense")
        bridge_income = finite_sum((interest_accrual((flow,), start, end)
                                    for side, flow in bridge_flows if side == "income"), "bridge income")
        bridge_expense = finite_sum((interest_accrual((flow,), start, end)
                                     for side, flow in bridge_flows if side == "expense"), "bridge expense")
        return {"new_interest_income": income, "new_interest_expense": expense,
                "bridge_income": bridge_income, "bridge_expense": bridge_expense,
                "incremental_nii": finite_sum((income, -expense, bridge_income, -bridge_expense),
                                              "incremental NII")}

    monthly, offset = [], 0
    while (start := _month_date(as_of, offset)) < horizon:
        end = min(_month_date(as_of, offset + 1), horizon)
        monthly.append({"start": start.isoformat(), "end": end.isoformat(),
                        **interest_totals(start, end)})
        offset += 1
    totals = interest_totals(as_of, horizon)
    return {
        **({"bridge_cashflows": bridge_detail} if trace_bridges else {}),
        "mode": "constant_balance_sheet", "horizon_end": horizon.isoformat(),
        "replacement_timing": "unadjusted accrual_end; explicit bridge until actual payment",
        "borrowing_rate": borrowing, "lending_rate": lending, **totals,
        "monthly": monthly, "renewal_events": events, "balance_ledger": ledger,
        "new_cashflows": cashflows,
        "max_balance_residual": max((abs(row["residual"]) for row in ledger), default=0.0),
        "target_principal": [{"name": row["name"], "side": row["side"],
                              "amount": row["opening_principal"]} for row in parsed],
    }
