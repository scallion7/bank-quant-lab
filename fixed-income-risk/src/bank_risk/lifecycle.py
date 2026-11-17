"""Self-financing closing-date ledger with an exact holding-period attribution.

All prices and executions are synthetic T+0 model values. The first row is an
existing book, not an implicit purchase. Cashflows belong to the previous close
holder; today's orders execute after today's payments and require an earlier
decision date. There is no strategy fitting or market-return claim here.
"""

from __future__ import annotations

from collections import defaultdict

from .cashflows import (
    cash_paid,
    cashflows_from_dated_bond,
    exact_keys,
    finite_number,
    finite_sum,
    interest_accrual,
    value_cashflows,
)
from .core import BP, ZeroCurve
from .dated import DateCurve, DatedBond, parse_date, settlement_date


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _list(value: list, label: str, minimum: int = 1) -> list:
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{label} must be a list with at least {minimum} entries")
    return value


def _curve(row: dict) -> DateCurve:
    exact_keys(row, {"date", "tenors", "rates"}, set(), "daily curve")
    day = parse_date(row["date"])
    settlement_date(day, 0)
    tenors = [finite_number(x, "curve tenor") for x in _list(row["tenors"], "tenors", 2)]
    rates = [finite_number(x, "curve rate") for x in _list(row["rates"], "rates", 2)]
    return DateCurve(day, ZeroCurve(tuple(tenors), tuple(rates)))


def _inputs(config: dict) -> tuple:
    exact_keys(config, {
        "portfolio_name", "currency", "source", "description", "bonds", "initial_units",
        "initial_cash", "cost_bps", "curves", "funding", "orders",
    }, set(), "lifecycle config")
    _text(config["portfolio_name"], "portfolio_name")
    _text(config["description"], "description")
    if config["currency"] != "USD" or config["source"] != "synthetic":
        raise ValueError("lifecycle requires currency USD and explicitly synthetic inputs")
    bonds = []
    for row in _list(config["bonds"], "bonds"):
        exact_keys(row, {"name", "dated_date", "maturity_date", "coupon_rate", "notional"},
                   {"end_of_month"}, "bond")
        bonds.append(DatedBond(
            name=row["name"], dated_date=parse_date(row["dated_date"]),
            maturity_date=parse_date(row["maturity_date"]), coupon_rate=row["coupon_rate"],
            notional=row["notional"], end_of_month=row.get("end_of_month", False),
        ))
    names = [bond.name for bond in bonds]
    if len(set(names)) != len(names):
        raise ValueError("bond names must be unique")
    exact_keys(config["initial_units"], set(names), set(), "initial_units")
    units = {name: finite_number(config["initial_units"][name], "initial units") for name in names}
    cash = finite_number(config["initial_cash"], "initial_cash")
    cost = finite_number(config["cost_bps"], "cost_bps", minimum=0)
    curves = [_curve(row) for row in _list(config["curves"], "curves", 2)]
    dates = [curve.reference_date for curve in curves]
    for previous, current in zip(dates, dates[1:]):
        if settlement_date(previous, 1) != current:
            raise ValueError("curves must be ordered, unique, consecutive Federal Reserve business dates")
    if any(bond.dated_date > dates[0] for bond in bonds):
        raise ValueError("all contracts must have started by the initial closing date")
    if any(curve.zero_curve.tenors != curves[0].zero_curve.tenors for curve in curves):
        raise ValueError("daily curves must use the same tenor grid")
    funding = {}
    for row in _list(config["funding"], "funding"):
        exact_keys(row, {"date", "lending_rate", "borrowing_rate"}, set(), "funding")
        day = parse_date(row["date"])
        if day in funding:
            raise ValueError("funding dates must be unique")
        lending = finite_number(row["lending_rate"], "lending_rate")
        borrowing = finite_number(row["borrowing_rate"], "borrowing_rate")
        if borrowing < lending:
            raise ValueError("borrowing_rate must be >= lending_rate")
        funding[day] = (lending, borrowing)
    if set(funding) != set(dates):
        raise ValueError("funding must explicitly cover exactly every curve date")
    by_day = defaultdict(list)
    seen = set()
    bond_map = dict(zip(names, bonds, strict=True))
    for row in _list(config["orders"], "orders", 0):
        exact_keys(row, {"instrument", "decided_on", "execute_on", "target_units"}, set(), "order")
        name = row["instrument"]
        if not isinstance(name, str) or name not in bond_map:
            raise ValueError("order instrument must identify a configured bond")
        decision, execution = parse_date(row["decided_on"]), parse_date(row["execute_on"])
        settlement_date(decision, 0)
        if execution not in dates[1:]:
            raise ValueError("orders must execute on a ledger date after the initial close")
        previous = dates[dates.index(execution) - 1]
        if decision > previous:
            raise ValueError("order must be decided on or before the previous business day")
        if execution >= bond_map[name].maturity_date:
            raise ValueError("trading on or after nominal maturity is unsupported")
        if (execution, name) in seen:
            raise ValueError("only one target order per instrument and execution date is allowed")
        seen.add((execution, name))
        by_day[execution].append({
            **row, "target_units": finite_number(row["target_units"], "target_units"),
        })
    return bonds, units, cash, cost, curves, funding, by_day


def analyze_lifecycle(config: dict) -> dict:
    """Run a complete synthetic book and return JSON-safe ledger and executions."""
    bonds, units, cash, cost_bps, curves, funding, orders = _inputs(config)
    flows = {bond.name: cashflows_from_dated_bond(bond) for bond in bonds}
    notionals = {bond.name: bond.notional for bond in bonds}
    names = tuple(flows)
    ledger, trades = [], []
    previous_values, previous_wealth = {}, 0.0
    for index, curve in enumerate(curves):
        day = curve.reference_date
        values = {name: value_cashflows(flows[name], curve, day) for name in names}
        opening_cash = cash
        cash_interest = coupon_paid = principal_paid = carry = roll = curve_pnl = 0.0
        trade_cashflow = trade_cost = applied_rate = 0.0
        interval_days = 0
        if index:
            previous_curve = curves[index - 1]
            previous = previous_curve.reference_date
            interval_days = (day - previous).days
            applied_rate = funding[previous][0 if cash >= 0 else 1]
            factor = finite_number(1 + applied_rate * interval_days / 365, "cash growth factor")
            if factor <= 0:
                raise ValueError("cash growth factor must remain positive")
            cash_interest = finite_number(cash * applied_rate * interval_days / 365, "cash interest")
            aged_curve = DateCurve(day, previous_curve.zero_curve)
            attributed = []
            for name in names:
                interest, principal = cash_paid(flows[name], previous, day)
                accrued = interest_accrual(flows[name], previous, day)
                aged_value = value_cashflows(flows[name], aged_curve, day)
                roll_value = finite_sum(
                    (aged_value, -previous_values[name], interest, principal, -accrued),
                    "roll and pull to par",
                )
                attributed.append(tuple(finite_number(units[name] * item, "weighted attribution")
                                        for item in (interest, principal, accrued, roll_value,
                                                     values[name] - aged_value)))
            coupon_paid, principal_paid, carry, roll, curve_pnl = (
                finite_sum(column, "portfolio attribution") for column in zip(*attributed, strict=True)
            )
            cash = finite_sum((cash, cash_interest, coupon_paid, principal_paid), "cash before trades")
            cash_transfers, fees = [], []
            for order in orders[day]:
                name = order["instrument"]
                change = finite_number(order["target_units"] - units[name], "traded units")
                transfer = finite_number(-change * values[name], "trade cash transfer")
                fee = finite_number(abs(change) * notionals[name] * cost_bps * BP, "trade cost")
                cash_transfers.append(transfer)
                fees.append(fee)
                trades.append({
                    **order, "previous_units": units[name], "traded_units": change,
                    "unit_dirty_value": values[name], "cash_transfer": transfer, "trade_cost": fee,
                })
                units[name] = order["target_units"]
            trade_cashflow = finite_sum(cash_transfers, "trade cashflow")
            trade_cost = finite_sum(fees, "trade cost")
            cash = finite_sum((cash, trade_cashflow, -trade_cost), "closing cash")
        positions_value = finite_sum((units[name] * values[name] for name in names), "positions value")
        wealth = finite_sum((cash, positions_value), "wealth")
        change = finite_number(wealth - previous_wealth, "wealth change") if index else 0.0
        attributed_pnl = finite_sum((carry, roll, curve_pnl, cash_interest, -trade_cost), "attributed P&L")
        cash_residual = finite_sum((
            cash, -opening_cash, -cash_interest, -coupon_paid, -principal_paid,
            -trade_cashflow, trade_cost,
        ), "cash identity residual")
        pnl_residual = finite_number(change - attributed_pnl, "P&L identity residual")
        tolerance = 1e-7 + 1e-12 * max(abs(wealth), abs(previous_wealth), abs(cash), 1)
        if max(abs(cash_residual), abs(pnl_residual)) > tolerance:
            raise ValueError("lifecycle accounting identity failed")
        ledger.append({
            "date": day.isoformat(), "interval_days": interval_days,
            "cash_prior_close": opening_cash, "applied_funding_rate": applied_rate,
            "cash": cash, "positions_value": positions_value, "wealth": wealth,
            "units": dict(units), "values": values,
            "coupon_paid": coupon_paid, "principal_paid": principal_paid,
            "cash_interest": cash_interest, "carry": carry, "roll_and_pull_to_par": roll,
            "curve_pnl": curve_pnl, "trade_cashflow": trade_cashflow, "trade_cost": trade_cost,
            "wealth_change": change, "attributed_pnl": attributed_pnl,
            "cash_identity_residual": cash_residual, "pnl_identity_residual": pnl_residual,
            "identity_tolerance": tolerance,
        })
        previous_values, previous_wealth = values, wealth
    summary = {
        "initial_wealth": ledger[0]["wealth"], "final_wealth": ledger[-1]["wealth"],
        "total_pnl": finite_number(ledger[-1]["wealth"] - ledger[0]["wealth"], "total P&L"),
        "max_cash_identity_residual": max(abs(row["cash_identity_residual"]) for row in ledger),
        "max_pnl_identity_residual": max(abs(row["pnl_identity_residual"]) for row in ledger),
        "ledger_days": len(ledger), "trade_count": len(trades),
    }
    for key in ("coupon_paid", "principal_paid", "cash_interest", "carry", "roll_and_pull_to_par",
                "curve_pnl", "trade_cost", "attributed_pnl"):
        summary[f"total_{key}"] = finite_sum((row[key] for row in ledger), f"total {key}")
    return {
        "portfolio_name": config["portfolio_name"], "currency": config["currency"],
        "provenance": {"source": config["source"], "description": config["description"]},
        "conventions": {
            "valuation": "Federal Reserve business-day close; model T+0 dirty-price execution",
            "cashflow_order": "opening cash interest, previous holdings payments, then orders",
            "initial_state": "existing closing holdings and cash; no implicit purchase",
            "cash_interest": "previous close known lending/borrowing rate; simple ACT/365",
            "funding_last_day": "explicit final-date rates recorded in inputs but not yet applied",
            "carry": "contract coupon accrued by actual overlap days / contract period days",
            "roll_and_pull_to_par": "aged previous-node-rate PV minus previous PV plus paid cash minus carry",
            "curve_pnl": "current PV minus aged previous-node-rate PV, on previous holdings",
            "trade_cost": "absolute traded units times contract face times cost_bps / 10000",
            "limitations": "synthetic model execution; no margin, defaults, unsettled trades or market-performance claim",
        },
        "cashflow_catalog": {name: [flow.as_dict() for flow in flows[name]] for name in names},
        "ledger": ledger, "trades": trades, "summary": summary,
    }
