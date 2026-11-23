"""Event-driven monthly accrual book, frozen opening forecasts and independent close controls."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from datetime import timedelta

from .alm import _month_date
from .cashflows import exact_keys, finite_number
from .dated import parse_date


def _name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _positive(value, label):
    n = finite_number(value, label, minimum=0)
    if n == 0:
        raise ValueError(f"{label} must be positive")
    return n


def _contract(row, day):
    exact_keys(row, {"id", "product", "side", "balance", "rate", "maturity"}, set(), "rolling contract")
    if row["side"] not in ("asset", "liability") or parse_date(row["maturity"]) < day:
        raise ValueError("contract requires a valid side and maturity on/after opening")
    return {"id": _name(row["id"], "contract ID"), "product": _name(row["product"], "product"),
            "side": row["side"], "balance": _positive(row["balance"], "balance"),
            "rate": finite_number(row["rate"], "contract rate"), "maturity": row["maturity"]}


def _events(rows, start, end, *, actual):
    if not isinstance(rows, list):
        raise ValueError("event input must be a list")
    result = defaultdict(list)
    for event in rows:
        fields = {"reset": {"id", "rate"}, "exit": {"id", "amount"},
                  "originate": {"contract"}, "renew": {"contract", "parent"}}
        if not isinstance(event, dict) or event.get("kind") not in fields:
            raise ValueError("unknown rolling event")
        kind = event["kind"]
        exact_keys(event, {"date", "known_on", "kind"} | fields[kind], set(), "rolling event")
        day, known = parse_date(event["date"]), parse_date(event["known_on"])
        if not start <= day < end:
            raise ValueError("event date outside the requested horizon")
        if actual and known >= _month_date(day.replace(day=1), 1):
            raise ValueError("actual event must be available by month close")
        if kind in ("originate", "renew"):
            _contract(event["contract"], day)
            if parse_date(event["contract"]["maturity"]) <= day:
                raise ValueError("issued contract maturity must follow issue date")
            if kind == "renew":
                _name(event["parent"], "renewal parent")
        else:
            _name(event["id"], "event contract")
            if kind == "exit":
                _positive(event["amount"], "exit principal")
            else:
                finite_number(event["rate"], "reset rate")
        result[day].append(event)
    return result


def _advance(state, day, events):
    ledger, maturities = [], {}
    def record(row, kind, before, previous_rate, parent=None):
        ledger.append({"date": day.isoformat(), "kind": kind, "id": row["id"], "product": row["product"],
                       "side": row["side"], "opening": before, "closing": row["balance"],
                       "rate_before": previous_rate, "rate_after": row["rate"], "parent": parent})

    for row in state.values():
        if row["maturity"] == day.isoformat() and row["balance"] > 0:
            before = row["balance"]
            maturities[row["id"]] = before
            row["balance"] = 0.
            record(row, "maturity", before, row["rate"])
    for event in events:
        kind = event["kind"]
        if kind in ("originate", "renew"):
            row = _contract(event["contract"], day)
            if row["id"] in state:
                raise ValueError("issued contract ID must be unique over the book lifetime")
            parent = event.get("parent")
            if kind == "renew":
                if parent not in maturities or row["balance"] > maturities[parent] + 1e-9:
                    raise ValueError("renewal exceeds same-day matured principal or lacks a matured parent")
                if (row["product"], row["side"]) != (state[parent]["product"], state[parent]["side"]):
                    raise ValueError("renewal must preserve parent product and side")
                maturities[parent] -= row["balance"]
            state[row["id"]] = row
            record(row, kind, 0., None, parent)
        else:
            row = state.get(event["id"])
            if row is None or row["balance"] <= 0:
                raise ValueError(f"{kind} requires an active contract")
            before, rate = row["balance"], row["rate"]
            if kind == "reset":
                row["rate"] = event["rate"]
            else:
                if event["amount"] > before:
                    raise ValueError("exit exceeds outstanding balance")
                row["balance"] -= event["amount"]
            record(row, kind, before, rate)
    return ledger


def _balances(state):
    by_product = defaultdict(float)
    for row in state.values():
        by_product[row["product"]] += row["balance"]
    return by_product


def _daily(forecast, actual, totals):
    for identifier in sorted(forecast.keys() | actual.keys()):
        f, a = forecast.get(identifier), actual.get(identifier)
        if f and a and (f["product"], f["side"]) != (a["product"], a["side"]):
            raise ValueError("forecast and actual contract identity have conflicting product or side")
        product = (a or f)["product"]
        sign = 1. if (a or f)["side"] == "asset" else -1.
        fb, ab = (f["balance"] if f else 0.), (a["balance"] if a else 0.)
        fr = f["rate"] if fb else (a or f)["rate"]
        ar = a["rate"] if ab else fr
        row = totals[product]
        row["forecast_interest"] += sign * fb * fr / 365
        row["actual_interest"] += sign * ab * ar / 365
        row["balance_effect"] += sign * (ab - fb) * fr / 365
        row["rate_effect"] += sign * ab * (ar - fr) / 365


def _check(actual, expected, tol, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tol):
        raise ValueError(f"{label} failed: {actual} versus {expected}")


def rollforward_boundaries(start, end):
    first, last = parse_date(start), parse_date(end)
    if first.day != 1 or last.day != 1 or last <= first:
        raise ValueError("rolling horizon must contain complete calendar months")
    count = (last.year - first.year) * 12 + last.month - first.month
    return [_month_date(first, offset) for offset in range(count + 1)]


def _active_contracts(state):
    return [row.copy() for row in state.values() if row["balance"] > 0]


def analyze_rollforward(config, *, include_boundaries=False):
    exact_keys(config, {"source_kind", "description", "currency", "start", "end", "opening",
                        "planned", "actual", "controls"}, set(), "rolling book")
    if config["source_kind"] not in ("synthetic", "provided") or config["currency"] != "CNY":
        raise ValueError("expected CNY book and synthetic or provided evidence")
    _name(config["description"], "evidence description")
    boundaries = rollforward_boundaries(config["start"], config["end"])
    start, end = boundaries[0], boundaries[-1]
    if not isinstance(config["opening"], list) or not config["opening"]:
        raise ValueError("opening contract list must be nonempty")
    opening = [_contract(row, start) for row in config["opening"]]
    state = {row["id"]: row for row in opening}
    if len(state) != len(opening):
        raise ValueError("duplicate opening contract ID")
    planned = _events(config["planned"], start, end, actual=False)
    actual = _events(config["actual"], start, end, actual=True)
    sides = {}
    contracts = list(opening)
    for stream in (planned, actual):
        contracts.extend(e["contract"] for items in stream.values() for e in items if "contract" in e)
    for row in contracts:
        if sides.setdefault(row["product"], row["side"]) != row["side"]:
            raise ValueError("each product control must identify a single asset or liability side")
    months, events = [], []
    for month, next_month in zip(boundaries[:-1], boundaries[1:], strict=True):
        forecast = copy.deepcopy(state)
        opening_contracts = _active_contracts(state) if include_boundaries else None
        opening_balances = _balances(state)
        totals = defaultdict(lambda: dict.fromkeys(("forecast_interest", "actual_interest", "balance_effect", "rate_effect"), 0.))
        activity = defaultdict(lambda: dict.fromkeys(("reset", "exit", "maturity", "originate", "renew"), 0.))
        day = month
        while day < next_month:
            _advance(forecast, day, [e for e in planned.get(day, ()) if e["known_on"] <= month.isoformat()])
            for event in _advance(state, day, actual.get(day, ())):
                activity[event["product"]][event["kind"]] += event["closing"] - event["opening"]
                events.append(event)
            _daily(forecast, state, totals)
            day += timedelta(days=1)
        controls = config["controls"].get(month.isoformat()) if isinstance(config["controls"], dict) else None
        exact_keys(controls, set(totals), set(), "monthly product controls")
        closing, projected = _balances(state), _balances(forecast)
        products = []
        for name in sorted(totals):
            detail = totals[name]
            variance = detail["actual_interest"] - detail["forecast_interest"]
            _check(variance, detail["balance_effect"] + detail["rate_effect"], 1e-6, "interest attribution")
            _check(closing[name], opening_balances[name] + math.fsum(activity[name].values()), 1e-6, "principal ledger")
            exact_keys(controls[name], {"closing", "interest"}, set(), "closing control")
            for key, amount in (("closing", closing[name]), ("interest", detail["actual_interest"])):
                _check(amount, finite_number(controls[name][key], key), .005000001, f"{month} {name} {key} control")
            products.append({"product": name, "side": sides[name], "opening": opening_balances[name], "closing": closing[name],
                             "forecast_closing": projected[name], **activity[name], **detail, "variance": variance})
        months.append({"start": month.isoformat(), "end_exclusive": next_month.isoformat(), "products": products,
                       **{k: math.fsum(p[k] for p in products) for k in ("actual_interest", "forecast_interest", "variance",
                                                                         "rate_effect", "balance_effect")}})
        if include_boundaries:
            months[-1]["opening_contracts"] = opening_contracts
            months[-1]["closing_contracts"] = _active_contracts(state)
    exact_keys(config["controls"], {m["start"] for m in months}, set(), "monthly controls")
    return {"schema_version": 1, "task": "alm_rollforward", "currency": "CNY", "evidence": config["source_kind"],
            "description": config["description"], "months": months, "actual_events": events,
            "closing_contracts": list(state.values()), "controls_passed": True,
            "basis": "ACT/365F daily accrued, events before accrual; forecast frozen at month opening; external controls checked to half a cent"}
