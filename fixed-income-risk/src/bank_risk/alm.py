"""Synthetic banking-book EVE, runoff accrual NII and two distinct gap ladders.

Fixed and floating loan/deposit pools share the dated cashflow valuation layer.
Future floating coupons use a single discount/projection curve. An already
started coupon must use an explicitly supplied known fixing, even in stress.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date
from numbers import Integral

import numpy as np

from .cashflows import (
    ScheduledCashflow,
    exact_keys,
    finite_number,
    finite_sum,
    interest_accrual,
    valid_date,
    value_cashflows,
)
from .core import ZeroCurve
from .dated import DateCurve, following_payment_date, parse_date, settlement_date


def _month_date(anchor: date, offset: int, end_of_month: bool = False) -> date:
    year, month_index = divmod(anchor.year * 12 + anchor.month - 1 + offset, 12)
    month = month_index + 1
    if not 1901 <= year <= 2199:
        raise ValueError("schedule date is outside 1901..2199")
    last = calendar.monthrange(year, month)[1]
    return date(year, month, last if end_of_month else min(anchor.day, last))


@dataclass(frozen=True)
class ALMContract:
    name: str
    side: str
    notional: float
    start_date: date
    maturity_date: date
    payment_months: int
    principal_profile: str
    rate_type: str
    fixed_rate: float | None = None
    spread: float = 0.0
    historical_fixings: dict[date, float] = field(default_factory=dict)
    end_of_month: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("contract name must be nonempty text")
        if self.side not in ("asset", "liability"):
            raise ValueError("side must be asset or liability")
        notional = finite_number(self.notional, "notional", minimum=0)
        if notional == 0:
            raise ValueError("notional must be strictly positive")
        object.__setattr__(self, "notional", notional)
        valid_date(self.start_date, "start_date")
        valid_date(self.maturity_date, "maturity_date")
        if (isinstance(self.payment_months, bool) or not isinstance(self.payment_months, Integral)
                or self.payment_months not in (1, 3, 6, 12)):
            raise ValueError("payment_months must be one of 1, 3, 6, 12")
        if self.principal_profile not in ("bullet", "equal_principal"):
            raise ValueError("principal_profile must be bullet or equal_principal")
        if self.rate_type not in ("fixed", "floating"):
            raise ValueError("rate_type must be fixed or floating")
        if not isinstance(self.end_of_month, bool):
            raise ValueError("end_of_month must be boolean")
        if not isinstance(self.historical_fixings, dict):
            raise ValueError("historical_fixings must be an object")
        fixings = {}
        for day, rate in self.historical_fixings.items():
            fixings[valid_date(day, "fixing date")] = finite_number(rate, "fixing rate")
        object.__setattr__(self, "historical_fixings", fixings)
        spread = finite_number(self.spread, "spread")
        object.__setattr__(self, "spread", spread)
        if self.rate_type == "fixed":
            object.__setattr__(self, "fixed_rate", finite_number(self.fixed_rate, "fixed_rate"))
            if fixings or spread != 0:
                raise ValueError("fixed contracts cannot have floating spread or historical fixings")
        elif self.fixed_rate is not None:
            raise ValueError("floating contracts cannot have fixed_rate")
        schedule = contract_schedule(self)
        if any(day not in schedule[:-1] for day in fixings):
            raise ValueError("historical fixing dates must be contractual period starts")


def contract_schedule(contract: ALMContract) -> tuple[date, ...]:
    """Regular maturity-anchored monthly grid; stub contracts are rejected."""
    months = ((contract.maturity_date.year - contract.start_date.year) * 12
              + contract.maturity_date.month - contract.start_date.month)
    if (contract.start_date >= contract.maturity_date or months <= 0 or months > 1200
            or months % contract.payment_months):
        raise ValueError("contract must have regular periods and term at most 100 years")
    if contract.end_of_month and any(
        day.day != calendar.monthrange(day.year, day.month)[1]
        for day in (contract.start_date, contract.maturity_date)
    ):
        raise ValueError("end_of_month requires start and maturity at month end")
    schedule = tuple(_month_date(contract.maturity_date, -offset, contract.end_of_month)
                     for offset in range(months, -1, -contract.payment_months))
    if schedule[0] != contract.start_date:
        raise ValueError("start_date is off the regular maturity-anchored grid; stubs unsupported")
    return schedule


def project_contract(
    contract: ALMContract, curve: DateCurve, as_of: date,
) -> tuple[tuple[ScheduledCashflow, ...], list[dict]]:
    """Remaining cashflows and auditable coupon sources; no past rate backfilling."""
    if not isinstance(contract, ALMContract):
        raise ValueError("contract must be ALMContract")
    valid_date(as_of, "as_of")
    if not isinstance(curve, DateCurve) or curve.reference_date != as_of:
        raise ValueError("curve reference_date must equal as_of")
    if contract.start_date > as_of:
        raise ValueError("banking book only supports contracts already started at as_of")
    if any(day > as_of for day in contract.historical_fixings):
        raise ValueError("historical_fixings cannot contain future fixing dates")
    schedule = contract_schedule(contract)
    periods = len(schedule) - 1
    flows, details = [], []
    outstanding = contract.notional
    for index, (start, end) in enumerate(zip(schedule, schedule[1:])):
        opening = outstanding
        if contract.principal_profile == "equal_principal":
            principal = opening if index == periods - 1 else contract.notional / periods
        else:
            principal = opening if index == periods - 1 else 0.0
        outstanding = finite_number(opening - principal, "outstanding principal", minimum=0)
        payment = following_payment_date(end)
        if payment <= as_of:
            continue
        fraction = (end - start).days / 365
        if contract.rate_type == "fixed":
            rate, source = contract.fixed_rate, "fixed_contract"
        elif start <= as_of:
            if start not in contract.historical_fixings:
                raise ValueError(f"{contract.name}: missing known fixing for {start.isoformat()}")
            rate, source = contract.historical_fixings[start] + contract.spread, "known_fixing"
        else:
            rate = finite_number(
                (curve.discount_date(start) / curve.discount_date(end) - 1) / fraction
                + contract.spread, "projected floating rate",
            )
            source = "single_curve_forward"
        interest = finite_number(opening * rate * fraction, "contract interest")
        flow = ScheduledCashflow(start, end, payment, interest, principal)
        flows.append(flow)
        details.append({**flow.as_dict(), "opening_principal": opening, "coupon_rate": rate,
                        "rate_source": source})
    return tuple(flows), details


def _parse_contract(row: dict) -> ALMContract:
    common = {"name", "side", "notional", "start_date", "maturity_date", "payment_months",
              "principal_profile", "rate_type"}
    exact_keys(row, common, {"fixed_rate", "spread", "historical_fixings", "end_of_month"}, "contract")
    if row["rate_type"] == "fixed":
        exact_keys(row, common | {"fixed_rate"}, {"end_of_month"}, "fixed contract")
    elif row["rate_type"] == "floating":
        exact_keys(row, common | {"spread", "historical_fixings"}, {"end_of_month"}, "floating contract")
    if not isinstance(row.get("historical_fixings", {}), dict):
        raise ValueError("historical_fixings must map ISO dates to known rates")
    return ALMContract(
        name=row["name"], side=row["side"], notional=row["notional"],
        start_date=parse_date(row["start_date"]), maturity_date=parse_date(row["maturity_date"]),
        payment_months=row["payment_months"], principal_profile=row["principal_profile"],
        rate_type=row["rate_type"], fixed_rate=row.get("fixed_rate"), spread=row.get("spread", 0.0),
        historical_fixings={parse_date(day): rate for day, rate in row.get("historical_fixings", {}).items()},
        end_of_month=row.get("end_of_month", False),
    )


def _inputs(config: dict) -> tuple:
    exact_keys(config, {"book_name", "currency", "as_of", "curve", "contracts"},
               {"scenario_set", "scenarios"}, "ALM config")
    if not isinstance(config["book_name"], str) or not config["book_name"].strip():
        raise ValueError("book_name must be nonempty text")
    if config["currency"] != "USD":
        raise ValueError("ALM supports explicitly USD contracts only")
    as_of = parse_date(config["as_of"])
    settlement_date(as_of, 0)
    row = config["curve"]
    exact_keys(row, {"source", "description", "tenors", "rates"}, set(), "ALM curve")
    if row["source"] != "synthetic":
        raise ValueError("ALM curve must explicitly be synthetic")
    if not isinstance(row["description"], str) or not row["description"].strip():
        raise ValueError("curve description must be nonempty text")
    for key in ("tenors", "rates"):
        if not isinstance(row[key], list) or len(row[key]) < 2:
            raise ValueError(f"curve {key} must be a list with at least two nodes")
    zero = ZeroCurve(tuple(finite_number(x, "tenor") for x in row["tenors"]),
                     tuple(finite_number(x, "rate") for x in row["rates"]))
    if not isinstance(config["contracts"], list) or not config["contracts"]:
        raise ValueError("contracts must be a nonempty list")
    contracts = [_parse_contract(row) for row in config["contracts"]]
    if len({contract.name for contract in contracts}) != len(contracts):
        raise ValueError("contract names must be unique")
    return contracts, DateCurve(as_of, zero), _month_date(as_of, 12)


def _monthly(flows, as_of: date) -> list[dict]:
    return [{"start": _month_date(as_of, month).isoformat(),
             "end": _month_date(as_of, month + 1).isoformat(),
             "interest": interest_accrual(flows, _month_date(as_of, month),
                                           _month_date(as_of, month + 1))}
            for month in range(12)]


def _measure(contracts: list[ALMContract], curve: DateCurve, horizon: date) -> tuple:
    rows, assets, liabilities, income, expense = [], [], [], [], []
    for contract in contracts:
        flows, details = project_contract(contract, curve, curve.reference_date)
        pv = value_cashflows(flows, curve, curve.reference_date)
        accrued = interest_accrual(flows, curve.reference_date, horizon)
        (assets if contract.side == "asset" else liabilities).append(pv)
        (income if contract.side == "asset" else expense).append(accrued)
        pending = finite_sum((f.principal_amount for f in flows
                              if f.accrual_end <= curve.reference_date), "pending principal")
        unpaid = finite_sum((f.principal_amount for f in flows), "remaining principal")
        sign = 1 if contract.side == "asset" else -1
        rows.append({"name": contract.name, "side": contract.side,
                     "rate_type": contract.rate_type, "principal_profile": contract.principal_profile,
                     "notional": contract.notional, "pv": pv, "interest_12m": accrued,
                     "signed_pv": pv * sign, "signed_interest_12m": accrued * sign,
                     "accruing_principal": finite_number(unpaid - pending, "accruing principal"),
                     "pending_principal": pending, "remaining_principal": unpaid,
                     "monthly": _monthly(flows, curve.reference_date),
                     "remaining_cashflows": details})
    asset_pv, liability_pv = finite_sum(assets, "asset PV"), finite_sum(liabilities, "liability PV")
    interest_income = finite_sum(income, "interest income")
    interest_expense = finite_sum(expense, "interest expense")
    return {
        "asset_pv": asset_pv, "liability_pv": liability_pv,
        "eve": finite_number(asset_pv - liability_pv, "EVE"),
        "interest_income_12m": interest_income, "interest_expense_12m": interest_expense,
        "nii_12m": finite_number(interest_income - interest_expense, "NII"),
    }, rows


def _monthly_totals(rows: list[dict]) -> list[dict]:
    months = []
    for index in range(12):
        income = finite_sum((r["monthly"][index]["interest"] for r in rows
                             if r["side"] == "asset"), "monthly income")
        expense = finite_sum((r["monthly"][index]["interest"] for r in rows
                              if r["side"] == "liability"), "monthly expense")
        months.append({"start": rows[0]["monthly"][index]["start"],
                       "end": rows[0]["monthly"][index]["end"],
                       "interest_income": income, "interest_expense": expense,
                       "nii": finite_number(income - expense, "monthly NII")})
    return months


def _model_scenarios(config: dict, tenors: np.ndarray) -> list[dict]:
    family = config.get("scenario_set", "legacy_v1")
    if family not in ("legacy_v1", "model_v2"):
        raise ValueError("unknown scenario_set")
    anchors = (float(tenors[0]), float(tenors[-1])) if family == "legacy_v1" else (1 / 365, 10.)
    specs = config.get("scenarios", [
        {"name": "parallel_up_100bp", "tenors": list(anchors), "shocks_bps": [100., 100.]},
        {"name": "parallel_down_100bp", "tenors": list(anchors), "shocks_bps": [-100., -100.]},
        {"name": "steepener", "tenors": list(anchors), "shocks_bps": [-50., 50.]},
        {"name": "flattener", "tenors": list(anchors), "shocks_bps": [50., -50.]},
    ])
    if not isinstance(specs, list) or not specs:
        raise ValueError("scenarios must be a nonempty list")
    names, result = set(), []
    for spec in specs:
        exact_keys(spec, {"name", "tenors", "shocks_bps"}, set(), "scenario")
        name = spec["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("scenario names must be unique nonempty strings")
        names.add(name)
        if not all(isinstance(spec[k], list) for k in ("tenors", "shocks_bps")):
            raise ValueError("scenario tenors and shocks_bps must be lists")
        times = np.array([finite_number(x, "shock tenor", minimum=0) for x in spec["tenors"]])
        shocks = np.array([finite_number(x, "shock bp") for x in spec["shocks_bps"]])
        if len(times) < 2 or len(times) != len(shocks) or not np.all(np.diff(times) > 0):
            raise ValueError("scenario requires at least two strictly increasing aligned tenors")
        result.append({"name": name, "family": "custom" if "scenarios" in config else family,
                       "rule_version": family, "anchor_tenors": times.tolist(),
                       "anchor_shocks_bps": shocks.tolist(),
                       "shock_bps": np.interp(tenors, times, shocks).tolist()})
    return result


def _gaps(contracts: list[ALMContract], rows: list[dict], as_of: date) -> tuple:
    boundaries = [("0-3m", _month_date(as_of, 3)), ("3-12m", _month_date(as_of, 12)),
                  ("1-3y", _month_date(as_of, 36)), ("3-5y", _month_date(as_of, 60)),
                  (">5y", None)]
    maturity = [{"bucket": name, "assets": 0.0, "liabilities": 0.0} for name, _ in boundaries]
    repricing = [{"bucket": name, "assets": 0.0, "liabilities": 0.0} for name, _ in boundaries]

    def add(target, day, amount, side):
        index = next(i for i, (_, limit) in enumerate(boundaries) if limit is None or day <= limit)
        key = "assets" if side == "asset" else "liabilities"
        target[index][key] = finite_sum((target[index][key], amount), "gap amount")

    for contract, row in zip(contracts, rows, strict=True):
        schedule = contract_schedule(contract)
        next_reset = next((day for day in schedule[:-1] if day > as_of), None)
        for flow in row["remaining_cashflows"]:
            amount = flow["principal_amount"]
            if amount == 0:
                continue
            payment = parse_date(flow["payment_date"])
            add(maturity, payment, amount, contract.side)
            repricing_date = payment
            # The installment ending at the next reset does not reset: it has
            # stopped accruing and is only awaiting its adjusted payment date.
            if (contract.rate_type == "floating" and next_reset is not None
                    and parse_date(flow["accrual_end"]) > next_reset):
                repricing_date = min(payment, next_reset)
            add(repricing, repricing_date, amount, contract.side)
    for ladder in (maturity, repricing):
        cumulative = 0.0
        for row in ladder:
            row["gap"] = finite_number(row["assets"] - row["liabilities"], "gap")
            cumulative = finite_sum((cumulative, row["gap"]), "cumulative gap")
            row["cumulative_gap"] = cumulative
    return repricing, maturity


def analyze_alm(config: dict) -> dict:
    """Price a synthetic runoff book and four model zero-rate stress scenarios."""
    contracts, curve, horizon = _inputs(config)
    base, rows = _measure(contracts, curve, horizon)
    tenors = np.asarray(curve.zero_curve.tenors)
    monthly = _monthly_totals(rows)
    scenarios = []
    for definition in _model_scenarios(config, tenors):
        stressed = DateCurve(curve.reference_date, curve.zero_curve.shifted(definition["shock_bps"]))
        measures, stress_rows = _measure(contracts, stressed, horizon)
        stress_monthly = _monthly_totals(stress_rows)
        for original, current in zip(monthly, stress_monthly, strict=True):
            current["delta_nii"] = finite_number(current["nii"] - original["nii"], "monthly delta")
        contributions = [{"name": b["name"], "side": b["side"],
                          "delta_eve": finite_number(s["signed_pv"] - b["signed_pv"], "contract delta EVE"),
                          "delta_nii": finite_number(s["signed_interest_12m"] - b["signed_interest_12m"],
                                                     "contract delta NII")}
                         for b, s in zip(rows, stress_rows, strict=True)]
        scenarios.append({
            **definition, **measures, "monthly": stress_monthly, "contributions": contributions,
            "delta_eve": finite_number(measures["eve"] - base["eve"], "delta EVE"),
            "delta_nii": finite_number(measures["nii_12m"] - base["nii_12m"], "delta NII"),
        })
    repricing_gap, maturity_gap = _gaps(contracts, rows, curve.reference_date)
    return {
        "schema_version": 2,
        "book_name": config["book_name"], "currency": config["currency"],
        "as_of": curve.reference_date.isoformat(), "nii_horizon_end": horizon.isoformat(),
        "provenance": {"source": config["curve"]["source"], "description": config["curve"]["description"]},
        "conventions": {
            "contracts": "synthetic fixed/floating loan and term-deposit pools; positive principal, signed sides",
            "interest": "ACT/365 on unadjusted regular contractual periods; payment Following Federal Reserve",
            "floating": "period-start known fixing if start <= as_of; future simple forwards from one curve",
            "eve": "asset PV minus liability PV; remaining payments strictly after as_of",
            "nii": "12 calendar month runoff accrual income minus expense; partial periods by actual overlap days",
            "balance_sheet": "no new business, rollover, principal reinvestment or cash-account interest",
            "repricing_gap": "future-reset principal at next reset; installments ending by reset and fixed principal at payment",
            "maturity_gap": "principal payment dates, with right-inclusive calendar-month bucket boundaries",
            "stress": "model zero-rate shocks; not regulatory scenarios or capital calculations",
            "limitations": "no credit, prepayment, deposit behavior, optionality or multiple projection curves",
        },
        "contracts": rows, "base": base, "monthly": monthly, "scenarios": scenarios,
        "repricing_gap": repricing_gap, "maturity_gap": maturity_gap,
    }
