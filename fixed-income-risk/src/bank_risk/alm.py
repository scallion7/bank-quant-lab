"""Synthetic banking-book EVE, runoff accrual NII and two distinct gap ladders.

Fixed and floating loan/deposit pools share the dated cashflow valuation layer.
Future floating coupons use a single discount/projection curve. An already
started coupon must use an explicitly supplied known fixing, even in stress.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field, replace
from datetime import date
from numbers import Integral

import numpy as np
import QuantLib as ql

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
    calendar: str = "US_FED"
    day_count: str = "ACT/365F"
    reset_months: int | None = None
    index: str = "curve"
    annual_prepayment: float = 0.0
    annual_withdrawal: float = 0.0
    withdrawal_interest_rate: float | None = None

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
        if self.calendar not in ("US_FED", "CN_IB"):
            raise ValueError("calendar must be US_FED or CN_IB")
        if self.day_count not in ("ACT/365F", "ACT/360"):
            raise ValueError("day_count must be ACT/365F or ACT/360")
        if self.reset_months is None:
            object.__setattr__(self, "reset_months", self.payment_months)
        if (isinstance(self.reset_months, bool) or not isinstance(self.reset_months, Integral)
                or self.reset_months not in (1, 3, 6, 12)):
            raise ValueError("reset_months must be one of 1, 3, 6, 12")
        if not isinstance(self.index, str) or not self.index.strip():
            raise ValueError("index must be nonempty text")
        for name in ("annual_prepayment", "annual_withdrawal"):
            value = finite_number(getattr(self, name), name, minimum=0)
            if value > 1:
                raise ValueError(f"{name} must be <= 1")
            object.__setattr__(self, name, value)
        if (self.side == "asset" and (self.annual_withdrawal or self.withdrawal_interest_rate is not None)
                or self.side == "liability" and self.annual_prepayment):
            raise ValueError("prepayment belongs to assets; early withdrawal belongs to liabilities")
        if self.withdrawal_interest_rate is not None:
            object.__setattr__(self, "withdrawal_interest_rate",
                               finite_number(self.withdrawal_interest_rate, "withdrawal_interest_rate"))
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
        contract_schedule(self)
        schedule = contract_schedule(self, self.reset_months)
        if any(day not in schedule[:-1] for day in fixings):
            raise ValueError("historical fixing dates must be contractual period starts")


def contract_schedule(contract: ALMContract, months_per_period: int | None = None) -> tuple[date, ...]:
    """Regular maturity-anchored monthly grid; stub contracts are rejected."""
    months = ((contract.maturity_date.year - contract.start_date.year) * 12
              + contract.maturity_date.month - contract.start_date.month)
    step = contract.payment_months if months_per_period is None else months_per_period
    if (contract.start_date >= contract.maturity_date or months <= 0 or months > 1200
            or months % step):
        raise ValueError("contract must have regular periods and term at most 100 years")
    if contract.end_of_month and any(
        day.day != calendar.monthrange(day.year, day.month)[1]
        for day in (contract.start_date, contract.maturity_date)
    ):
        raise ValueError("end_of_month requires start and maturity at month end")
    schedule = tuple(_month_date(contract.maturity_date, -offset, contract.end_of_month)
                     for offset in range(months, -1, -step))
    if schedule[0] != contract.start_date:
        raise ValueError("start_date is off the regular maturity-anchored grid; stubs unsupported")
    return schedule


def business_calendar(name: str):
    if name == "US_FED":
        return ql.UnitedStates(ql.UnitedStates.FederalReserve)
    if name == "CN_IB":
        return ql.China(ql.China.IB)
    raise ValueError("unknown business calendar")


def payment_date(day: date, calendar_name: str) -> date:
    if calendar_name == "US_FED":
        return following_payment_date(day)
    adjusted = business_calendar(calendar_name).adjust(ql.Date(day.day, day.month, day.year), ql.Following)
    return date(adjusted.year(), adjusted.month(), adjusted.dayOfMonth())


def _index_paths(paths: dict | None, as_of: date) -> dict:
    if paths is None:
        return {}
    if not isinstance(paths, dict):
        raise ValueError("index_paths must be an object")
    result = {}
    for name, rows in paths.items():
        if not isinstance(name, str) or not name.strip() or name == "curve":
            raise ValueError("projection index names must be nonempty and not curve")
        if not isinstance(rows, list) or not rows:
            raise ValueError("index projection paths must be nonempty lists")
        previous = None
        parsed = []
        for row in rows:
            exact_keys(row, {"date", "rate"}, set(), "index path")
            day = parse_date(row["date"])
            if day < as_of or (previous is not None and day <= previous):
                raise ValueError("index projection dates must be increasing and >= as_of")
            parsed.append({"date": day.isoformat(), "rate": finite_number(row["rate"], "index rate")})
            previous = day
        result[name] = parsed
    return result


def index_rate(paths: dict, name: str, day: date) -> float:
    available = [row for row in paths.get(name, []) if parse_date(row["date"]) <= day]
    if not available:
        raise ValueError(f"missing explicit projection for {name} at {day.isoformat()}")
    return available[-1]["rate"]


def project_contract(
    contract: ALMContract, curve: DateCurve, as_of: date, *,
    projection_curve: DateCurve | None = None, index_paths: dict | None = None,
) -> tuple[tuple[ScheduledCashflow, ...], list[dict]]:
    """Remaining cashflows and auditable coupon sources; no past rate backfilling."""
    if not isinstance(contract, ALMContract):
        raise ValueError("contract must be ALMContract")
    valid_date(as_of, "as_of")
    if not isinstance(curve, DateCurve) or curve.reference_date != as_of:
        raise ValueError("curve reference_date must equal as_of")
    if contract.start_date > as_of:
        raise ValueError("banking book only supports contracts already started at as_of")
    return _project(contract, curve, as_of, projection_curve=projection_curve, index_paths=index_paths)


def _project(contract, curve, as_of, *, projection_curve=None, index_paths=None, new_business=False):
    projection_curve = curve if projection_curve is None else projection_curve
    if not isinstance(projection_curve, DateCurve) or projection_curve.reference_date != as_of:
        raise ValueError("projection curve reference_date must equal as_of")
    paths = _index_paths(index_paths, as_of)
    if any(day > as_of for day in contract.historical_fixings):
        raise ValueError("historical_fixings cannot contain future fixing dates")
    schedule = contract_schedule(contract)
    resets = contract_schedule(contract, contract.reset_months)
    periods = len(schedule) - 1
    flows, details = [], []
    outstanding = contract.notional
    for index, (start, end) in enumerate(zip(schedule, schedule[1:])):
        opening = outstanding
        if opening == 0:
            break
        if contract.principal_profile == "equal_principal":
            principal = opening if index == periods - 1 else min(opening, contract.notional / periods)
        else:
            principal = opening if index == periods - 1 else 0.0
        scheduled_principal = principal
        exit_rate = contract.annual_prepayment or contract.annual_withdrawal
        exposed_days = max((end - max(start, as_of)).days, 0)
        early = (opening - principal) * (1 - (1 - exit_rate) ** (exposed_days / 365))
        principal = finite_sum((principal, early), "total principal repayment")
        outstanding = finite_number(opening - principal, "outstanding principal", minimum=0)
        payment = payment_date(end, contract.calendar)
        if payment <= as_of:
            continue
        boundaries = [start, *(d for d in resets if start < d < end), end]
        denominator = 365 if contract.day_count == "ACT/365F" else 360
        for a, b in zip(boundaries, boundaries[1:]):
            reset_index = max(i for i, d in enumerate(resets[:-1]) if d <= a)
            reset, next_reset = resets[reset_index:reset_index + 2]
            if contract.rate_type == "fixed":
                rate, source = contract.fixed_rate, "fixed_contract"
            elif reset <= as_of and not new_business:
                if reset not in contract.historical_fixings:
                    raise ValueError(f"{contract.name}: missing known fixing for {reset.isoformat()}")
                rate, source = contract.historical_fixings[reset] + contract.spread, "known_fixing"
            elif contract.index != "curve":
                rate, source = index_rate(paths, contract.index, reset) + contract.spread, "explicit_index_path"
            else:
                fraction = (next_reset - reset).days / denominator
                rate = finite_number(
                    (projection_curve.discount_date(reset) / projection_curve.discount_date(next_reset) - 1)
                    / fraction + contract.spread, "projected floating rate")
                source = "single_curve_forward" if projection_curve is curve else "projection_curve_forward"
            interest = finite_number(opening * rate * (b - a).days / denominator, "contract interest")
            if contract.withdrawal_interest_rate is not None and early:
                interest = finite_number(interest + early * (contract.withdrawal_interest_rate - rate)
                                         * (b - a).days / denominator, "withdrawal-adjusted interest")
            flow = ScheduledCashflow(a, b, payment, interest, principal if b == end else 0.)
            flows.append(flow)
            details.append({**flow.as_dict(), "opening_principal": opening, "coupon_rate": rate,
                            "rate_source": source, "reset_date": reset.isoformat(),
                            "scheduled_principal": scheduled_principal if b == end else 0.,
                            "early_principal": early if b == end else 0.,
                            "day_count": contract.day_count, "calendar": contract.calendar})
    return tuple(flows), details


def _parse_contract(row: dict) -> ALMContract:
    common = {"name", "side", "notional", "start_date", "maturity_date", "payment_months",
              "principal_profile", "rate_type"}
    conventions = {"end_of_month", "calendar", "day_count", "reset_months", "index",
                   "annual_prepayment", "annual_withdrawal", "withdrawal_interest_rate"}
    exact_keys(row, common, {"fixed_rate", "spread", "historical_fixings"} | conventions, "contract")
    if row["rate_type"] == "fixed":
        exact_keys(row, common | {"fixed_rate"}, conventions, "fixed contract")
    elif row["rate_type"] == "floating":
        exact_keys(row, common | {"spread", "historical_fixings"}, conventions, "floating contract")
    if not isinstance(row.get("historical_fixings", {}), dict):
        raise ValueError("historical_fixings must map ISO dates to known rates")
    return ALMContract(
        name=row["name"], side=row["side"], notional=row["notional"],
        start_date=parse_date(row["start_date"]), maturity_date=parse_date(row["maturity_date"]),
        payment_months=row["payment_months"], principal_profile=row["principal_profile"],
        rate_type=row["rate_type"], fixed_rate=row.get("fixed_rate"), spread=row.get("spread", 0.0),
        historical_fixings={parse_date(day): rate for day, rate in row.get("historical_fixings", {}).items()},
        end_of_month=row.get("end_of_month", False),
        calendar=row.get("calendar", "US_FED"), day_count=row.get("day_count", "ACT/365F"),
        reset_months=row.get("reset_months"), index=row.get("index", "curve"),
        annual_prepayment=row.get("annual_prepayment", 0.), annual_withdrawal=row.get("annual_withdrawal", 0.),
        withdrawal_interest_rate=row.get("withdrawal_interest_rate"),
    )


def _inputs(config: dict) -> tuple:
    exact_keys(config, {"book_name", "currency", "as_of", "curve", "contracts"},
               {"scenario_set", "scenarios", "projection_curve", "index_paths", "risk", "hedging",
                "non_maturity_deposits", "balance_sheet", "behavior_mode", "behavior_sensitivity"}, "ALM config")
    if not isinstance(config["book_name"], str) or not config["book_name"].strip():
        raise ValueError("book_name must be nonempty text")
    if config["currency"] not in ("USD", "CNY"):
        raise ValueError("ALM supports explicitly USD or CNY contracts only")
    as_of = parse_date(config["as_of"])
    if config["currency"] == "USD":
        settlement_date(as_of, 0)
    elif not business_calendar("CN_IB").isBusinessDay(ql.Date(as_of.day, as_of.month, as_of.year)):
        raise ValueError("CNY as_of must be a CN_IB business day")
    curve = _curve_input(config["curve"], as_of)
    if not isinstance(config["contracts"], list) or not (config["contracts"] or config.get("non_maturity_deposits")):
        raise ValueError("contracts must be a list and the book must have contracts or deposits")
    contracts = [_parse_contract({"calendar": "CN_IB", **row} if config["currency"] == "CNY" else row)
                 for row in config["contracts"]]
    if len({contract.name for contract in contracts}) != len(contracts):
        raise ValueError("contract names must be unique")
    return contracts, curve, _month_date(as_of, 12)


def _curve_input(row: dict, as_of: date) -> DateCurve:
    exact_keys(row, {"source", "description", "tenors", "rates"}, set(), "ALM curve")
    if row["source"] not in ("synthetic", "cfets_model"):
        raise ValueError("ALM curve source must be synthetic or cfets_model")
    if not isinstance(row["description"], str) or not row["description"].strip():
        raise ValueError("curve description must be nonempty text")
    for key in ("tenors", "rates"):
        if not isinstance(row[key], list) or len(row[key]) < 2:
            raise ValueError(f"curve {key} must be a list with at least two nodes")
    zero = ZeroCurve(tuple(finite_number(x, "tenor") for x in row["tenors"]),
                     tuple(finite_number(x, "rate") for x in row["rates"]))
    return DateCurve(as_of, zero)


def _monthly(flows, as_of: date) -> list[dict]:
    return [{"start": _month_date(as_of, month).isoformat(),
             "end": _month_date(as_of, month + 1).isoformat(),
             "interest": interest_accrual(flows, _month_date(as_of, month),
                                           _month_date(as_of, month + 1))}
            for month in range(12)]


def _measure(contracts: list[ALMContract], curve: DateCurve, horizon: date, *,
             projection_curve: DateCurve | None = None, index_paths: dict | None = None) -> tuple:
    rows, assets, liabilities, income, expense = [], [], [], [], []
    for contract in contracts:
        flows, details = project_contract(contract, curve, curve.reference_date,
                                          projection_curve=projection_curve, index_paths=index_paths)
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
                     "calendar": contract.calendar, "day_count": contract.day_count,
                     "index": contract.index, "reset_months": contract.reset_months,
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


def _flows_from_rows(rows):
    return tuple(ScheduledCashflow(parse_date(r["accrual_start"]), parse_date(r["accrual_end"]),
                                   parse_date(r["payment_date"]), r["interest_amount"], r["principal_amount"])
                 for r in rows)


def _aggregate(rows):
    def total(field, side):
        return finite_sum((r[field] for r in rows if r["side"] == side), field)
    assets, liabilities = total("pv", "asset"), total("pv", "liability")
    income, expense = total("interest_12m", "asset"), total("interest_12m", "liability")
    return {"asset_pv": assets, "liability_pv": liabilities, "eve": finite_sum((assets, -liabilities), "EVE"),
            "interest_income_12m": income, "interest_expense_12m": expense,
            "nii_12m": finite_sum((income, -expense), "NII")}


def _reference_rate(projection, paths, index, start, end):
    if index != "curve":
        return index_rate(paths, index, start)
    return finite_number((projection.discount_date(start) / projection.discount_date(end) - 1)
                         / ((end - start).days / 365), "reference rate")


def _nmd_specs(config):
    specs = config.get("non_maturity_deposits", [])
    if not isinstance(specs, list):
        raise ValueError("non_maturity_deposits must be a list")
    result = []
    for row in specs:
        if not isinstance(row, dict):
            raise ValueError("NMD spec must be an object")
        spec = dict(row)
        market = spec.pop("calendar", "CN_IB" if config["currency"] == "CNY" else "US_FED")
        business_calendar(market)
        index = spec.pop("index", "curve")
        if not isinstance(index, str) or not index:
            raise ValueError("NMD index must be nonempty text")
        result.append((spec, market, index))
    return result


def _renewals(config, contracts, specs, rows, curve, projection, paths, horizon, behavior_mode, *, trace_bridges=False):
    from .alm_behavior import constant_balance_projection, project_nmd

    settings = config["balance_sheet"]
    exact_keys(settings, {"mode", "borrowing_rate", "lending_rate", "renewal_spreads"}, set(), "balance_sheet")
    if settings["mode"] != "constant":
        raise ValueError("balance_sheet.mode must be constant; omit it for runoff-only")
    spreads = settings["renewal_spreads"]
    expected = {c.name for c in contracts if c.rate_type == "fixed"}
    exact_keys(spreads, expected, set(), "renewal_spreads")
    spreads = {name: finite_number(value, "renewal spread") for name, value in spreads.items()}
    by_name = {c.name: c for c in contracts}
    deposits = {spec["name"]: (spec, market, index) for spec, market, index in specs}

    def new_business(name, start, amount):
        if name in deposits:
            spec, market, index = deposits[name]
            reference = _reference_rate(projection, paths, index, start, _month_date(start, 1))
            initial = spec["initial_rate"] + spec["beta"] * (reference - spec["initial_reference_rate"])
            initial = max(spec.get("rate_floor", -float("inf")), min(spec.get("rate_cap", float("inf")), initial))
            renewed = {**spec, "balance": amount, "initial_reference_rate": reference, "initial_rate": initial}
            return project_nmd(renewed, start,
                               lambda a, b: _reference_rate(projection, paths, index, a, b),
                               lambda day: payment_date(day, market), behavior_mode=behavior_mode)
        original = by_name[name]
        months = (original.maturity_date.year - original.start_date.year) * 12 + original.maturity_date.month - original.start_date.month
        # Renew at the actual contractual exit date; retain full original term.
        # An arbitrary exit date need not be month end, so its own day anchors the grid.
        end_of_month = start.day == calendar.monthrange(start.year, start.month)[1]
        renewed = replace(original, notional=amount, start_date=start,
                          maturity_date=_month_date(start, months, end_of_month),
                          historical_fixings={}, end_of_month=end_of_month)
        def project(item):
            return _project(item, curve, curve.reference_date, projection_curve=projection,
                            index_paths=paths, new_business=True)
        if renewed.rate_type == "fixed":
            zero, _ = project(replace(renewed, fixed_rate=0.))
            unit, _ = project(replace(renewed, fixed_rate=1.))
            pv0, pv1 = value_cashflows(zero, curve, curve.reference_date), value_cashflows(unit, curve, curve.reference_date)
            annuity = finite_number(pv1 - pv0, "renewal coupon annuity", minimum=0)
            if annuity == 0:
                raise ValueError("renewal coupon has no positive annuity")
            par = (amount * curve.discount_date(start) - pv0) / annuity
            renewed = replace(renewed, fixed_rate=finite_number(par + spreads[name], "renewal fixed rate"))
        return project(renewed)

    products = [{"name": row["name"], "side": row["side"], "opening_principal": row["accruing_principal"],
                 "flows": _flows_from_rows(row["remaining_cashflows"])} for row in rows]
    return constant_balance_projection(products, curve.reference_date, horizon, new_business,
                                        borrowing_rate=settings["borrowing_rate"], lending_rate=settings["lending_rate"],
                                        trace_bridges=trace_bridges)


def _evaluate_book(config, contracts, specs, curve, projection, paths, horizon, behavior_mode, *, trace_bridges=False):
    from .alm_behavior import project_nmd

    if behavior_mode not in ("fixed", "dynamic"):
        raise ValueError("behavior_mode must be fixed or dynamic")
    _, rows = _measure(contracts, curve, horizon, projection_curve=projection, index_paths=paths)
    for spec, market, index in specs:
        flows, details = project_nmd(spec, curve.reference_date,
                                    lambda a, b: _reference_rate(projection, paths, index, a, b),
                                    lambda day: payment_date(day, market), behavior_mode=behavior_mode)
        pv = value_cashflows(flows, curve, curve.reference_date)
        interest = interest_accrual(flows, curve.reference_date, horizon)
        rows.append({"name": spec["name"], "side": "liability", "rate_type": "administered",
                     "principal_profile": "behavioral_runoff", "calendar": market,
                     "day_count": spec.get("day_count", "ACT/365F"), "index": index, "reset_months": 1,
                     "notional": spec["balance"], "accruing_principal": spec["balance"],
                     "pending_principal": 0., "remaining_principal": spec["balance"],
                     "pv": pv, "signed_pv": -pv, "interest_12m": interest, "signed_interest_12m": -interest,
                     "remaining_cashflows": details, "monthly": _monthly(flows, curve.reference_date)})
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("contract and NMD names must be unique")
    base, monthly = _aggregate(rows), _monthly_totals(rows)
    result = {"base": base, "contracts": rows, "monthly": monthly}
    if "balance_sheet" in config:
        operating = _renewals(config, contracts, specs, rows, curve, projection, paths, horizon, behavior_mode,
                             trace_bridges=trace_bridges)
        operating["nii_12m"] = finite_sum((base["nii_12m"], operating["incremental_nii"]), "operating NII")
        for current, runoff in zip(operating["monthly"], monthly, strict=True):
            current["nii"] = finite_sum((runoff["nii"], current["incremental_nii"]), "operating monthly NII")
        result["operating"] = operating
    return result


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
        exact_keys(spec, {"name", "tenors", "shocks_bps"}, {"target"}, "scenario")
        target = spec.get("target", "joint")
        if target not in ("discount", "projection", "joint"):
            raise ValueError("scenario target must be discount, projection or joint")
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
                       "rule_version": family, "target": target, "anchor_tenors": times.tolist(),
                       "anchor_shocks_bps": shocks.tolist(),
                       "shock_bps": np.interp(tenors, times, shocks).tolist()})
    return result


def _shift_model_curve(curve, definition):
    original = np.array(curve.zero_curve.tenors)
    anchors = np.array(definition["anchor_tenors"])
    covered = anchors[(anchors >= original[0]) & (anchors <= original[-1])]
    tenors = np.unique(np.concatenate((original, covered)))
    rates = np.interp(tenors, original, curve.zero_curve.rates)
    rates += np.interp(tenors, anchors, definition["anchor_shocks_bps"]) * 1e-4
    return DateCurve(curve.reference_date, ZeroCurve(tuple(tenors), tuple(rates)))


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

    by_name = {row["name"]: row for row in rows}
    for contract in contracts:
        row = by_name[contract.name]
        schedule = contract_schedule(contract, contract.reset_months)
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
    for row in rows:
        if row["rate_type"] != "administered":
            continue
        next_reset = _month_date(as_of, 1)
        for flow in row["remaining_cashflows"]:
            payment = parse_date(flow["payment_date"])
            amount = flow["principal_amount"]
            add(maturity, payment, amount, "liability")
            repricing_date = (min(payment, next_reset)
                              if parse_date(flow["accrual_end"]) > next_reset else payment)
            add(repricing, repricing_date, amount, "liability")
    for ladder in (maturity, repricing):
        cumulative = 0.0
        for row in ladder:
            row["gap"] = finite_number(row["assets"] - row["liabilities"], "gap")
            cumulative = finite_sum((cumulative, row["gap"]), "cumulative gap")
            row["cumulative_gap"] = cumulative
    return repricing, maturity


def analyze_alm(config: dict, *, market: dict | None = None) -> dict:
    """Evaluate a declared book; optional market inputs never trigger network IO."""
    if not isinstance(config, dict):
        raise ValueError("ALM config must be an object")
    provenance = None
    if "market_data" in config:
        if market is None:
            raise ValueError("market_data requires the verified raw input; use bank-risk alm with --config")
        from .alm_market import market_config

        config, provenance = market_config(config, market)
    elif market is not None:
        raise ValueError("market input requires market_data settings")
    contracts, curve, horizon = _inputs(config)
    projection = _curve_input(config["projection_curve"], curve.reference_date) if "projection_curve" in config else curve
    paths = _index_paths(config.get("index_paths"), curve.reference_date)
    specs = _nmd_specs(config)
    mode = config.get("behavior_mode", "dynamic")

    def evaluate(discount_curve, projection_curve, index_paths, behavior_mode="dynamic"):
        return _evaluate_book(config, contracts, specs, discount_curve, projection_curve, index_paths,
                              horizon, behavior_mode)

    evaluated = evaluate(curve, projection, paths, mode)
    base, rows = evaluated["base"], evaluated["contracts"]
    tenors = np.asarray(curve.zero_curve.tenors)
    monthly = _monthly_totals(rows)
    scenarios = []
    definitions = _model_scenarios(config, tenors)
    history = provenance["historical_scenarios"] if provenance else []
    if history:
        for item in history:
            definition = _model_scenarios({"scenario_set": "model_v2", "scenarios": [
                {key: item[key] for key in ("name", "tenors", "shocks_bps")}]}, tenors)[0]
            definition.update(family="historical_zero_change", history_start=item["history_start"],
                              history_end=item["history_end"])
            definitions.append(definition)
    if len({d["name"] for d in definitions}) != len(definitions):
        raise ValueError("configured and historical scenario names must be unique")
    for definition in definitions:
        stressed = (_shift_model_curve(curve, definition)
                    if definition["target"] in ("discount", "joint") else curve)
        stress_projection = (_shift_model_curve(projection, definition)
                             if definition["target"] in ("projection", "joint") else projection)
        stress_result = evaluate(stressed, stress_projection, paths, mode)
        measures, stress_rows = stress_result["base"], stress_result["contracts"]
        stress_monthly = stress_result["monthly"]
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
        if "operating" in stress_result:
            operating = stress_result["operating"]
            scenarios[-1]["operating_nii_12m"] = operating["nii_12m"]
            scenarios[-1]["delta_operating_nii"] = operating["nii_12m"] - evaluated["operating"]["nii_12m"]
            scenarios[-1]["operating_monthly"] = operating["monthly"]
    repricing_gap, maturity_gap = _gaps(contracts, rows, curve.reference_date)
    result = {
        "schema_version": 2,
        "book_name": config["book_name"], "currency": config["currency"],
        "as_of": curve.reference_date.isoformat(), "nii_horizon_end": horizon.isoformat(),
        "provenance": {"source": config["curve"]["source"], "description": config["curve"]["description"]},
        "conventions": {
            "contracts": "synthetic fixed/floating loan and term-deposit pools; positive principal, signed sides",
            "interest": "per-contract ACT/365F or ACT/360 on unadjusted periods; Following on US_FED or CN_IB",
            "floating": "known reset fixing if reset <= as_of; future projection forwards or explicit index paths",
            "eve": "asset PV minus liability PV; remaining payments strictly after as_of",
            "nii": "12 calendar month runoff accrual income minus expense; partial periods by actual overlap days",
            "balance_sheet": "base is runoff; operating, if present, adds explicit renewal/bridge interest only to NII",
            "repricing_gap": "future-reset principal at next reset; installments ending by reset and fixed principal at payment",
            "maturity_gap": "principal payment dates, with right-inclusive calendar-month bucket boundaries",
            "stress": "model zero-rate shocks; not regulatory scenarios or capital calculations",
            "limitations": "synthetic book; no credit losses, calibrated customer behavior or regulatory certification",
        },
        "contracts": rows, "base": base, "monthly": monthly, "scenarios": scenarios,
        "repricing_gap": repricing_gap, "maturity_gap": maturity_gap,
        "behavior_mode": mode,
    }
    if provenance is not None:
        # Historical shocks already appear above; source evidence holds a reference, not duplicate rows.
        result["provenance"] = {key: value for key, value in provenance.items() if key != "historical_scenarios"}
        result["provenance"]["historical_scenario_names"] = [row["name"] for row in history]
    if "operating" in evaluated:
        result["operating"] = evaluated["operating"]
    risk_settings = config.get("risk", {})
    if not isinstance(risk_settings, dict):
        raise ValueError("risk must be an object")
    nii_basis = risk_settings.get("nii_basis", "runoff")
    if nii_basis not in ("runoff", "constant") or (nii_basis == "constant" and "operating" not in evaluated):
        raise ValueError("risk nii_basis must be runoff, or constant with configured balance_sheet")

    def risk_evaluate(dc, pc, index_paths, behavior_mode):
        value = evaluate(dc, pc, index_paths, behavior_mode)
        if nii_basis == "constant":
            value["base"] = {**value["base"], "nii_12m": value["operating"]["nii_12m"]}
        return value

    if "risk" in config:
        from .alm_risk import risk_report

        settings = config["risk"]
        exact_keys(settings, {"key_tenors"}, {"bump_bps", "floor_rate", "behavior_modes", "nii_basis"}, "risk")
        result["risk"] = risk_report(risk_evaluate, discount_curve=curve, projection_curve=projection,
                                     index_paths=paths, currency=config["currency"],
                                     **{k: v for k, v in settings.items() if k != "nii_basis"})
        result["risk"]["nii_basis"] = nii_basis
    if "hedging" in config:
        from .alm_risk import basel_scenarios, hedge_report

        hedge = config["hedging"]
        exact_keys(hedge, {"instruments", "settings"}, {"joint_weights"}, "hedging")
        if "risk" not in config:
            raise ValueError("hedging requires risk key_tenors and nii_basis")
        validation = basel_scenarios(config["currency"], floor_rate=risk_settings.get("floor_rate"))
        validation += [{"name": "discount_basis_up", "kind": "parallel", "shock_bps": 75., "target": "discount"},
                       {"name": "projection_basis_down", "kind": "parallel", "shock_bps": -50., "target": "projection"}]
        validation += [{"name": item["name"], "kind": "custom", "tenors": item["tenors"],
                        "shocks_bps": item["shocks_bps"]} for item in history]
        result["hedging"] = hedge_report(
            risk_evaluate, discount_curve=curve, projection_curve=projection, index_paths=paths,
            currency=config["currency"], key_tenors=risk_settings["key_tenors"],
            instrument_specs=hedge["instruments"], settings=hedge["settings"],
            joint_weights=hedge.get("joint_weights", (0., .25, .5, .75, 1.)),
            behavior_mode=mode, validation_scenarios=validation,
            bump_bps=risk_settings.get("bump_bps", 1.), floor_rate=risk_settings.get("floor_rate"))
        result["hedging"]["nii_basis"] = nii_basis
    if "behavior_sensitivity" in config:
        grid = config["behavior_sensitivity"]
        if not isinstance(grid, list):
            raise ValueError("behavior_sensitivity must be a list")
        comparisons, labels = [], set()
        for case in grid:
            exact_keys(case, {"name", "deposit", "overrides"}, set(), "behavior sensitivity")
            if not isinstance(case["name"], str) or not case["name"] or case["name"] in labels:
                raise ValueError("sensitivity names must be unique nonempty text")
            labels.add(case["name"])
            exact_keys(case["overrides"], set(), {"beta", "lag_months", "core_fraction", "core_runoff_annual",
                                                "noncore_runoff_annual", "terminal_months", "runoff_sensitivity_per_100bp"},
                       "behavior sensitivity overrides")
            if case["deposit"] not in {spec["name"] for spec, _, _ in specs}:
                raise ValueError("unknown sensitivity deposit")
            modified = [({**spec, **case["overrides"]} if spec["name"] == case["deposit"] else spec, market, index)
                        for spec, market, index in specs]
            value = _evaluate_book(config, contracts, modified, curve, projection, paths, horizon, mode)
            comparisons.append({**case, **value["base"], "delta_eve": value["base"]["eve"] - base["eve"],
                                "delta_nii": value["base"]["nii_12m"] - base["nii_12m"],
                                "operating_nii_12m": value.get("operating", {}).get("nii_12m")})
        result["behavior_sensitivity"] = comparisons
    return result
