"""Regular semiannual contracts, Federal Reserve business dates and accrual.

Contract dates are unadjusted and generated from the maturity anchor.  Payment
dates are adjusted separately, with no additional interest for a delayed
payment.  This module models dated fixed-rate cashflows, not identified traded
securities. QuantLib supplies the business-day calendar only.
"""

from __future__ import annotations

import calendar
import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from numbers import Integral, Real

import QuantLib as ql

from .core import ZeroCurve


def _date(value: date, label: str) -> date:
    if type(value) is not date or not 1901 <= value.year <= 2199:
        raise ValueError(f"{label} must be a date in 1901..2199 (not datetime)")
    return value


def parse_date(value: str) -> date:
    """Read an exact ISO calendar date supported by the calendar provider."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("dates must use exact YYYY-MM-DD format")
    try:
        result = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid calendar date: {value}") from exc
    return _date(result, "date")


def _number(value: float, label: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        sign = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be finite and {sign}")
    return result


def _month_end(day: date) -> bool:
    return day.day == calendar.monthrange(day.year, day.month)[1]


def _schedule(start: date, maturity: date, end_of_month: bool) -> tuple[date, ...]:
    months = (maturity.year - start.year) * 12 + maturity.month - start.month
    if start >= maturity or months <= 0 or months % 6 or months > 1200:
        raise ValueError("contract must have regular semiannual periods and be at most 100 years")
    if end_of_month and (not _month_end(start) or not _month_end(maturity)):
        raise ValueError("end_of_month requires both dated_date and maturity_date at calendar month end")
    dates = []
    maturity_month = maturity.year * 12 + maturity.month - 1
    for step in range(months // 6, -1, -1):
        year, month_index = divmod(maturity_month - step * 6, 12)
        month = month_index + 1
        last_day = calendar.monthrange(year, month)[1]
        day = last_day if end_of_month else min(maturity.day, last_day)
        dates.append(date(year, month, day))
    if dates[0] != start:
        raise ValueError("dated_date is off the maturity-anchored semiannual grid; stub periods are unsupported")
    return tuple(dates)


@dataclass(frozen=True)
class DatedBond:
    """Positive-face USD contract with only regular semiannual coupon periods."""

    name: str
    dated_date: date
    maturity_date: date
    coupon_rate: float
    notional: float
    end_of_month: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("bond name must be a nonempty string")
        _date(self.dated_date, "dated_date")
        _date(self.maturity_date, "maturity_date")
        if not isinstance(self.end_of_month, bool):
            raise ValueError("end_of_month must be a boolean")
        object.__setattr__(self, "coupon_rate", _number(self.coupon_rate, "coupon_rate"))
        object.__setattr__(self, "notional", _number(self.notional, "notional", positive=True))
        _schedule(self.dated_date, self.maturity_date, self.end_of_month)


def coupon_schedule(bond: DatedBond) -> tuple[date, ...]:
    """Return unadjusted boundaries, including dated_date and maturity_date."""
    if not isinstance(bond, DatedBond):
        raise TypeError("bond must be a DatedBond")
    return _schedule(bond.dated_date, bond.maturity_date, bond.end_of_month)


def _ql_date(day: date) -> ql.Date:
    _date(day, "business date")
    return ql.Date(day.day, day.month, day.year)


def _python_date(day: ql.Date) -> date:
    return _date(date(day.year(), day.month(), day.dayOfMonth()), "adjusted date")


def settlement_date(trade_date: date, settlement_days: int = 1) -> date:
    """Advance a business trade date by an explicit T+n Federal Reserve lag.

    This is a model settlement rule. A Federal Reserve business day is not a
    guarantee that a particular securities market is open for trading.
    """
    trade = _ql_date(trade_date)
    if (isinstance(settlement_days, bool) or not isinstance(settlement_days, Integral)
            or not 0 <= settlement_days <= 5):
        raise ValueError("settlement_days must be an integer from 0 to 5")
    business_calendar = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    if not business_calendar.isBusinessDay(trade):
        raise ValueError("trade_date must be a Federal Reserve business day; no date adjustment is allowed")
    try:
        return _python_date(business_calendar.advance(trade, int(settlement_days), ql.Days))
    except RuntimeError as exc:
        raise ValueError("settlement_date is outside the supported calendar range") from exc


def following_payment_date(contract_date: date) -> date:
    """Move only the payment date to the next Federal Reserve business day."""
    contract = _ql_date(contract_date)
    try:
        adjusted = ql.UnitedStates(ql.UnitedStates.FederalReserve).adjust(contract, ql.Following)
        return _python_date(adjusted)
    except RuntimeError as exc:
        raise ValueError("payment_date is outside the supported calendar range") from exc


def _coupon_amount(bond: DatedBond) -> float:
    coupon = bond.notional * (bond.coupon_rate / 2)
    if not math.isfinite(coupon):
        raise ValueError("coupon cashflow amount must remain finite")
    return coupon


def dated_cashflows(bond: DatedBond) -> list[dict]:
    """Return all coupon periods and their adjusted payments; principal paid once."""
    schedule = coupon_schedule(bond)
    coupon = _coupon_amount(bond)
    result = []
    for start, end in zip(schedule, schedule[1:]):
        principal = bond.notional if end == bond.maturity_date else 0.0
        total = coupon + principal
        if not math.isfinite(total):
            raise ValueError("total cashflow amount must remain finite")
        result.append({
            "accrual_start": start, "accrual_end": end,
            "payment_date": following_payment_date(end),
            "coupon_amount": coupon, "principal_amount": principal, "total_amount": total,
        })
    return result


def accrued_interest(bond: DatedBond, day: date) -> float:
    """Regular-period Actual/Actual ICMA accrual at a calendar day.

    Accrual resets on the unadjusted contractual boundary, independently of
    payment adjustment. This mathematical helper accepts a nonbusiness day;
    the pricing entry point applies the separate settlement-date restrictions.
    """
    day = _date(day, "accrual date")
    schedule = coupon_schedule(bond)
    if not bond.dated_date <= day < bond.maturity_date:
        raise ValueError("accrual date must be on/after dated_date and before maturity_date")
    period = bisect_right(schedule, day) - 1
    start, end = schedule[period:period + 2]
    amount = _coupon_amount(bond) * ((day - start).days / (end - start).days)
    if not math.isfinite(amount):
        raise ValueError("accrued interest must remain finite")
    return amount


@dataclass(frozen=True)
class DateCurve:
    """A calendar reference date for continuous zero rates on ACT/365F times."""

    reference_date: date
    zero_curve: ZeroCurve

    def __post_init__(self) -> None:
        _date(self.reference_date, "curve reference_date")
        if not isinstance(self.zero_curve, ZeroCurve):
            raise TypeError("zero_curve must be a ZeroCurve")

    def discount_date(self, day: date) -> float:
        """Discount a covered future date, with D(reference_date)=1 exactly."""
        day = _date(day, "discount date")
        if day < self.reference_date:
            raise ValueError("discount date is before the curve reference_date")
        if day == self.reference_date:
            return 1.0
        time = (day - self.reference_date).days / 365.0
        return float(self.zero_curve.discount(time))


def _finite_amount(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} must remain finite")
    return float(value)


def value_dated_bond(bond: DatedBond, curve: DateCurve, settlement: date) -> dict:
    """Price buyer-entitled payments at settlement and at curve reference time.

    Payments on settlement are excluded explicitly. Contractual accrual remains
    independent of that entitlement rule and of payment-day adjustment. Quotes
    are per 100 face; value and accrued-interest fields are USD.
    """
    if not isinstance(bond, DatedBond) or not isinstance(curve, DateCurve):
        raise TypeError("bond and curve must be DatedBond and DateCurve objects")
    settlement = _date(settlement, "settlement date")
    # These zero-lag calls validate business days without moving either date.
    settlement_date(curve.reference_date, 0)
    settlement_date(settlement, 0)
    if not bond.dated_date <= curve.reference_date <= settlement < bond.maturity_date:
        raise ValueError("require dated_date <= reference_date <= settlement < maturity_date")
    settlement_df = curve.discount_date(settlement)
    if not math.isfinite(settlement_df) or settlement_df <= 0:
        raise ValueError("settlement discount factor must be finite and positive")
    cashflows, present_values, settlement_values = [], [], []
    for flow in dated_cashflows(bond):
        included = flow["payment_date"] > settlement
        payment_df = curve.discount_date(flow["payment_date"]) if included else None
        if included:
            reference_pv = _finite_amount(flow["total_amount"] * payment_df, "cashflow present value")
            settlement_pv = _finite_amount(reference_pv / settlement_df, "cashflow settlement value")
            present_values.append(reference_pv)
            settlement_values.append(settlement_pv)
        else:
            settlement_pv = 0.0
        cashflows.append({**flow, "included": included, "discount_factor": payment_df,
                          "settlement_pv": settlement_pv})
    try:
        dirty = _finite_amount(math.fsum(settlement_values), "dirty settlement value")
        reference_pv = _finite_amount(math.fsum(present_values), "valuation present value")
    except OverflowError as exc:
        raise ValueError("aggregate present value must remain finite") from exc
    accrued = accrued_interest(bond, settlement)
    clean = _finite_amount(dirty - accrued, "clean settlement value")

    def quote(amount: float) -> float:
        return _finite_amount((amount / bond.notional) * 100.0, "price per 100 face")

    return {
        "dirty_value": dirty, "clean_value": clean, "accrued_interest": accrued,
        "dirty_price": quote(dirty), "clean_price": quote(clean),
        "accrued_per_100": quote(accrued), "valuation_pv": reference_pv,
        "settlement_discount_factor": settlement_df, "cashflows": cashflows,
    }
