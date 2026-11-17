"""Shared dated cashflows for lifecycle accounting and synthetic bank contracts.

This layer values remaining payments, including a maturity receivable awaiting
its adjusted payment date. It does not relax the traded-bond pricer's maturity,
settlement, clean-price or accrued-interest rules.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from numbers import Real

from .dated import DateCurve, DatedBond, dated_cashflows


def valid_date(value: date, label: str) -> date:
    if type(value) is not date or not 1901 <= value.year <= 2199:
        raise ValueError(f"{label} must be a date in 1901..2199")
    return value


def finite_number(value: float, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return result


def finite_sum(values: Iterable[float], label: str) -> float:
    try:
        return finite_number(math.fsum(values), label)
    except OverflowError as exc:
        raise ValueError(f"{label} must remain finite") from exc


def exact_keys(value: dict, required: set[str], optional: set[str], label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} object keys must be strings")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{label}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")


@dataclass(frozen=True)
class ScheduledCashflow:
    """Interest accrues over [start, end); principal is a separate cash transfer."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    interest_amount: float
    principal_amount: float

    def __post_init__(self) -> None:
        valid_date(self.accrual_start, "accrual_start")
        valid_date(self.accrual_end, "accrual_end")
        valid_date(self.payment_date, "payment_date")
        if not self.accrual_start < self.accrual_end <= self.payment_date:
            raise ValueError("require accrual_start < accrual_end <= payment_date")
        interest = finite_number(self.interest_amount, "interest_amount")
        principal = finite_number(self.principal_amount, "principal_amount", minimum=0.0)
        finite_sum((interest, principal), "cashflow total")
        object.__setattr__(self, "interest_amount", interest)
        object.__setattr__(self, "principal_amount", principal)

    @property
    def total_amount(self) -> float:
        return finite_sum((self.interest_amount, self.principal_amount), "cashflow total")

    def as_dict(self) -> dict:
        return {
            "accrual_start": self.accrual_start.isoformat(),
            "accrual_end": self.accrual_end.isoformat(),
            "payment_date": self.payment_date.isoformat(),
            "interest_amount": self.interest_amount,
            "principal_amount": self.principal_amount,
            "total_amount": self.total_amount,
        }


def _flows(flows: Iterable[ScheduledCashflow]) -> tuple[ScheduledCashflow, ...]:
    try:
        result = tuple(flows)
    except TypeError as exc:
        raise ValueError("cashflows must be an iterable of ScheduledCashflow") from exc
    if not all(isinstance(flow, ScheduledCashflow) for flow in result):
        raise ValueError("cashflows must contain only ScheduledCashflow")
    return result


def cashflows_from_dated_bond(bond: DatedBond) -> tuple[ScheduledCashflow, ...]:
    """Adapt the existing contract schedule without generating another schedule."""
    return tuple(ScheduledCashflow(
        row["accrual_start"], row["accrual_end"], row["payment_date"],
        row["coupon_amount"], row["principal_amount"],
    ) for row in dated_cashflows(bond))


def value_cashflows(
    flows: Iterable[ScheduledCashflow], curve: DateCurve, as_of: date,
) -> float:
    """Closing PV: payments on as_of have already been paid and are excluded."""
    valid_date(as_of, "as_of")
    if not isinstance(curve, DateCurve) or curve.reference_date != as_of:
        raise ValueError("curve must be a DateCurve with reference_date equal to as_of")
    return finite_sum(
        (flow.total_amount * curve.discount_date(flow.payment_date)
         for flow in _flows(flows) if flow.payment_date > as_of), "cashflow PV",
    )


def _interval(start: date, end: date) -> None:
    valid_date(start, "interval start")
    valid_date(end, "interval end")
    if start > end:
        raise ValueError("interval start must be on or before end")


def interest_accrual(flows: Iterable[ScheduledCashflow], start: date, end: date) -> float:
    """Contract interest earned over [start, end), independently of payment date."""
    _interval(start, end)
    return finite_sum((
        flow.interest_amount * max(
            (min(end, flow.accrual_end) - max(start, flow.accrual_start)).days, 0,
        ) / (flow.accrual_end - flow.accrual_start).days
        for flow in _flows(flows)
    ), "interest accrual")


def cash_paid(
    flows: Iterable[ScheduledCashflow], start: date, end: date,
) -> tuple[float, float]:
    """Interest and principal paid in (start, end], before end's closing trades."""
    _interval(start, end)
    paid = tuple(flow for flow in _flows(flows) if start < flow.payment_date <= end)
    return (finite_sum((flow.interest_amount for flow in paid), "paid interest"),
            finite_sum((flow.principal_amount for flow in paid), "paid principal"))
