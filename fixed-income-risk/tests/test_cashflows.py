import math
from datetime import date, datetime

import pytest

from bank_risk.cashflows import (
    ScheduledCashflow,
    cash_paid,
    cashflows_from_dated_bond,
    interest_accrual,
    value_cashflows,
)
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve, DatedBond, value_dated_bond


def curve(day, rate=0.04):
    return DateCurve(day, ZeroCurve((1 / 365, 10.0), (rate, rate)))


def test_adapter_agrees_with_strict_bond_pricer_before_maturity():
    bond = DatedBond("regular", date(2024, 11, 15), date(2028, 11, 15), .045, 1_000_000)
    for day in (date(2026, 11, 13), date(2026, 11, 16), date(2027, 5, 17)):
        result = value_cashflows(cashflows_from_dated_bond(bond), curve(day), day)
        assert result == pytest.approx(value_dated_bond(bond, curve(day), day)["dirty_value"], abs=1e-8)


def test_maturity_receivable_remains_until_actual_payment_and_original_pricer_stays_strict():
    bond = DatedBond("weekend", date(2025, 11, 21), date(2026, 11, 21), .06, 1000)
    flows = cashflows_from_dated_bond(bond)
    saturday, monday = date(2026, 11, 21), date(2026, 11, 23)
    assert flows[-1].payment_date == monday
    assert value_cashflows(flows, curve(saturday), saturday) == pytest.approx(1030 * math.exp(-.04 * 2 / 365))
    assert value_cashflows(flows, curve(monday), monday) == 0
    with pytest.raises(ValueError):
        value_dated_bond(bond, curve(monday), monday)
    assert cash_paid(flows, date(2026, 11, 20), monday) == (30, 1000)
    assert cash_paid(flows, monday, date(2026, 11, 24)) == (0, 0)


def test_accrual_uses_contract_days_and_stops_at_maturity_despite_delayed_payment():
    flow = ScheduledCashflow(date(2026, 5, 21), date(2026, 11, 21), date(2026, 11, 23), 30, 1000)
    assert interest_accrual([flow], date(2026, 5, 21), date(2026, 11, 21)) == 30
    assert interest_accrual([flow], date(2026, 11, 20), date(2026, 11, 23)) == pytest.approx(30 / 184)
    assert interest_accrual([flow], date(2026, 11, 21), date(2026, 11, 23)) == 0
    assert interest_accrual([flow], date(2026, 4, 1), date(2026, 12, 1)) == 30


def test_empty_remaining_book_and_signed_interest():
    day = date(2026, 11, 16)
    assert value_cashflows([], curve(day), day) == 0
    flow = ScheduledCashflow(date(2026, 11, 1), date(2026, 12, 1), date(2026, 12, 1), -5, 100)
    assert interest_accrual([flow], date(2026, 11, 1), date(2026, 11, 16)) == -2.5
    assert value_cashflows([flow], curve(day, 0), day) == 95


@pytest.mark.parametrize("changes", [
    {"accrual_start": datetime(2026, 1, 1)},
    {"accrual_end": date(2025, 12, 1)},
    {"payment_date": date(2026, 1, 15)},
    {"interest_amount": float("nan")},
    {"interest_amount": True},
    {"principal_amount": -1},
    {"principal_amount": float("inf")},
    {"interest_amount": 1e308, "principal_amount": 1e308},
])
def test_invalid_cashflows_fail(changes):
    values = dict(accrual_start=date(2026, 1, 1), accrual_end=date(2026, 2, 1),
                  payment_date=date(2026, 2, 2), interest_amount=1, principal_amount=100)
    with pytest.raises(ValueError):
        ScheduledCashflow(**(values | changes))


def test_invalid_valuation_and_interval_fail_without_extrapolation():
    day = date(2026, 11, 16)
    flow = ScheduledCashflow(day, date(2027, 11, 16), date(2027, 11, 16), 5, 100)
    with pytest.raises(ValueError, match="reference_date"):
        value_cashflows([flow], curve(day), date(2026, 11, 17))
    short = DateCurve(day, ZeroCurve((1 / 365, .5), (.04, .04)))
    with pytest.raises(ValueError, match="outside"):
        value_cashflows([flow], short, day)
    with pytest.raises(ValueError, match="on or before"):
        cash_paid([flow], date(2026, 11, 17), day)
    with pytest.raises(ValueError, match="ScheduledCashflow"):
        value_cashflows([{}], curve(day), day)
