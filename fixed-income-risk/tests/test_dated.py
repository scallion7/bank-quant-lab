"""Contract dates and regular-period accrual, with independent QL references."""

from datetime import date, datetime

import pytest
import QuantLib as ql

from bank_risk.dated import (
    DatedBond,
    accrued_interest,
    coupon_schedule,
    dated_cashflows,
    following_payment_date,
    parse_date,
    settlement_date,
)


def bond(**changes):
    return DatedBond(**{
        "name": "regular", "dated_date": date(2023, 8, 31),
        "maturity_date": date(2028, 8, 31), "coupon_rate": 0.04,
        "notional": 1_000_000, "end_of_month": True, **changes,
    })


def qdate(day):
    return ql.Date(day.day, day.month, day.year)


def test_exact_date_parser_and_leap_year():
    assert parse_date("2024-02-29") == date(2024, 2, 29)
    assert parse_date("1901-01-01") == date(1901, 1, 1)
    assert parse_date("2199-12-31") == date(2199, 12, 31)


@pytest.mark.parametrize("value", ["2023-02-29", "2024-2-29", "2024-02-29 ",
                                    "2024-02-29T00:00:00", "1900-12-31", "2200-01-01",
                                    20240229, None, date(2024, 2, 29)])
def test_invalid_or_ambiguous_dates_are_rejected(value):
    with pytest.raises(ValueError):
        parse_date(value)


def test_end_of_month_schedule_uses_actual_february_end_without_business_adjustment():
    dates = coupon_schedule(bond())
    assert dates[:5] == (date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 31),
                         date(2025, 2, 28), date(2025, 8, 31))
    assert dates[-1] == date(2028, 8, 31)
    assert len(dates) == 11


def test_non_eom_schedule_is_anchored_and_does_not_drift_after_short_month():
    b = bond(dated_date=date(2023, 8, 30), maturity_date=date(2025, 8, 30), end_of_month=False)
    assert coupon_schedule(b) == (date(2023, 8, 30), date(2024, 2, 29), date(2024, 8, 30),
                                  date(2025, 2, 28), date(2025, 8, 30))


@pytest.mark.parametrize("changes", [
    {"dated_date": date(2024, 2, 28)},  # not EOM in the leap year; would be a short stub
    {"dated_date": date(2023, 9, 30)},
    {"dated_date": date(2023, 8, 30), "end_of_month": False},
    {"maturity_date": date(2023, 8, 31)},
    {"dated_date": date(1901, 8, 31), "maturity_date": date(2002, 8, 31)},
    {"end_of_month": 1},
    {"dated_date": datetime(2023, 8, 31)},
    {"maturity_date": "2028-08-31"},
    {"coupon_rate": True}, {"coupon_rate": "0.04"}, {"coupon_rate": -0.01},
    {"coupon_rate": float("inf")}, {"notional": 0}, {"notional": -100},
    {"notional": False}, {"notional": float("nan")}, {"notional": 10**400}, {"name": " "},
])
def test_unsupported_contracts_and_types_are_rejected(changes):
    with pytest.raises(ValueError):
        bond(**changes)


def test_calendar_distinguishes_federal_reserve_from_securities_market_holidays():
    assert settlement_date(date(2026, 7, 3), 0) == date(2026, 7, 3)
    assert settlement_date(date(2025, 4, 18), 0) == date(2025, 4, 18)  # Good Friday
    assert settlement_date(date(2026, 6, 18), 1) == date(2026, 6, 22)  # Juneteenth+weekend
    assert following_payment_date(date(2024, 8, 31)) == date(2024, 9, 3)  # Labor Day
    assert following_payment_date(date(2026, 7, 3)) == date(2026, 7, 3)
    for day in (date(2026, 6, 19), date(2026, 6, 20)):
        with pytest.raises(ValueError, match="business day"):
            settlement_date(day, 1)


@pytest.mark.parametrize("lag", [-1, 6, 1.5, True, "1"])
def test_settlement_lag_must_be_an_explicit_small_business_day_count(lag):
    with pytest.raises(ValueError, match="settlement_days"):
        settlement_date(date(2026, 6, 18), lag)


def test_payment_delay_does_not_change_coupon_or_accrual_period_and_principal_once():
    b = bond()
    flows = dated_cashflows(b)
    delayed = next(f for f in flows if f["accrual_end"] == date(2024, 8, 31))
    assert delayed["payment_date"] == date(2024, 9, 3)
    assert delayed["accrual_start"] == date(2024, 2, 29)
    assert all(f["coupon_amount"] == 20_000 for f in flows)
    assert sum(f["principal_amount"] for f in flows) == 1_000_000
    assert flows[-1]["principal_amount"] == 1_000_000
    assert accrued_interest(b, date(2024, 8, 31)) == 0
    assert accrued_interest(b, date(2024, 9, 3)) == pytest.approx(20_000 * 3 / 181)


def test_regular_accrual_matches_hand_count_and_is_not_rounded_to_market_invoice():
    b = bond(dated_date=date(2023, 11, 15), maturity_date=date(2028, 11, 15), end_of_month=False)
    assert accrued_interest(b, date(2023, 11, 15)) == 0
    assert accrued_interest(b, date(2024, 2, 29)) == pytest.approx(20_000 * 106 / 182)
    assert accrued_interest(b, date(2024, 5, 15)) == 0
    assert accrued_interest(b, date(2024, 5, 14)) == pytest.approx(20_000 * 181 / 182)
    for day in (date(2023, 11, 14), date(2028, 11, 15)):
        with pytest.raises(ValueError, match="accrual date"):
            accrued_interest(b, day)


@pytest.mark.parametrize("eom,start,maturity", [
    (True, date(2023, 8, 31), date(2028, 8, 31)),
    (False, date(2023, 11, 15), date(2028, 11, 15)),
    (False, date(2023, 8, 30), date(2028, 8, 30)),
])
def test_schedule_coupons_and_regular_accrual_match_independent_quantlib(eom, start, maturity):
    b = bond(dated_date=start, maturity_date=maturity, end_of_month=eom)
    schedule = ql.Schedule(qdate(start), qdate(maturity), ql.Period(6, ql.Months),
                           ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                           ql.DateGeneration.Backward, eom)
    assert all(schedule.isRegular(i) for i in range(1, len(schedule)))
    assert coupon_schedule(b) == tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in schedule)
    counter = ql.ActualActual(ql.ActualActual.Bond, schedule)
    reference = ql.FixedRateBond(1, b.notional, schedule, [b.coupon_rate], counter,
                                 ql.Following, 100.0, qdate(start),
                                 ql.UnitedStates(ql.UnitedStates.FederalReserve))
    coupons = [ql.as_coupon(c) for c in reference.cashflows()[:-1]]
    for flow, coupon in zip(dated_cashflows(b), coupons, strict=True):
        assert flow["coupon_amount"] == pytest.approx(coupon.amount(), abs=1e-8)
        assert qdate(flow["payment_date"]) == coupon.date()
        begin, end = flow["accrual_start"], flow["accrual_end"]
        middle = begin + (end - begin) // 2
        # Explicit contractual reference boundaries avoid payment-date selection effects.
        expected = b.notional * b.coupon_rate * counter.yearFraction(qdate(begin), qdate(middle),
                                                                     qdate(begin), qdate(end))
        assert accrued_interest(b, middle) == pytest.approx(expected, abs=1e-8)


def test_zero_coupon_and_nonfinite_cashflows():
    assert accrued_interest(bond(coupon_rate=0), date(2024, 2, 10)) == 0
    assert all(f["coupon_amount"] == 0 for f in dated_cashflows(bond(coupon_rate=0)))
    with pytest.raises(ValueError, match="cashflow"):
        dated_cashflows(bond(notional=1e308, coupon_rate=8))
    with pytest.raises(ValueError, match="cashflow"):
        dated_cashflows(bond(notional=1e308, coupon_rate=2))
