"""Contract dates and regular-period accrual, with independent QL references."""

import math
from datetime import date, datetime, timedelta

import pytest
import QuantLib as ql

from bank_risk.core import ZeroCurve
from bank_risk.dated import (
    DateCurve,
    DatedBond,
    accrued_interest,
    coupon_schedule,
    dated_cashflows,
    following_payment_date,
    parse_date,
    settlement_date,
    value_dated_bond,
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


def dated_curve(reference=date(2026, 6, 18), rate=0.04):
    return DateCurve(reference, ZeroCurve((1 / 365, 0.5, 1, 5, 10), (rate,) * 5))


def test_reference_date_discount_is_one_and_future_uses_act365f():
    curve = dated_curve()
    assert curve.discount_date(curve.reference_date) == 1
    leap_reference = dated_curve(date(2024, 2, 28))
    assert leap_reference.discount_date(date(2024, 3, 1)) == pytest.approx(math.exp(-0.04 * 2 / 365))
    with pytest.raises(ValueError, match="before"):
        curve.discount_date(date(2026, 6, 17))
    with pytest.raises(ValueError):
        DateCurve(datetime(2026, 6, 18), curve.zero_curve)
    with pytest.raises(TypeError, match="ZeroCurve"):
        DateCurve(date(2026, 6, 18), None)


@pytest.mark.parametrize("rate", [-0.02, 0, 0.04])
def test_zero_coupon_prices_are_hand_discount_ratios_with_settlement_gap(rate):
    b = bond(dated_date=date(2025, 6, 30), maturity_date=date(2027, 6, 30), coupon_rate=0)
    curve = dated_curve(rate=rate)
    settlement = date(2026, 6, 22)
    result = value_dated_bond(b, curve, settlement)
    expected_dirty = b.notional * math.exp(-rate * (b.maturity_date - settlement).days / 365)
    expected_pv = b.notional * math.exp(-rate * (b.maturity_date - curve.reference_date).days / 365)
    assert result["dirty_value"] == pytest.approx(expected_dirty, abs=1e-8)
    assert result["valuation_pv"] == pytest.approx(expected_pv, abs=1e-8)
    assert result["clean_value"] == result["dirty_value"]
    assert result["accrued_interest"] == 0
    assert result["dirty_price"] == pytest.approx(100 * expected_dirty / b.notional)


def test_same_payment_day_is_excluded_but_accrual_uses_new_contract_period():
    b = bond(dated_date=date(2023, 11, 15), maturity_date=date(2028, 11, 15), end_of_month=False)
    curve = dated_curve(date(2026, 11, 13))
    settle = settlement_date(curve.reference_date, 1)
    assert settle == date(2026, 11, 16)
    result = value_dated_bond(b, curve, settle)
    due = next(f for f in result["cashflows"] if f["accrual_end"] == date(2026, 11, 15))
    assert due["payment_date"] == settle
    assert not due["included"]
    assert due["discount_factor"] is None
    assert due["settlement_pv"] == 0
    assert result["accrued_interest"] == pytest.approx(20_000 / 181)
    assert result["dirty_value"] - result["clean_value"] == pytest.approx(result["accrued_interest"])
    assert result["dirty_price"] - result["clean_price"] == pytest.approx(result["accrued_per_100"])
    assert result["valuation_pv"] == pytest.approx(
        result["dirty_value"] * result["settlement_discount_factor"], abs=1e-8
    )
    before = value_dated_bond(b, curve, curve.reference_date)
    assert next(f for f in before["cashflows"] if f["payment_date"] == settle)["included"]


@pytest.mark.parametrize("reference,settlement", [
    (date(2026, 6, 19), date(2026, 6, 22)),  # Reference holiday
    (date(2026, 6, 18), date(2026, 6, 20)),  # Settlement weekend
    (date(2026, 6, 22), date(2026, 6, 18)),  # Time reversed
    (date(2023, 8, 30), date(2023, 8, 31)),  # Before dated_date
    (date(2028, 8, 30), date(2028, 8, 31)),  # Nominal maturity
])
def test_impossible_trades_and_settlements_fail(reference, settlement):
    with pytest.raises(ValueError):
        value_dated_bond(bond(), dated_curve(reference), settlement)


def test_gsw_like_curve_does_not_silently_invent_short_end():
    curve = DateCurve(date(2026, 6, 18), ZeroCurve((1, 10), (0.04, 0.04)))
    with pytest.raises(ValueError, match="outside"):
        value_dated_bond(bond(), curve, date(2026, 6, 22))  # Settlement DF missing
    with pytest.raises(ValueError, match="outside"):
        value_dated_bond(bond(), curve, curve.reference_date)  # Future coupon DF missing


def test_curve_must_cover_adjusted_payment_beyond_nominal_maturity():
    b = bond(dated_date=date(2023, 8, 31), maturity_date=date(2024, 8, 31))
    reference = date(2024, 8, 30)
    curve = DateCurve(reference, ZeroCurve((0.5 / 365, 1 / 365), (0.04, 0.04)))
    with pytest.raises(ValueError, match="outside"):
        value_dated_bond(b, curve, reference)  # Payment is Sep 3, beyond Aug 31 support.


@pytest.mark.parametrize("rates", [
    [0.04] * 9,
    [-0.02] * 9,
    [0.02, 0.021, 0.022, 0.025, 0.03, 0.031, 0.036, 0.038, 0.04],
])
@pytest.mark.parametrize("reference,lag", [(date(2026, 6, 18), 1), (date(2026, 11, 13), 1)])
def test_prices_and_entitlement_match_quantlib_full_cashflows(rates, reference, lag):
    b = bond(dated_date=date(2023, 11, 15), maturity_date=date(2028, 11, 15), end_of_month=False)
    days = [1, 30, 90, 182, 365, 730, 1095, 1825, 3650]
    curve = DateCurve(reference, ZeroCurve(tuple(d / 365 for d in days), tuple(rates)))
    settle = settlement_date(reference, lag)
    result = value_dated_bond(b, curve, settle)
    schedule = ql.Schedule(qdate(b.dated_date), qdate(b.maturity_date), ql.Period(6, ql.Months),
                           ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                           ql.DateGeneration.Backward, b.end_of_month)
    ref_bond = ql.FixedRateBond(1, b.notional, schedule, [b.coupon_rate],
                                ql.ActualActual(ql.ActualActual.Bond, schedule),
                                ql.Following, 100, qdate(b.dated_date),
                                ql.UnitedStates(ql.UnitedStates.FederalReserve))
    ref_curve = ql.ZeroCurve([qdate(reference)] + [qdate(reference + timedelta(days=d)) for d in days],
                             [rates[0]] + rates, ql.Actual365Fixed(), ql.NullCalendar(),
                             ql.Linear(), ql.Continuous, ql.Annual)
    leg = ref_bond.cashflows()
    ref_dirty = ql.CashFlows.npv(leg, ref_curve, False, qdate(settle), qdate(settle))
    ref_pv = ql.CashFlows.npv(leg, ref_curve, False, qdate(settle), qdate(reference))
    ref_clean_price = ql.BondFunctions.cleanPrice(ref_bond, ref_curve, qdate(settle))
    assert result["dirty_value"] == pytest.approx(ref_dirty, rel=1e-12, abs=1e-8)
    assert result["valuation_pv"] == pytest.approx(ref_pv, rel=1e-12, abs=1e-8)
    assert result["clean_price"] == pytest.approx(ref_clean_price, rel=1e-12, abs=1e-10)
    assert result["accrued_per_100"] == pytest.approx(
        ref_bond.accruedAmount(qdate(settle)), rel=1e-12, abs=1e-10)


def test_discount_or_price_overflow_fails_and_large_quotes_do_not_overflow_spuriously():
    with pytest.raises(ValueError, match="discount"):
        value_dated_bond(bond(), dated_curve(rate=-10000), date(2026, 6, 22))
    b = bond(coupon_rate=0, notional=1e307)
    result = value_dated_bond(b, dated_curve(), date(2026, 6, 22))
    assert math.isfinite(result["dirty_price"])
    assert result["dirty_price"] < 100
    with pytest.raises(ValueError, match="present value"):
        value_dated_bond(bond(coupon_rate=0, notional=1e308), dated_curve(rate=-1), date(2026, 6, 22))
