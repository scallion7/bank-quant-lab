"""Analytic settlement risk checks, including the negative short-end exposure."""

import math
from datetime import date

import numpy as np
import pytest

from bank_risk.core import BP, ZeroCurve
from bank_risk.dated import (
    DateCurve,
    DatedBond,
    coupon_schedule,
    dated_cashflows,
    following_payment_date,
    settlement_date,
    value_dated_bond,
)
from bank_risk.dated_risk import dated_risk, dirty_values


def zero_bond(notional=1_000_000):
    return DatedBond("zero", date(2025, 6, 30), date(2027, 6, 30), 0, notional, True)


def curve(rates=None, reference=date(2026, 6, 18)):
    tenors = (1 / 365, 1 / 12, 0.5, 1, 2, 5, 10)
    return DateCurve(reference, ZeroCurve(tenors, tuple(rates or [0.04] * len(tenors))))


def interpolation_weights(tenors, time):
    weights = np.zeros(len(tenors))
    if time == 0:
        return weights  # D(reference)=1 is unaffected by every zero-rate shock.
    for index, tenor in enumerate(tenors):
        if time == tenor:
            weights[index] = 1
            return weights
    for index, (left, right) in enumerate(zip(tenors, tenors[1:])):
        if left < time < right:
            weights[index + 1] = (time - left) / (right - left)
            weights[index] = 1 - weights[index + 1]
            return weights
    raise AssertionError("test input is outside curve coverage")


@pytest.mark.parametrize("rates", [
    [0.04] * 7,
    [-0.02] * 7,
    [0.01, 0.018, 0.025, 0.03, 0.04, 0.045, 0.05],
])
def test_zero_coupon_dv01_matches_discount_ratio_analytic_formula_with_settlement_gap(rates):
    b = zero_bond()
    dated_curve = curve(rates)
    settlement = settlement_date(dated_curve.reference_date, 1)
    assert settlement == date(2026, 6, 22)  # Juneteenth plus weekend: four calendar days.
    maturity = following_payment_date(b.maturity_date)
    s = (settlement - dated_curve.reference_date).days / 365
    t = (maturity - dated_curve.reference_date).days / 365
    weights_s = interpolation_weights(dated_curve.zero_curve.tenors, s)
    weights_t = interpolation_weights(dated_curve.zero_curve.tenors, t)
    z_s, z_t = float(weights_s @ rates), float(weights_t @ rates)
    price = b.notional * math.exp(-z_t * t + z_s * s)
    expected_parallel = price * math.sinh((t - s) * BP)
    expected_nodes = price * np.sinh((t * weights_t - s * weights_s) * BP)

    result = dated_risk([b], dated_curve, settlement)
    assert result["values"] == [value_dated_bond(b, dated_curve, settlement)]
    assert result["values"][0]["dirty_value"] == pytest.approx(price, abs=1e-8)
    assert result["parallel_dv01"].shape == (1,)
    assert result["key_rate_dv01"].shape == (1, 7)
    assert result["parallel_dv01"][0] == pytest.approx(expected_parallel, abs=1e-8)
    assert result["key_rate_dv01"][0] == pytest.approx(expected_nodes, abs=1e-8)
    assert result["key_rate_dv01"][0, 0] < 0
    assert result["key_rate_dv01"][0, 1] < 0
    assert result["key_rate_dv01"][0, -1] == 0
    # The independent parallel finite difference is not exactly the node sum.
    assert result["parallel_dv01"][0] != float(result["key_rate_dv01"][0].sum())


def test_zero_settlement_lag_has_no_discount_denominator_risk():
    b = zero_bond()
    dated_curve = curve()
    settlement = dated_curve.reference_date
    t = (following_payment_date(b.maturity_date) - settlement).days / 365
    price = b.notional * math.exp(-0.04 * t)
    weights = interpolation_weights(dated_curve.zero_curve.tenors, t)
    result = dated_risk([b], dated_curve, settlement)
    assert result["parallel_dv01"][0] == pytest.approx(price * math.sinh(t * BP), abs=1e-8)
    assert result["key_rate_dv01"][0] == pytest.approx(price * np.sinh(t * weights * BP), abs=1e-8)
    assert result["values"][0]["settlement_discount_factor"] == 1
    assert all(result["key_rate_dv01"][0] >= 0)


def test_input_order_and_per_bond_risk_scale_with_face_amount():
    dated_curve = curve()
    settlement = settlement_date(dated_curve.reference_date, 1)
    bonds = [zero_bond(3_000_000), zero_bond(1_000_000)]
    result = dated_risk(bonds, dated_curve, settlement)
    amounts = dirty_values(bonds, dated_curve, settlement)
    assert isinstance(amounts, np.ndarray)
    assert amounts.shape == (2,)
    assert amounts == pytest.approx([value["dirty_value"] for value in result["values"]])
    assert amounts[0] == pytest.approx(3 * amounts[1])
    assert result["parallel_dv01"].shape == (2,)
    assert result["parallel_dv01"][0] == pytest.approx(3 * result["parallel_dv01"][1], abs=1e-8)
    assert result["key_rate_dv01"].shape == (2, 7)
    assert result["key_rate_dv01"][0] == pytest.approx(3 * result["key_rate_dv01"][1], abs=1e-8)


def test_eom_delayed_settlement_day_coupon_excluded_and_other_cashflows_keep_schedule():
    b = DatedBond("eom", date(2023, 8, 31), date(2026, 8, 31), 0.04, 1_000_000, True)
    dated_curve = curve(reference=date(2024, 8, 30))
    settlement = settlement_date(dated_curve.reference_date, 1)
    assert settlement == date(2024, 9, 3)
    schedule = coupon_schedule(b)
    flows = dated_cashflows(b)
    result = dated_risk([b], dated_curve, settlement)
    base = result["values"][0]
    excluded = next(flow for flow in base["cashflows"] if flow["payment_date"] == settlement)
    assert excluded["accrual_end"] == date(2024, 8, 31)
    assert excluded["included"] is False
    assert excluded["settlement_pv"] == 0
    assert base["accrued_interest"] == pytest.approx(20_000 * 3 / 181)
    assert coupon_schedule(b) == schedule
    for actual, original in zip(base["cashflows"], flows, strict=True):
        assert {key: actual[key] for key in original} == original

    # Independently sum analytical cashflow contributions, excluding settlement payments.
    dirty = parallel = 0.0
    keys = np.zeros(len(dated_curve.zero_curve.tenors))
    s = (settlement - dated_curve.reference_date).days / 365
    ws = interpolation_weights(dated_curve.zero_curve.tenors, s)
    for flow in flows:
        if flow["payment_date"] <= settlement:
            continue
        t = (flow["payment_date"] - dated_curve.reference_date).days / 365
        wt = interpolation_weights(dated_curve.zero_curve.tenors, t)
        price = flow["total_amount"] * math.exp(-0.04 * (t - s))
        dirty += price
        parallel += price * math.sinh((t - s) * BP)
        keys += price * np.sinh((t * wt - s * ws) * BP)
    assert base["dirty_value"] == pytest.approx(dirty, abs=1e-8)
    assert result["parallel_dv01"][0] == pytest.approx(parallel, abs=1e-8)
    assert result["key_rate_dv01"][0] == pytest.approx(keys, abs=1e-8)


@pytest.mark.parametrize("entrypoint", [dirty_values, dated_risk])
def test_missing_short_end_and_adjusted_payment_coverage_fail_without_extrapolation(entrypoint):
    settlement = date(2026, 6, 22)
    short_missing = DateCurve(date(2026, 6, 18), ZeroCurve((1, 10), (0.04, 0.04)))
    with pytest.raises(ValueError, match="outside"):
        entrypoint([zero_bond()], short_missing, settlement)

    b = DatedBond("weekend", date(2023, 8, 31), date(2024, 8, 31), 0.04, 1_000_000, True)
    short_curve = DateCurve(date(2024, 8, 30), ZeroCurve((0.5 / 365, 1 / 365), (0.04, 0.04)))
    with pytest.raises(ValueError, match="outside"):
        entrypoint([b], short_curve, short_curve.reference_date)


@pytest.mark.parametrize("entrypoint", [dirty_values, dated_risk])
def test_invalid_positions_and_settlement_are_rejected(entrypoint):
    dated_curve = curve()
    with pytest.raises(ValueError, match="at least one"):
        entrypoint([], dated_curve, date(2026, 6, 22))
    with pytest.raises(TypeError, match="DatedBond"):
        entrypoint([None], dated_curve, date(2026, 6, 22))
    with pytest.raises(TypeError, match="DateCurve"):
        entrypoint([zero_bond()], dated_curve.zero_curve, date(2026, 6, 22))
    with pytest.raises(ValueError, match="business day"):
        entrypoint([zero_bond()], dated_curve, date(2026, 6, 20))
    with pytest.raises(ValueError, match="reference_date <= settlement"):
        entrypoint([zero_bond()], dated_curve, date(2026, 6, 17))
