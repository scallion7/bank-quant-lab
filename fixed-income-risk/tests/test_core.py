"""Financial identities and independent numerical references for the core."""

import dataclasses
import math

import numpy as np
import pytest
import QuantLib as ql

from bank_risk.core import (
    Bond,
    ZeroCurve,
    batch_portfolio_values,
    key_rate_dv01,
    parallel_dv01,
    portfolio_risk,
    portfolio_value,
    prepare_portfolio,
    price,
    price_prepared,
    scenarios,
)


@pytest.fixture
def flat():
    return ZeroCurve((1, 2, 3, 5, 7, 10), (0.04,) * 6)


def test_zero_coupon_price_and_risk_match_closed_forms(flat):
    bond = Bond("zero", 5, 0, 1_000_000)
    value = 1_000_000 * math.exp(-0.04 * 5)
    risk = portfolio_risk([bond], flat)
    assert risk["value"] == pytest.approx(value, abs=1e-8)
    assert risk["duration"] == pytest.approx(5)
    assert risk["convexity"] == pytest.approx(25)
    assert risk["dv01"] == pytest.approx(value * math.sinh(5 * 1e-4), rel=1e-11)
    assert risk["key_rate_dv01"][3] == pytest.approx(risk["dv01"])
    assert np.count_nonzero(risk["key_rate_dv01"]) == 1


def test_annual_coupons_paid_after_valuation_and_principal_once(flat):
    bond = Bond("coupon", 3, 0.05, 100)
    times, amounts = bond.cashflows()
    np.testing.assert_array_equal(times, [1, 2, 3])
    np.testing.assert_array_equal(amounts, [5, 5, 105])
    expected = sum(amount * math.exp(-0.04 * time) for time, amount in zip(times, amounts))
    assert price(bond, flat) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("rate", [0.0, -0.02, 0.07])
def test_zero_and_negative_rates_remain_valid(rate):
    curve = ZeroCurve((1, 10), (rate, rate))
    bond = Bond("zero", 2, 0, 100)
    assert price(bond, curve) == pytest.approx(100 * math.exp(-2 * rate))


def test_curve_interpolates_zero_rates_not_discount_factors():
    curve = ZeroCurve((1, 3), (0.02, 0.06))
    assert curve.discount([2])[0] == pytest.approx(math.exp(-0.04 * 2), abs=1e-14)


def test_linear_node_weights_match_analytic_off_node_risk():
    curve = ZeroCurve((1, 5, 10), (0.02, 0.04, 0.05))
    bond = Bond("off-node", 3, 0, 1_000_000)
    value = price(bond, curve)
    krd = key_rate_dv01([bond], curve)
    expected = value * math.sinh(3 * 0.5 * 1e-4)
    np.testing.assert_allclose(krd, [expected, expected, 0], rtol=1e-10, atol=1e-7)
    # Central differences are only additive up to higher-order bump terms.
    assert sum(krd) == pytest.approx(parallel_dv01([bond], curve), rel=2e-7)


def test_portfolio_aggregation_and_short_position(flat):
    long = Bond("long", 7, 0.03, 1_000_000)
    short = Bond("short", 7, 0.03, -400_000)
    assert price(short, flat) == pytest.approx(-0.4 * price(long, flat))
    assert portfolio_value([long, short], flat) == pytest.approx(0.6 * price(long, flat))
    assert parallel_dv01([short], flat) == pytest.approx(-0.4 * parallel_dv01([long], flat))
    np.testing.assert_allclose(
        key_rate_dv01([long, short], flat),
        key_rate_dv01([long], flat) + key_rate_dv01([short], flat),
        atol=2e-7,
    )


def test_nondefault_bumps_keep_per_one_bp_units(flat):
    bond = Bond("zero", 10, 0, 1_000_000)
    analytic = price(bond, flat) * 10 * 1e-4
    assert parallel_dv01([bond], flat, 0.5) == pytest.approx(analytic, rel=1e-7)
    assert parallel_dv01([bond], flat, 2.0) == pytest.approx(analytic, rel=1e-6)


def test_second_order_approximation_improves_small_parallel_shock(flat):
    bonds = [Bond("coupon", 7, 0.05, 1_000_000)]
    risk = portfolio_risk(bonds, flat)
    shift = 0.001
    actual = portfolio_value(bonds, flat.shifted(shift / 1e-4)) - risk["value"]
    first = -risk["value"] * risk["duration"] * shift
    second = first + 0.5 * risk["value"] * risk["convexity"] * shift**2
    assert abs(actual - second) < abs(actual - first) / 100


def test_zero_net_value_ratios_are_undefined(flat):
    bonds = [Bond("a", 3, 0.04, 100), Bond("b", 3, 0.04, -100)]
    risk = portfolio_risk(bonds, flat)
    assert risk["value"] == 0
    assert risk["dv01"] == 0
    assert risk["duration"] is None
    assert risk["convexity"] is None


def test_quantlib_cashflow_reference_matches_linear_zero_curve():
    curve = ZeroCurve((1, 3, 5, 10), (0.02, 0.025, 0.035, 0.04))
    bond = Bond("reference", 7, 0.045, 1_250_000)
    reference = ql.Date(1, 1, 2025)
    dates = [reference] + [reference + int(365 * t) for t in curve.tenors]
    rates = [curve.rates[0]] + list(curve.rates)
    term_structure = ql.ZeroCurve(
        dates, rates, ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous
    )
    times, amounts = bond.cashflows()
    leg = [ql.SimpleCashFlow(float(a), reference + int(365 * t)) for t, a in zip(times, amounts)]
    # Exactly 365 days per synthetic model year; no real annual-calendar claim.
    reference_value = ql.CashFlows.npv(
        leg, ql.YieldTermStructureHandle(term_structure), False, reference, reference
    )
    assert price(bond, curve) == pytest.approx(reference_value, rel=1e-12, abs=1e-7)


def test_scenarios_use_tenor_axis_and_full_revaluation(flat):
    scenario_curves = scenarios(flat)
    expected_steepener = np.array([-50, -50 + 100 / 9, -50 + 200 / 9,
                                   -50 + 400 / 9, -50 + 600 / 9, 50])
    np.testing.assert_allclose(
        (np.array(scenario_curves["steepener"].rates) - flat.rates) / 1e-4,
        expected_steepener,
        atol=1e-12,
    )
    bond = Bond("long", 5, 0.04, 100)
    assert price(bond, scenario_curves["parallel_up_100bp"]) < price(bond, flat)
    assert price(bond, scenario_curves["parallel_down_100bp"]) > price(bond, flat)


@pytest.mark.parametrize("times", [[0.5], [11], [1, np.nan], [np.inf]])
def test_outside_curve_and_nonfinite_times_rejected(flat, times):
    with pytest.raises(ValueError):
        flat.discount(times)


@pytest.mark.parametrize("tenors,rates", [
    ((1,), (0.04,)), ((1, 2), (0.04,)), ((2, 1), (0.04, 0.05)),
    ((1, 1), (0.04, 0.05)), ((0, 1), (0.04, 0.05)),
    ((1, np.nan), (0.04, 0.05)), ((1, 2), (0.04, np.inf)),
])
def test_invalid_curves_rejected(tenors, rates):
    with pytest.raises(ValueError):
        ZeroCurve(tenors, rates)


@pytest.mark.parametrize("maturity", [True, 1.5, 0, 11])
def test_invalid_maturity_rejected(maturity):
    with pytest.raises(ValueError):
        Bond("invalid", maturity, 0.04, 100)


@pytest.mark.parametrize("coupon,notional", [(-0.01, 100), (np.nan, 100), (0.04, np.inf)])
def test_invalid_cashflow_inputs_rejected(coupon, notional):
    with pytest.raises(ValueError):
        Bond("invalid", 3, coupon, notional)


def test_empty_portfolio_and_invalid_shocks_rejected(flat):
    with pytest.raises(ValueError):
        portfolio_value([], flat)
    with pytest.raises(ValueError):
        flat.shifted([1, 2])
    with pytest.raises(ValueError):
        flat.shifted(np.nan)
    with pytest.raises(ValueError):
        parallel_dv01([Bond("a", 3, 0, 100)], flat, 0)


def test_curve_copies_inputs_and_is_frozen():
    tenors, rates = [1, 10], [0.02, 0.04]
    curve = ZeroCurve(tenors, rates)
    rates[0] = 1
    tenors[0] = 0
    assert curve.rates == (0.02, 0.04)
    assert curve.tenors == (1.0, 10.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        curve.rates = (1, 1)


def test_unrepresentable_discount_factor_rejected():
    with pytest.raises(ValueError):
        ZeroCurve((1, 10), (-1e6, -1e6)).discount([1])
    with pytest.raises(ValueError):
        ZeroCurve((1, 10), (1e6, 1e6)).discount([1])


def test_batch_coupon_portfolio_matches_scalar_for_sparse_noninteger_nodes():
    curve = ZeroCurve((0.5, 1.5, 3.5, 7.5, 10.5), (0.01, 0.02, 0.035, 0.025, 0.04))
    bonds = [Bond("long", 7, 0.04, 1_200_000), Bond("short", 3, 0.06, -600_000),
             Bond("zero", 10, 0, 200_000)]
    shocks = np.random.default_rng(123).normal(0, 50, size=(30, 5))
    expected = [portfolio_value(bonds, curve.shifted(row)) for row in shocks]
    prepared = prepare_portfolio(bonds, curve)
    np.testing.assert_allclose(price_prepared(prepared, shocks), expected, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(batch_portfolio_values(bonds, curve, shocks), expected,
                               rtol=1e-12, atol=1e-7)


def test_batch_zero_coupon_matches_closed_form_under_node_shocks(flat):
    bonds = [Bond("zero", 5, 0, 1_000_000)]
    shocks = np.array([[0] * 6, [100] * 6, [-200] * 6])
    expected = 1_000_000 * np.exp(-np.array([0.04, 0.05, 0.02]) * 5)
    np.testing.assert_allclose(batch_portfolio_values(bonds, flat, shocks), expected, atol=1e-7)


def test_batch_aggregation_retains_offsetting_cashflow_dates(flat):
    bonds = [Bond("long", 10, 0.04, 1_000_000), Bond("short", 10, 0.04, -1_000_000)]
    prepared = prepare_portfolio(bonds, flat)
    assert prepared.times == tuple(range(1, 11))
    np.testing.assert_array_equal(price_prepared(prepared, np.zeros((2, 6))), [0, 0])
    with pytest.raises(ValueError, match="discount factors"):
        price_prepared(prepared, np.full((1, 6), 1e8))


def test_batch_rejects_original_out_of_range_cashflows_even_when_net_zero():
    curve = ZeroCurve((2, 10), (0.04, 0.04))
    bonds = [Bond("long", 10, 0, 100), Bond("short", 10, 0, -100)]
    with pytest.raises(ValueError, match="extrapolation"):
        prepare_portfolio(bonds, curve)


@pytest.mark.parametrize("shocks", [[], [0, 0], [[0, 0]], [[0, 0, 0, 0, 0, np.nan]],
                                     [[0, 0, 0, 0, 0, np.inf]]])
def test_batch_rejects_missing_or_nonfinite_scenario_matrix(flat, shocks):
    prepared = prepare_portfolio([Bond("zero", 5, 0, 100)], flat)
    with pytest.raises(ValueError):
        price_prepared(prepared, shocks)


def test_batch_does_not_mutate_input_shocks_or_prepared_data(flat):
    bonds = [Bond("bond", 3, 0.04, 100)]
    prepared = prepare_portfolio(bonds, flat)
    shocks = np.zeros((2, 6))
    first = price_prepared(prepared, shocks)
    np.testing.assert_array_equal(shocks, 0)
    shocks[1] = 100
    second = price_prepared(prepared, shocks)
    assert first[0] == second[0]
    assert second[1] < first[1]
    with pytest.raises(dataclasses.FrozenInstanceError):
        prepared.amount_scale = 0


def test_batch_netting_does_not_hide_individual_valuation_overflow():
    curve = ZeroCurve((1, 10), (0, 0))
    bonds = [Bond("long", 10, 0, 1e308), Bond("short", 10, 0, -1e308)]
    prepared = prepare_portfolio(bonds, curve)
    with pytest.raises(ValueError, match="present value"):
        price_prepared(prepared, [[-1000, -1000]])
    with pytest.raises(ValueError, match="present value"):
        portfolio_value(bonds, curve.shifted(-1000))


def test_batch_large_aggregate_cashflow_still_prices_when_discounted_value_is_finite():
    curve = ZeroCurve((1, 10), (0.2, 0.2))
    bonds = [Bond("a", 10, 0, 1e308), Bond("b", 10, 0, 1e308)]
    actual = batch_portfolio_values(bonds, curve, [[0, 0]])[0]
    assert np.isfinite(actual)
    assert actual == pytest.approx(portfolio_value(bonds, curve), rel=1e-12)
