"""Analytic quote/zero risk checks without live data or historical experiments."""

import math
from datetime import date

import numpy as np
import pytest

from bank_risk.core import BP
from bank_risk.dated import DatedBond, dated_cashflows, following_payment_date, settlement_date
from bank_risk.quote_risk import quote_risk, reprice_quotes
from bank_risk.treasury import PAR_NODES

REFERENCE = date(2026, 11, 13)
SETTLEMENT = settlement_date(REFERENCE, 1)
COLUMNS = [column for column, _ in PAR_NODES]


@pytest.fixture
def bonds():
    return [
        DatedBond("zero", date(2024, 11, 15), date(2029, 11, 15), 0., 1_000_000),
        DatedBond("coupon", date(2024, 11, 15), date(2031, 11, 15), 0.045, 1_500_000),
        DatedBond("eom", date(2024, 8, 31), date(2030, 8, 31), 0.04, 750_000, True),
    ]


def flat_quote_price(bond, par, settlement=SETTLEMENT):
    """At flat par c, every fitted zero equals 2 log(1+c/2)."""
    return math.fsum(
        flow["total_amount"] * (1 + par / 2) ** (
            -2 * (flow["payment_date"] - settlement).days / 365)
        for flow in dated_cashflows(bond) if flow["payment_date"] > settlement
    )


@pytest.mark.parametrize("par", [0.0, 0.04])
def test_flat_quote_parallel_risk_matches_closed_form_repricing(bonds, par):
    result = quote_risk(bonds, REFERENCE, SETTLEMENT, dict.fromkeys(COLUMNS, par))
    for index, bond in enumerate(bonds):
        base = flat_quote_price(bond, par)
        up = flat_quote_price(bond, par + BP)
        expected = ((flat_quote_price(bond, par - BP) - up) / 2 if par >= BP else
                    (3 * base - 4 * up + flat_quote_price(bond, par + 2 * BP)) / 2)
        assert result["dirty_values"][index] == pytest.approx(base, rel=1e-12, abs=1e-7)
        assert result["quote_parallel_dv01"][index] == pytest.approx(expected, rel=1e-10, abs=2e-6)
    assert result["parallel_template"] == ("central" if par else "forward_second_order")
    assert result["templates"] == [result["parallel_template"]] * 11
    assert result["calibration_count"] == 25
    assert result["calibration_max_quote_error_bps"] <= 1e-6
    assert result["calibration_max_price_error"] <= 1e-10


@pytest.mark.parametrize("step", [1.0, 0.5, 0.1])
def test_nonflat_quote_chain_rule_matches_independent_cashflow_gradient(bonds, step):
    quotes = {column: rate for column, rate in zip(
        COLUMNS, [.041, .0426, .0432, .0434, .0442, .0465, .0488, .0492, .0498, .0505, .0515],
        strict=True)}
    original = dict(quotes)
    result = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes, bump_bps=step)
    assert result["quote_dv01"].shape == (3, 11)
    assert result["zero_jacobian"].shape == (12, 11)
    assert result["analytic_zero_dv01"].shape == (3, 12)
    assert result["quote_columns"] == COLUMNS
    assert result["quote_tenors"] == [tenor for _, tenor in PAR_NODES]
    np.testing.assert_allclose(result["quote_dv01"], result["chain_quote_dv01"],
                               rtol=1e-5, atol=1e-4)
    assert quotes == original
    # This unobserved anchor moves with the 1-month quote, not as a 12th quote axis.
    np.testing.assert_array_equal(result["zero_jacobian"][0], result["zero_jacobian"][1])
    assert result["zero_jacobian"][0, 0] == pytest.approx(
        1 / (1 + quotes[COLUMNS[0]] / 2), rel=1e-8)
    np.testing.assert_array_equal(result["zero_jacobian"][0, 1:], np.zeros(10))


@pytest.mark.parametrize("lag", [0, 1])
def test_zero_bond_analytic_nodes_include_settlement_denominator(bonds, lag):
    settlement = settlement_date(REFERENCE, lag)
    result = quote_risk([bonds[0]], REFERENCE, settlement, dict.fromkeys(COLUMNS, .04))
    tenors = result["base_curve"].tenors
    t = (following_payment_date(bonds[0].maturity_date) - REFERENCE).days / 365
    s = (settlement - REFERENCE).days / 365
    weights_t = np.array([np.interp(t, tenors, basis) for basis in np.eye(12)])
    weights_s = (np.array([np.interp(s, tenors, basis) for basis in np.eye(12)])
                 if s else np.zeros(12))
    expected = flat_quote_price(bonds[0], .04, settlement=settlement) * BP * (
        t * weights_t - s * weights_s)
    np.testing.assert_allclose(result["analytic_zero_dv01"][0], expected, rtol=1e-12, atol=1e-8)
    if lag:
        assert result["analytic_zero_dv01"][0, 0] < 0
        assert result["quote_dv01"][0, 0] < 0
    else:
        assert result["analytic_zero_dv01"][0, 0] == 0
        assert result["quote_dv01"][0, 0] == 0


def test_near_zero_template_is_selected_for_each_requested_step(bonds):
    quotes = dict.fromkeys(COLUMNS, .04)
    quotes[COLUMNS[0]] = .5 * BP
    quotes[COLUMNS[2]] = 0
    large = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes, bump_bps=1)
    small = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes, bump_bps=.1)
    assert large["templates"][0] == "forward_second_order"
    assert small["templates"][0] == "central"
    assert large["templates"][2] == small["templates"][2] == "forward_second_order"
    assert large["parallel_template"] == small["parallel_template"] == "forward_second_order"
    for result in (large, small):
        np.testing.assert_allclose(result["quote_dv01"], result["chain_quote_dv01"],
                                   rtol=1e-5, atol=1e-4)


def test_quote_exactly_equal_to_step_uses_zero_lower_side_without_clipping(bonds):
    quotes = dict.fromkeys(COLUMNS, .04)
    quotes[COLUMNS[0]] = BP
    result = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes)
    assert result["templates"][0] == "central"
    assert result["parallel_template"] == "central"


def test_anchor_model_changes_settlement_value_but_not_observed_nodes(bonds):
    quotes = dict.fromkeys(COLUMNS, .04)
    baseline = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes)
    for spread in (-25, 25):
        changed = quote_risk(bonds, REFERENCE, SETTLEMENT, quotes, anchor_spread_bps=spread)
        assert changed["base_curve"].rates[1:] == baseline["base_curve"].rates[1:]
        assert changed["base_calibration"]["nodes"] == baseline["base_calibration"]["nodes"]
        assert np.all(np.sign(changed["dirty_values"] - baseline["dirty_values"]) == np.sign(spread))
        np.testing.assert_allclose(changed["quote_dv01"], changed["chain_quote_dv01"],
                                   rtol=1e-5, atol=1e-4)
        np.testing.assert_array_equal(changed["dirty_values"], reprice_quotes(
            bonds, REFERENCE, SETTLEMENT, quotes, anchor_spread_bps=spread))


def test_face_scaling_and_input_order_are_preserved(bonds):
    bond = bonds[0]
    bigger = DatedBond("bigger", bond.dated_date, bond.maturity_date,
                       bond.coupon_rate, bond.notional * 3)
    result = quote_risk([bigger, bond], REFERENCE, SETTLEMENT, dict.fromkeys(COLUMNS, .04))
    assert result["dirty_values"][0] == pytest.approx(3 * result["dirty_values"][1], abs=1e-8)
    np.testing.assert_allclose(result["quote_dv01"][0], 3 * result["quote_dv01"][1], atol=1e-8)
    np.testing.assert_allclose(result["analytic_zero_dv01"][0],
                               3 * result["analytic_zero_dv01"][1], atol=1e-8)


@pytest.mark.parametrize("bump", [0, -1, True, "1", None, float("inf"), float("nan"), 1e-321, 1e-30])
def test_invalid_or_unrepresentable_bump_is_not_silently_repaired(bonds, bump):
    with pytest.raises(ValueError, match="bump_bps"):
        quote_risk(bonds, REFERENCE, SETTLEMENT, dict.fromkeys(COLUMNS, .04), bump_bps=bump)


@pytest.mark.parametrize("positions", [[], ["not a bond"]])
def test_invalid_positions_rejected(positions):
    with pytest.raises(ValueError, match="DatedBond"):
        quote_risk(positions, REFERENCE, SETTLEMENT, dict.fromkeys(COLUMNS, .04))


def test_failed_bump_calibration_is_propagated_without_template_fallback(bonds, monkeypatch):
    import bank_risk.quote_risk as module

    original = module.build_par_curve
    calls = []

    def calibration(quotes, **kwargs):
        calls.append(dict(quotes))
        if len(calls) == 2:
            raise ValueError("deliberate bumped calibration failure")
        return original(quotes, **kwargs)

    monkeypatch.setattr(module, "build_par_curve", calibration)
    with pytest.raises(ValueError, match="deliberate bumped calibration failure"):
        quote_risk(bonds, REFERENCE, SETTLEMENT, dict.fromkeys(COLUMNS, .04))
    assert len(calls) == 2
