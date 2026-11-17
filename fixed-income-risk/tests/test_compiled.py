"""Independent scalar-date and complete-bootstrap references for compilation."""

import dataclasses
from datetime import date

import numpy as np
import pytest

from bank_risk.compiled import (
    compile_dated_portfolio,
    quote_risk_compiled,
    reprice_compiled,
)
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve, DatedBond, settlement_date, value_dated_bond
from bank_risk.quote_risk import quote_risk
from bank_risk.treasury import PAR_NODES, build_par_curve


@pytest.fixture
def inputs():
    reference = date(2026, 11, 13)
    settlement = settlement_date(reference)
    bonds = [
        DatedBond("settlement-coupon", date(2024, 11, 15), date(2029, 11, 15), .04, 1e6),
        DatedBond("month-end", date(2024, 8, 31), date(2030, 8, 31), .045, 1.3e6, True),
        DatedBond("leap", date(2024, 2, 29), date(2028, 2, 29), .035, .7e6, True),
        DatedBond("zero", date(2024, 1, 10), date(2029, 1, 10), 0, .5e6),
    ]
    quotes = {column: .035 + index * .001 for index, (column, _) in enumerate(PAR_NODES)}
    zero, _ = build_par_curve(quotes)
    compiled = compile_dated_portfolio(bonds, reference, settlement, zero.tenors)
    return bonds, reference, settlement, quotes, zero, compiled


@pytest.mark.parametrize("level", [0.0, -.03, .04])
def test_all_prices_match_scalar_with_heterogeneous_dates_and_negative_rates(inputs, level):
    bonds, reference, settlement, _, zero, compiled = inputs
    rows = np.array([[level] * len(zero.tenors), zero.rates])
    actual = reprice_compiled(compiled, rows)
    fields = {"dirty_values": "dirty_value", "clean_values": "clean_value",
              "valuation_pv": "valuation_pv", "dirty_prices": "dirty_price",
              "clean_prices": "clean_price"}
    for index, rates in enumerate(rows):
        curve = DateCurve(reference, ZeroCurve(zero.tenors, rates))
        expected = [value_dated_bond(bond, curve, settlement) for bond in bonds]
        for output, source in fields.items():
            np.testing.assert_allclose(actual[output][index],
                                       [value[source] for value in expected], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(actual["accrued_interest"],
                                   [value["accrued_interest"] for value in expected])
    # The Nov-15 contractual coupon is paid on settlement Nov-16 and excluded.
    assert settlement not in compiled.payment_dates
    assert len(compiled.payment_dates) > bonds[0].maturity_date.year - reference.year


def test_chunking_and_single_row_keep_order_and_accounting(inputs):
    _, _, _, _, zero, compiled = inputs
    rows = np.array(zero.rates) + np.linspace(-.01, .01, 7)[:, None]
    all_at_once = reprice_compiled(compiled, rows, chunk_size=20)
    split = reprice_compiled(compiled, rows, chunk_size=2)
    for key in all_at_once:
        np.testing.assert_allclose(split[key], all_at_once[key], rtol=1e-14, atol=1e-8)
    np.testing.assert_allclose(split["dirty_values"] - split["clean_values"],
                               np.broadcast_to(compiled.accrued_interest, (7, 4)))
    single = reprice_compiled(compiled, rows[0])
    assert single["dirty_values"].shape == (1, 4)
    np.testing.assert_allclose(single["dirty_values"][0], all_at_once["dirty_values"][0])
    np.testing.assert_allclose(split["valuation_pv"],
                               split["dirty_values"] * split["settlement_discount_factors"][:, None])


def test_reference_date_settlement_and_leap_coupon_exclusion():
    day = date(2024, 2, 29)
    bond = DatedBond("leap-day", date(2022, 2, 28), date(2026, 2, 28), .06, 100, True)
    curve = ZeroCurve((1 / 365, .5, 1., 3.), (.03, .035, .04, .05))
    compiled = compile_dated_portfolio([bond], day, day, curve.tenors)
    actual = reprice_compiled(compiled, curve.rates)
    expected = value_dated_bond(bond, DateCurve(day, curve), day)
    assert day not in compiled.payment_dates
    assert actual["settlement_discount_factors"][0] == 1
    assert actual["accrued_interest"][0] == 0
    assert actual["dirty_values"][0, 0] == pytest.approx(expected["dirty_value"], abs=1e-12)


@pytest.mark.parametrize("bump,zero_short", [(1.0, False), (.1, False), (1.0, True), (.5, True)])
def test_complete_quote_risk_matches_existing_pricer_and_rebootstrap(inputs, bump, zero_short):
    bonds, reference, settlement, quotes, _, compiled = inputs
    if zero_short:
        quotes["BC_1MONTH"] = 0
    expected = quote_risk(bonds, reference, settlement, quotes,
                          bump_bps=bump, anchor_spread_bps=-25)
    actual = quote_risk_compiled(compiled, quotes, bump_bps=bump, anchor_spread_bps=-25)
    assert set(actual) == set(expected)
    for key in ("dirty_values", "quote_dv01", "quote_parallel_dv01", "zero_jacobian",
                "analytic_zero_dv01", "chain_quote_dv01"):
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-7, rtol=1e-9)
    for key in set(actual) - {"dirty_values", "quote_dv01", "quote_parallel_dv01",
                              "zero_jacobian", "analytic_zero_dv01", "chain_quote_dv01"}:
        assert actual[key] == expected[key]
    assert actual["calibration_count"] == 25
    assert actual["templates"][0] == ("forward_second_order" if zero_short else "central")
    assert actual["parallel_template"] == ("forward_second_order" if zero_short else "central")


def test_quote_risk_really_recalibrates_every_perturbation(inputs, monkeypatch):
    from bank_risk import compiled as module

    _, _, _, quotes, _, prepared = inputs
    original = module.build_par_curve
    calls = []

    def count(quotes, **kwargs):
        calls.append(dict(quotes))
        return original(quotes, **kwargs)

    monkeypatch.setattr(module, "build_par_curve", count)
    actual = quote_risk_compiled(prepared, quotes)
    assert len(calls) == actual["calibration_count"] == 25
    assert len({tuple(item.values()) for item in calls}) == 25
    # An off-grid first month cannot be treated as an extra independent quote.
    assert actual["zero_jacobian"].shape == (12, 11)


def test_short_zero_node_has_negative_settlement_risk(inputs):
    _, _, _, quotes, _, prepared = inputs
    actual = quote_risk_compiled(prepared, quotes)
    assert np.all(actual["analytic_zero_dv01"][:, 0] < 0)


def test_compilation_copies_and_freezes_arrays(inputs):
    bonds, reference, settlement, _, curve, _ = inputs
    tenors = list(curve.tenors)
    compiled = compile_dated_portfolio(bonds, reference, settlement, tenors)
    tenors[0] = 9
    assert compiled.tenors == curve.tenors
    with pytest.raises(ValueError):
        compiled.flow_amounts[0] = 1
    with pytest.raises(ValueError):
        compiled.flow_amounts.setflags(write=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        compiled.reference_date = date(2025, 1, 1)
    assert compiled.array_bytes > 0


@pytest.mark.parametrize("tenors", [(1, 10), (1 / 365, .5, 1), (1, 1), (0, 10)])
def test_missing_short_end_payment_coverage_and_invalid_grid_rejected(inputs, tenors):
    bonds, reference, settlement, *_ = inputs
    with pytest.raises(ValueError):
        compile_dated_portfolio(bonds, reference, settlement, tenors)


@pytest.mark.parametrize("rows", [[], [1, 2], [[np.nan] * 12], [[np.inf] * 12],
                                  [[1e6] * 12], [[-1e6] * 12]])
def test_bad_rates_and_nonrepresentable_discounts_rejected(inputs, rows):
    with pytest.raises(ValueError):
        reprice_compiled(inputs[-1], rows)


def test_dates_grid_and_boundary_failures_remain_explicit(inputs):
    bonds, reference, settlement, quotes, zero, compiled = inputs
    with pytest.raises(ValueError):
        compile_dated_portfolio([], reference, settlement, zero.tenors)
    with pytest.raises(ValueError):
        compile_dated_portfolio(bonds, date(2026, 11, 14), settlement, zero.tenors)
    with pytest.raises(ValueError):
        compile_dated_portfolio(bonds, reference, date(2030, 11, 15), zero.tenors)
    changed_grid = tuple(value if index != 3 else value + .01
                         for index, value in enumerate(zero.tenors))
    changed = compile_dated_portfolio(bonds, reference, settlement, changed_grid)
    with pytest.raises(ValueError, match="grid"):
        quote_risk_compiled(changed, quotes)
    with pytest.raises(ValueError):
        quote_risk_compiled(compiled, quotes, bump_bps=1e-300)
    with pytest.raises(ValueError):
        reprice_compiled(compiled, zero.rates, chunk_size=0)
