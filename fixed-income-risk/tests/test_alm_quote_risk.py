"""Regression checks for FR007 quote transmission, accrual and product attribution."""

import copy
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from test_alm_market import _bundle, _raw

from bank_risk.alm_fr007 import value_fr007
from bank_risk.alm_market import load_cny_market
from bank_risk.alm_quote_risk import _prepare, _swap_income, check_attribution
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve

CONFIGS = Path(__file__).parents[2] / "asset-liability/configs"


def inputs():
    def read(name):
        return json.loads((CONFIGS / name).read_text())
    market = load_cny_market(_raw(_bundle()))
    book = read("cny_book.json")
    book["contracts"][1]["historical_fixings"] = {"2026-08-16": .031}
    return book, read("fr007_contract.json"), market, read("quote_risk.json")["product_groups"]


def test_real_book_evaluation_reconciles_renewals_and_hedge_with_unchanged_inputs():
    book, swap, market, groups = inputs()
    original = copy.deepcopy(book)
    curve, _, evaluate, labels, _, _, _ = _prepare(book, swap, market, groups)
    amounts, residual, reference_error = evaluate(curve)
    assert residual < 1e-6 and reference_error < 1e-6
    assert labels[-3]["product"] == swap["contract"]["name"]
    assert np.allclose(amounts[:-2].sum(axis=0), amounts[-1], rtol=0, atol=1e-6)
    assert np.allclose(amounts[-2] + amounts[-3], amounts[-1], rtol=0, atol=1e-6)
    amounts[0, 1] += 1.
    with pytest.raises(ValueError, match="reconcile"):
        check_attribution(amounts)
    assert original == book


def test_partial_swap_coupon_uses_compounded_earned_difference_in_both_directions():
    _, config, _, _ = inputs()
    as_of = date(2026, 11, 27)
    curve = DateCurve(as_of, ZeroCurve((1/365, 3.), (.02, .02)))
    fixings = {date(2026, 11, 16): .0142, date(2026, 11, 23): .025}
    for receive in (True, False):
        contract = {**config["contract"], "receive_fixed": receive}
        value = value_fr007(contract, curve, curve, fixings)
        income = _swap_income(value, contract, as_of, date(2026, 11, 30))
        expected = 1e6 * (.018 - (1+.0142*7/365)*.025) * 3 / 365
        assert income == pytest.approx(expected if receive else -expected, abs=1e-8)


@pytest.mark.parametrize("case", ["as_of", "projection", "group", "constant", "collision", "fixing"])
def test_rejects_incompatible_inputs(case):
    book, swap, market, groups = inputs()
    if case == "as_of":
        swap["as_of"] = "2026-11-17"
    elif case == "projection":
        book["projection_curve"] = book["curve"]
    elif case == "group":
        groups.pop(book["contracts"][0]["name"])
    elif case == "constant":
        book.pop("balance_sheet")
    elif case == "collision":
        swap["contract"]["name"] = book["contracts"][0]["name"]
    else:
        swap["fixings"].clear()
    with pytest.raises(ValueError):
        _prepare(book, swap, market, groups)


def test_quote_grid_matches_separate_swap_risk_and_independent_up_stress():
    from bank_risk.alm_fr007 import calibrate_fr007, quote_risk
    from bank_risk.alm_quote_risk import analyze_quote_risk

    book, swap, market, groups = inputs()
    as_of = date.fromisoformat(book["as_of"])
    quotes = market["fr007"][book["as_of"]]
    quotes = {t: quotes[t] for t in ("1M", "2Y", "10Y")}
    market["fr007"][book["as_of"]] = quotes
    result = analyze_quote_risk(book, swap, market, groups)
    assert result["checks"]["curves_valued"] == 13
    assert result["checks"]["unstable_cells"] == 0
    assert len(result["risk"]) == 3 * 8
    hedge = [row for row in result["risk"] if row["scope"] == "hedge"]
    curve, _, evaluate, _, _, fixings, _ = _prepare(book, swap, market, groups)
    stand_alone = quote_risk(swap["contract"], as_of, quotes, fixings, .0142)
    assert [r["slope_eve"] for r in hedge] == pytest.approx(-np.array(stand_alone["quote_dv01"]))
    bumped, _ = calibrate_fr007(as_of, {**quotes, "2Y": quotes["2Y"]+.0001}, fixings, .0142)
    expected = evaluate(bumped)[0] - evaluate(curve)[0]
    two_year = [row for row in result["risk"] if row["quote_tenor"] == "2Y"]
    np.testing.assert_allclose([[r["up_eve"], r["up_operating_nii"]] for r in two_year], expected)
    for term in quotes:
        rows = [r for r in result["risk"] if r["quote_tenor"] == term]
        for sign in ("up", "down", "slope", "half_slope"):
            for metric in ("eve", "operating_nii"):
                key = f"{sign}_{metric}"
                assert sum(r[key] for r in rows[:-2]) == pytest.approx(rows[-1][key], abs=1e-6)
    assert result["provenance"]["fixed_index_paths"] == book["index_paths"]


@pytest.mark.parametrize("oscillating", [False, True])
def test_local_refinement_preserves_original_shocks_and_reports_nonconvergence(monkeypatch, oscillating):
    import math

    from bank_risk import alm_quote_risk as module

    book, swap, market, groups = inputs()
    as_of = date.fromisoformat(book["as_of"])
    quotes = {"1M": .02}
    diagnostics = {"max_abs_quote_error_bps": 0., "short_rate": .0142, "quote_repricing": [{"term": "1M"}]}

    def curve(shift):
        return DateCurve(as_of, ZeroCurve((1/365, 1.), (shift, shift)))

    def evaluate(dc):
        x = dc.zero_curve.rates[0]
        # A smooth cubic converges. A deliberately oscillating central slope
        # tests the minimum-step exit without requiring a pathological market.
        nonlinear = x * math.cos(math.pi * math.log2(abs(x))) if oscillating and x else x**3
        product = (x + nonlinear, x)
        return np.array([product, (0., 0.), product, product]), 0., 0.

    labels = [{"scope": name, "product": name, "group": name}
              for name in ("product", "hedge", "unhedged_book", "whole_book")]
    monkeypatch.setattr(module, "_prepare",
                        lambda *args: (curve(0.), diagnostics, evaluate, labels, quotes, {}, []))
    monkeypatch.setattr(module, "calibrate_fr007",
                        lambda day, bumped, fixes, anchor: (curve((bumped["1M"] - .02) * 1e4), diagnostics))
    result = module.analyze_quote_risk(book, swap, market, groups)
    row = result["risk"][-1]
    assert row["up_eve"] == pytest.approx(2)
    assert row["down_eve"] == pytest.approx(-2)
    assert row["stable_eve"] is False
    assert row["local_converged_operating_nii"]
    assert row["local_converged_eve"] is not oscillating
    assert result["checks"]["unresolved_local_cells"] == (3 if oscillating else 0)
    if oscillating:
        assert row["local_step_bps"] == 1/128
    else:
        assert 1/128 < row["local_step_bps"] < .25
