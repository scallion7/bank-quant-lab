"""Economic invariants, feasible limits, and solver failure semantics."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bank_risk.core import Bond, ZeroCurve, key_rate_dv01, parallel_dv01, portfolio_value, price
from bank_risk.hedging import optimize_hedges


@pytest.fixture
def curve():
    return ZeroCurve(tuple(range(1, 11)), tuple(0.04 for _ in range(10)))


@pytest.fixture
def settings():
    return {"gross_limit": 5.0, "per_instrument_limit": 3.0, "cost_bps": 0.0, "ridge": 0.0}


def test_same_instrument_hedge_removes_all_risk_and_costless_cash_is_consistent(curve, settings):
    assets = [Bond("asset", 5, 0.04, 1_500_000)]
    hedges = [Bond("hedge", 5, 0.04, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    assert result["unit_notional"] == 1_000_000
    assert result["risk_matrix_rank"] == 1
    assert result["condition_number"] == pytest.approx(1)
    for name in ("parallel", "key_rate"):
        method = result["methods"][name]
        assert method["weights"] == pytest.approx([-1.5], abs=1e-6)
        assert method["gross_notional"] == pytest.approx(1_500_000, abs=1)
        assert method["residual_dv01"] == pytest.approx(0, abs=1e-4)
        np.testing.assert_allclose(method["residual_key_rate_dv01"], 0, atol=1e-4)
        assert method["cash_position"] == pytest.approx(portfolio_value(assets, curve), abs=1)
        assert method["solver"]["max_constraint_violation"] <= 1e-6
        assert method["cost"] == 0


def test_multiple_zero_coupon_nodes_have_exact_key_rate_hedge(curve, settings):
    assets = [Bond("asset-2", 2, 0, 700_000), Bond("asset-7", 7, 0, 1_200_000)]
    hedges = [Bond("hedge-2", 2, 0, 1_000_000), Bond("hedge-7", 7, 0, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    method = result["methods"]["key_rate"]
    assert method["weights"] == pytest.approx([-0.7, -1.2], abs=2e-6)
    np.testing.assert_allclose(method["residual_key_rate_dv01"], 0, atol=0.001)
    assert method["objective"] < 1e-10


def test_small_budget_and_individual_bounds_are_obeyed_for_both_optimizers(curve, settings):
    settings.update(gross_limit=0.3, per_instrument_limit=0.2)
    assets = [Bond("asset", 7, 0.04, 2_000_000)]
    hedges = [Bond("hedge-2", 2, 0.04, 1_000_000), Bond("hedge-7", 7, 0.04, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    for name in ("parallel", "key_rate"):
        method = result["methods"][name]
        weights = np.asarray(method["weights"])
        assert np.abs(weights).sum() <= 0.3 + 1e-6
        assert np.abs(weights).max() <= 0.2 + 1e-6
        assert method["residual_dv01"] > 0  # budget cannot hedge the whole asset


@pytest.mark.parametrize("zero_limit", ["gross_limit", "per_instrument_limit"])
def test_zero_limit_returns_exact_feasible_solution_without_invoking_solver(curve, settings, zero_limit):
    settings[zero_limit] = 0
    assets = [Bond("asset", 3, 0.04, 1_000_000)]
    hedges = [Bond("hedge", 3, 0.04, 1_000_000)]
    with patch("bank_risk.hedging.minimize") as optimizer:
        result = optimize_hedges(assets, hedges, curve, settings)
    optimizer.assert_not_called()
    for method in result["methods"].values():
        assert method["weights"] == [0.0]
        assert method["gross_notional"] == 0
        assert method["cost"] == 0
        assert method["cash_position"] == 0
        assert method["residual_dv01"] == pytest.approx(parallel_dv01(assets, curve))
        assert method["solver"]["success"] is True
        assert method["solver"]["iterations"] == 0


def test_cost_is_nonnegative_and_financing_identity_holds(curve, settings):
    settings.update(cost_bps=10, ridge=0.0001)
    assets = [Bond("asset", 5, 0.04, 1_000_000)]
    hedges = [Bond("hedge", 5, 0.04, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    method = result["methods"]["key_rate"]
    hedge_market_value = method["weights"][0] * price(hedges[0], curve)
    assert method["cost"] == pytest.approx(0.001 * method["gross_notional"])
    assert method["cost"] > 0
    assert hedge_market_value + method["cash_position"] + method["cost"] == pytest.approx(0, abs=1e-8)
    assert method["cash_position"] > 0  # short bond provides cash net of execution cost
    assert method["weights"][0] > -1  # nonzero penalty leaves a small residual exposure


def test_rank_deficient_instrument_matrix_is_diagnosed(curve, settings):
    assets = [Bond("asset", 5, 0.04, 1_000_000)]
    hedges = [Bond("same-risk-a", 5, 0.04, 1_000_000), Bond("same-risk-b", 5, 0.04, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    assert result["risk_matrix_rank"] == 1
    assert result["condition_number"] is None
    assert result["methods"]["key_rate"]["weights"] == pytest.approx([-0.5, -0.5], abs=1e-6)


def test_unhedged_baseline_unchanged_and_objective_is_explicit(curve, settings):
    assets = [Bond("asset", 3, 0.04, 1_000_000)]
    hedges = [Bond("hedge", 5, 0.04, 1_000_000)]
    result = optimize_hedges(assets, hedges, curve, settings)
    baseline = result["methods"]["none"]
    np.testing.assert_allclose(baseline["residual_key_rate_dv01"], key_rate_dv01(assets, curve))
    assert baseline["objective"] == pytest.approx(1)
    assert baseline["objective_risk_metric"] == "key_rate"
    assert result["methods"]["parallel"]["objective_risk_metric"] == "parallel"


def test_rank_full_row_but_dependent_instrument_columns_has_null_condition(settings):
    curve = ZeroCurve((1, 10), (0.04, 0.04))
    assets = [Bond("asset", 5, 0.04, 1_000_000)]
    hedges = [Bond(f"hedge-{t}", t, 0.04, 1_000_000) for t in (2, 5, 10)]
    result = optimize_hedges(assets, hedges, curve, settings)
    assert result["risk_matrix_rank"] == 2
    assert result["condition_number"] is None


def test_mock_solver_failure_is_not_silently_replaced_with_zero(curve, settings):
    failed = SimpleNamespace(success=False, message="iteration limit", x=np.zeros(2))
    with patch("bank_risk.hedging.minimize", return_value=failed):
        with pytest.raises(RuntimeError, match="iteration limit"):
            optimize_hedges([Bond("asset", 5, 0.04, 1_000_000)],
                            [Bond("hedge", 5, 0.04, 1_000_000)], curve, settings)


@pytest.mark.parametrize("vector", [[np.nan, 0], [-10, 10], [-1, 0], [0, 0, 0]])
def test_mock_success_still_requires_finite_weights_and_feasible_constraints(curve, settings, vector):
    bad = SimpleNamespace(success=True, message="claimed success", x=np.array(vector), fun=0, nit=1)
    with patch("bank_risk.hedging.minimize", return_value=bad):
        with pytest.raises(RuntimeError):
            optimize_hedges([Bond("asset", 5, 0.04, 1_000_000)],
                            [Bond("hedge", 5, 0.04, 1_000_000)], curve, settings)


@pytest.mark.parametrize("key,value", [
    ("gross_limit", -1), ("cost_bps", np.inf), ("ridge", True),
    ("per_instrument_limit", "3"), ("ridge", np.nan),
])
def test_invalid_settings_are_rejected(curve, settings, key, value):
    settings[key] = value
    with pytest.raises(ValueError):
        optimize_hedges([Bond("asset", 5, 0.04, 1_000_000)],
                        [Bond("hedge", 5, 0.04, 1_000_000)], curve, settings)


def test_invalid_instruments_and_nonpositive_original_value_are_rejected(curve, settings):
    asset = Bond("asset", 5, 0.04, 1_000_000)
    hedge = Bond("hedge", 5, 0.04, 1_000_000)
    with pytest.raises(ValueError):
        optimize_hedges([asset], [], curve, settings)
    with pytest.raises(ValueError):
        optimize_hedges([asset], [Bond("bad", 5, 0.04, 100)], curve, settings)
    with pytest.raises(ValueError):
        optimize_hedges([asset], [hedge, hedge], curve, settings)
    with pytest.raises(ValueError):
        optimize_hedges([Bond("negative", 5, 0.04, -100)], [hedge], curve, settings)
