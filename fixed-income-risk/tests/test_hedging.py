"""Economic invariants, feasible limits, and solver failure semantics."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bank_risk.config import load_config
from bank_risk.core import Bond, ZeroCurve, key_rate_dv01, parallel_dv01, portfolio_value, price
from bank_risk.hedging import optimize_hedges, solve_hedges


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


def test_covariance_is_opt_in_and_identity_matches_equal_node_risk(curve, settings):
    assets = [Bond("asset-3", 3, 0.04, 1_500_000), Bond("asset-7", 7, 0.035, 1_000_000)]
    hedges = [Bond("hedge-2", 2, 0.04, 1_000_000), Bond("hedge-10", 10, 0.04, 1_000_000)]
    settings.update(cost_bps=4, ridge=0.0001)
    default = optimize_hedges(assets, hedges, curve, settings)
    weighted = optimize_hedges(assets, hedges, curve, settings, risk_covariance=np.eye(10))
    assert set(default["methods"]) == {"none", "parallel", "key_rate"}
    assert set(weighted["methods"]) == {"none", "parallel", "key_rate", "covariance"}
    for name in default["methods"]:
        assert weighted["methods"][name] == default["methods"][name]
    covariance = weighted["methods"]["covariance"]
    equal_node = weighted["methods"]["key_rate"]
    np.testing.assert_allclose(covariance["weights"], equal_node["weights"], rtol=1e-8, atol=1e-8)
    assert covariance["objective"] == pytest.approx(equal_node["objective"], abs=1e-12)
    assert covariance["objective_risk_metric"] == "covariance"
    assert covariance["risk_scale_unit"] == "USD"
    assert equal_node["risk_scale_unit"] == "USD/bp"


@pytest.mark.parametrize("cross_covariance", [-1.2, 1.2])
def test_non_diagonal_covariance_gives_analytic_cross_tenor_hedge(settings, cross_covariance):
    curve = ZeroCurve((1, 2), (0.04, 0.04))
    assets = [Bond("asset", 1, 0, 1_000_000)]
    hedges = [Bond("hedge", 2, 0, 1_000_000)]
    covariance = np.array([[4.0, cross_covariance], [cross_covariance, 1.0]])
    result = optimize_hedges(assets, hedges, curve, settings, covariance)
    method = result["methods"]["covariance"]
    # k=(a,0), H=(0,b)^T: h*=-C21*a/(C22*b), with unconstrained optimum.
    a = price(assets[0], curve) * np.sinh(1e-4)
    b = price(hedges[0], curve) * np.sinh(2e-4)
    expected = -cross_covariance * a / b
    assert method["weights"] == pytest.approx([expected], abs=2e-7)
    assert result["methods"]["key_rate"]["weights"] == pytest.approx([0], abs=1e-10)
    residual = np.asarray(method["residual_key_rate_dv01"])
    analytic_variance = a**2 * (4 - cross_covariance**2)
    assert residual @ covariance @ residual == pytest.approx(analytic_variance, rel=1e-8)
    assert method["risk_scale"] == pytest.approx(2 * a, rel=1e-9)
    assert method["objective"] == pytest.approx(analytic_variance / (4 * a**2), rel=1e-8)


@pytest.mark.parametrize("covariance,error", [
    (np.eye(9), "shape"),
    (np.ones(10), "shape"),
    (np.eye(10) + np.diag(np.ones(9), 1), "symmetric"),
    (np.diag([1.0] * 9 + [-0.1]), "positive semidefinite"),
    (np.diag([1.0] * 9 + [np.nan]), "finite"),
    (np.diag([1.0] * 9 + [np.inf]), "finite"),
    (np.eye(10, dtype=complex) * (1 + 1j), "real"),
])
def test_invalid_covariance_rejected_before_optimization(curve, settings, covariance, error):
    assets = [Bond("asset", 5, 0.04, 1_000_000)]
    hedges = [Bond("hedge", 5, 0.04, 1_000_000)]
    with patch("bank_risk.hedging.minimize") as optimizer:
        with pytest.raises(ValueError, match=error):
            optimize_hedges(assets, hedges, curve, settings, covariance)
    optimizer.assert_not_called()


def test_rank_deficient_psd_covariance_accepts_perfectly_correlated_risk(settings):
    curve = ZeroCurve((1, 2), (0.04, 0.04))
    assets = [Bond("asset", 1, 0, 1_000_000)]
    hedges = [Bond("hedge", 2, 0, 1_000_000)]
    covariance = np.ones((2, 2))
    result = optimize_hedges(assets, hedges, curve, settings, covariance)
    method = result["methods"]["covariance"]
    k = key_rate_dv01(assets, curve)
    h = key_rate_dv01(hedges, curve)
    assert method["weights"] == pytest.approx([-k[0] / h[1]], abs=1e-7)
    assert method["objective"] < 1e-12


def test_covariance_clips_only_tolerance_level_negative_eigenvalues(settings):
    curve = ZeroCurve((1, 2), (0.04, 0.04))
    assets = [Bond("asset", 1, 0, 1_000_000)]
    hedges = [Bond("hedge", 2, 0, 1_000_000)]
    nearly_psd = np.diag([1.0, -5e-11])
    clipped = np.diag([1.0, 0.0])
    approximate = optimize_hedges(assets, hedges, curve, settings, nearly_psd)["methods"]["covariance"]
    exact = optimize_hedges(assets, hedges, curve, settings, clipped)["methods"]["covariance"]
    assert approximate == exact
    with pytest.raises(ValueError, match="positive semidefinite"):
        optimize_hedges(assets, hedges, curve, settings, np.diag([1.0, -2e-10]))


@pytest.mark.parametrize("gross_limit,individual_limit", [(0.3, 0.2), (0, 0.2), (0.3, 0)])
def test_covariance_obeys_same_caps_and_charges_same_one_off_cost(
    curve, settings, gross_limit, individual_limit
):
    settings.update(gross_limit=gross_limit, per_instrument_limit=individual_limit,
                    cost_bps=10, ridge=0.0001)
    assets = [Bond("asset", 7, 0.04, 2_000_000)]
    hedges = [Bond("hedge-2", 2, 0.04, 1_000_000), Bond("hedge-7", 7, 0.04, 1_000_000)]
    covariance = np.eye(10) + np.ones((10, 10))
    result = optimize_hedges(assets, hedges, curve, settings, covariance)
    for method in result["methods"].values():
        weights = np.asarray(method["weights"])
        assert np.abs(weights).sum() <= gross_limit + 1e-6
        assert np.abs(weights).max() <= individual_limit + 1e-6
        assert method["cost"] == pytest.approx(method["gross_notional"] * 10e-4)
        market_value = sum(weight * price(bond, curve) for weight, bond in zip(weights, hedges))
        assert market_value + method["cash_position"] + method["cost"] == pytest.approx(0, abs=1e-8)
    method = result["methods"]["covariance"]
    residual = np.asarray(method["residual_key_rate_dv01"])
    weights = np.asarray(method["weights"])
    expected = (residual @ covariance @ residual / method["risk_scale"]**2
                + settings["ridge"] * (weights @ weights)
                + method["cost"] / portfolio_value(assets, curve))
    assert method["objective"] == pytest.approx(expected, abs=1e-10)
    if gross_limit == 0 or individual_limit == 0:
        assert method["weights"] == [0, 0]
        assert method["solver"]["iterations"] == 0
    else:
        assert method["cost"] > 0


def test_covariance_cost_penalty_changes_optimum(curve, settings):
    assets = [Bond("asset", 5, 0.04, 1_000_000)]
    hedges = [Bond("hedge", 5, 0.04, 1_000_000)]
    free = optimize_hedges(assets, hedges, curve, settings, np.eye(10))["methods"]["covariance"]
    settings["cost_bps"] = 100
    costly = optimize_hedges(assets, hedges, curve, settings, np.eye(10))["methods"]["covariance"]
    assert abs(costly["weights"][0]) < abs(free["weights"][0])
    assert costly["cost"] > free["cost"]


def test_shared_solver_preserves_captured_annual_economics():
    """Compare with the annual solver before its extraction in feecb97."""
    config = load_config(Path(__file__).resolve().parents[1] / "configs/demo.json")
    curve = ZeroCurve(**config["synthetic_curve"])
    assets = [Bond(**item) for item in config["bonds"]]
    hedges = [Bond(**item) for item in config["hedge_bonds"]]
    settings = config["hedging"]
    asset_dv01 = key_rate_dv01(assets, curve)
    hedge_dv01 = np.column_stack([key_rate_dv01([bond], curve) for bond in hedges])
    hedge_prices = np.array([price(bond, curve) for bond in hedges])
    # Legacy positions in millions of face, parallel DV01 in USD/bp, and objective.
    expected = {
        "none": ((0., 0., 0.), 2024.236771541880, 1.),
        "parallel": ((0., -1.5, -1.5), 110.564491038152, 0.003607024271),
        "key_rate": ((-0.093669619443, -0.077188001944, -1.040301264538),
                     1121.887746792986, 0.602115114905),
        "covariance": ((-0.814401592747, -0.685598407253, -1.5),
                       325.967897699539, 0.197196674635),
    }
    for covariance in (None, np.eye(10) + np.ones((10, 10))):
        result = optimize_hedges(assets, hedges, curve, settings, covariance)
        names = set(expected) if covariance is not None else {"none", "parallel", "key_rate"}
        assert set(result["methods"]) == names
        assert result["instruments"] == ["Hedge-2Y", "Hedge-5Y", "Hedge-10Y"]
        assert result["unit_notional"] == 1_000_000
        assert result["risk_matrix_rank"] == 3
        assert result["condition_number"] == pytest.approx(3.537746769960, rel=0, abs=1e-8)

        for name, method in result["methods"].items():
            weights, residual, objective = expected[name]
            gross = sum(map(abs, weights)) * result["unit_notional"]
            cost = gross * settings["cost_bps"] * 1e-4
            # A tolerance of 1e-8 million face corresponds to one cent of face per tool.
            assert method["weights"] == pytest.approx(weights, rel=0, abs=1e-8)
            assert method["residual_dv01"] == pytest.approx(residual, rel=0, abs=1e-4)
            np.testing.assert_allclose(method["residual_key_rate_dv01"],
                                       asset_dv01 + hedge_dv01 @ weights, rtol=0, atol=1e-4)
            assert method["objective"] == pytest.approx(objective, rel=0, abs=1e-10)
            assert method["gross_notional"] == pytest.approx(gross, rel=0, abs=.05)
            assert method["cost"] == pytest.approx(cost, rel=0, abs=1e-5)
            assert method["cash_position"] == pytest.approx(-hedge_prices @ weights - cost,
                                                           rel=0, abs=.05)
            assert method["solver"]["success"] is True
            assert method["solver"]["max_constraint_violation"] <= 1e-6


@pytest.fixture
def risk_inputs(settings):
    return {
        "asset_value": 1_960_000.0,
        "asset_key_rate_dv01": np.array([-2.0, 20.0]),
        "hedge_key_rate_dv01": np.array([[-1.0], [10.0]]),
        "hedge_values": np.array([980_000.0]),
        "asset_parallel_dv01": 18.0000003,
        "hedge_parallel_dv01": np.array([9.0000002]),
        "instrument_names": ["unit-hedge"],
        "settings": settings,
    }


def test_shared_solver_accepts_negative_node_risk_and_preserves_parallel_measure(risk_inputs):
    results = solve_hedges(**risk_inputs)
    assert set(results["methods"]) == {"none", "parallel", "key_rate"}
    for method in ("parallel", "key_rate"):
        result = results["methods"][method]
        weights = np.asarray(result["weights"])
        assert weights == pytest.approx([-2.0], abs=1e-9)
        assert result["objective"] < 1e-16
        np.testing.assert_allclose(result["residual_key_rate_dv01"], 0, atol=1e-8)
        expected_parallel = (risk_inputs["asset_parallel_dv01"]
                             + risk_inputs["hedge_parallel_dv01"] @ weights)
        assert result["residual_dv01"] == expected_parallel
        assert abs(result["residual_dv01"] - sum(result["residual_key_rate_dv01"])) > 5e-8
        assert result["cash_position"] == pytest.approx(1_960_000.0, abs=1e-4)


@pytest.mark.parametrize("field,value,error", [
    ("asset_value", 0, "asset_value"),
    ("asset_value", -1, "asset_value"),
    ("asset_value", np.nan, "asset_value"),
    ("asset_value", True, "asset_value"),
    ("asset_parallel_dv01", np.inf, "asset_parallel_dv01"),
    ("asset_key_rate_dv01", [], "at least one node"),
    ("asset_key_rate_dv01", [[1, 2]], "dimensions"),
    ("asset_key_rate_dv01", [np.nan, 2], "finite"),
    ("asset_key_rate_dv01", [1j, 2], "real"),
    ("hedge_key_rate_dv01", [1, 2], "dimensions"),
    ("hedge_key_rate_dv01", [[1, 2], [3, 4]], "shape"),
    ("hedge_key_rate_dv01", [[1], [np.inf]], "finite"),
    ("hedge_values", [1, 2], "instrument count"),
    ("hedge_values", [np.nan], "finite"),
    ("hedge_parallel_dv01", [], "instrument count"),
    ("hedge_parallel_dv01", [[1]], "dimensions"),
    ("hedge_parallel_dv01", [np.inf], "finite"),
    ("instrument_names", [], "nonempty"),
    ("instrument_names", "unit-hedge", "list or tuple"),
    ("instrument_names", [" "], "nonempty strings"),
    ("instrument_names", [1], "nonempty strings"),
    ("instrument_names", ["same", "same"], "unique"),
])
def test_shared_solver_validates_numerical_alignment_before_optimization(
    risk_inputs, field, value, error
):
    risk_inputs[field] = value
    with patch("bank_risk.hedging.minimize") as optimizer:
        with pytest.raises(ValueError, match=error):
            solve_hedges(**risk_inputs)
    optimizer.assert_not_called()
