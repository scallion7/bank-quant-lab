import copy
import json
import math
from datetime import date

import numpy as np
import pytest

from bank_risk.alm_risk import (
    _key_rate_curve,
    apply_scenario,
    basel_scenarios,
    hedge_report,
    key_rate_weights,
    prepare_hedge_instruments,
    risk_report,
    scenario_shocks,
    value_model_hedge,
)
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve

AS_OF = date(2026, 11, 16)
KEYS = [1 / 365, .25, 1., 3., 5., 10.]


def curve(rate=.04, tenors=KEYS):
    return DateCurve(AS_OF, ZeroCurve(tuple(tenors), (rate,) * len(tenors)))


@pytest.mark.parametrize("currency,expected", [("USD", (200, 300, 225)), ("CNY", (225, 300, 150))])
def test_2026_currency_table_and_official_rotation_example(currency, expected):
    scenarios = basel_scenarios(currency)
    assert len(scenarios) == 6
    assert sum(s["nii_prescribed"] for s in scenarios) == 2
    assert (scenarios[0]["parallel_bps"], scenarios[0]["short_bps"], scenarios[0]["long_bps"]) == expected
    at_zero = {s["kind"]: scenario_shocks(s, [0])[0] for s in scenarios}
    assert at_zero["parallel_up"] == expected[0]
    assert at_zero["parallel_down"] == -expected[0]
    assert at_zero["short_up"] == expected[1]
    assert at_zero["short_down"] == -expected[1]
    assert at_zero["steepener"] == -.65 * expected[1]
    assert at_zero["flattener"] == .8 * expected[1]
    for scenario in scenarios:
        value = scenario_shocks(scenario, [3.5])[0]
        if scenario["kind"] == "steepener":
            expected_value = -.65 * expected[1] * math.exp(-3.5 / 4) + .9 * expected[2] * (1 - math.exp(-3.5 / 4))
            assert value == pytest.approx(expected_value)
        if scenario["kind"] == "flattener":
            expected_value = .8 * expected[1] * math.exp(-3.5 / 4) - .6 * expected[2] * (1 - math.exp(-3.5 / 4))
            assert value == pytest.approx(expected_value)


def test_standard_shock_is_independent_of_irrelevant_far_curve_node():
    scenario = basel_scenarios("USD")[2]
    short = apply_scenario(curve(), curve(), {}, scenario)
    extended = curve(tenors=KEYS + [20])
    long = apply_scenario(extended, extended, {}, scenario)
    assert short["discount_curve"].zero_curve.rates == long["discount_curve"].zero_curve.rates[:-1]
    assert short["discount_curve"].discount_date(date(2031, 11, 16)) == long["discount_curve"].discount_date(date(2031, 11, 16))


def test_optional_nonpositive_floor_records_raw_and_effective_shocks():
    base = curve(.005)
    unclipped = apply_scenario(base, base, {}, basel_scenarios("USD")[1])
    assert unclipped["discount_curve"].zero_curve.rates[0] == pytest.approx(-.015)
    clipped = apply_scenario(base, base, {}, basel_scenarios("USD", floor_rate=0.)[1])
    metadata = clipped["metadata"]["curves"]["discount"]
    assert metadata["raw_shocks_bps"] == [-200.] * len(KEYS)
    assert metadata["effective_shocks_bps"] == pytest.approx([-50.] * len(KEYS))
    assert all(metadata["floor_applied"])
    assert clipped["discount_curve"].zero_curve.rates == (0.,) * len(KEYS)
    with pytest.raises(ValueError, match="nonpositive"):
        basel_scenarios("CNY", floor_rate=.001)


@pytest.mark.parametrize("target", ["discount", "projection", "joint"])
def test_custom_shape_agrees_with_book_path_and_equivalent_curve_nodes(target):
    from bank_risk.alm import _shift_model_curve

    sparse = curve(.02, [1 / 365, 10.])
    dense = curve(.02, [1 / 365, 1., 3., 10.])
    scenario = {"name": "triangle", "kind": "custom", "target": target,
                "tenors": [0., 1., 3., 20.], "shocks_bps": [0., 100., -50., 0.]}
    expected = _shift_model_curve(sparse, {"anchor_tenors": scenario["tenors"],
                                           "anchor_shocks_bps": scenario["shocks_bps"]})
    sample = np.linspace(1 / 365, 10., 137)
    for base in (sparse, dense):
        result = apply_scenario(base, base, {}, scenario)
        for scope in ("discount", "projection"):
            actual = result[f"{scope}_curve"]
            benchmark = expected if target in (scope, "joint") else sparse
            np.testing.assert_allclose(actual.zero_curve.discount(sample), benchmark.zero_curve.discount(sample),
                                       rtol=1e-15, atol=0.)
            assert actual.zero_curve.tenors[0] == 1 / 365
            assert actual.zero_curve.tenors[-1] == 10.


def test_hat_partition_matches_parallel_with_different_native_grids():
    weights = key_rate_weights([.25, 1., 5.], [1 / 365, .25, .5, 1., 3., 5., 10.])
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    np.testing.assert_allclose(weights[0], [1, 0, 0])
    np.testing.assert_allclose(weights[-1], [0, 0, 1])
    np.testing.assert_allclose(weights[2], [2 / 3, 1 / 3, 0])


def test_key_knot_union_preserves_nonflat_base_and_does_not_extend_support():
    original = DateCurve(AS_OF, ZeroCurve((.1, 2., 5.), (.02, .04, .03)))
    expanded = _key_rate_curve(original, np.array([.01, 1., 3., 10.]))
    assert expanded.zero_curve.tenors == (.1, 1., 2., 3., 5.)
    sample = np.linspace(.1, 5., 83)
    np.testing.assert_allclose(expanded.zero_curve.discount(sample), original.zero_curve.discount(sample),
                               rtol=1e-15, atol=0.)
    with pytest.raises(ValueError, match="outside"):
        expanded.zero_curve.discount(5.01)


def test_one_year_key_exposure_is_invariant_to_equivalent_native_nodes():
    def zero_coupon(dc, pc, paths, mode):
        pv = 1_000_000 * dc.zero_curve.discount([1.])[0]
        return {"base": {"eve": pv, "nii_12m": 0., "asset_pv": pv, "liability_pv": 0.}}

    keys = [1 / 365, 1., 3., 5., 10.]
    sparse, dense = curve(.02, [1 / 365, 10.]), curve(.02, keys + [20.])
    # The extra 20y node is irrelevant; key knots inside the old support carry
    # exactly the same hats in either representation.
    reports = [risk_report(zero_coupon, discount_curve=c, projection_curve=c, index_paths={},
                           currency="USD", key_tenors=keys, behavior_modes=["fixed"])
               for c in (sparse, dense)]
    expected = [0., 1_000_000 * math.exp(-.02) * math.sinh(1e-4), 0., 0., 0.]
    for report in reports:
        risk = report["behavior_modes"]["fixed"]["joint"]
        np.testing.assert_allclose(risk["eve_dv01"], expected, rtol=1e-11, atol=1e-8)
    assert reports[0]["behavior_modes"]["fixed"]["base"] == reports[1]["behavior_modes"]["fixed"]["base"]


def analytic_evaluator(dc, pc, paths, mode):
    # Independent formula: a zero-coupon asset and explicitly indexed income.
    pv = 2_000_000 * dc.zero_curve.discount([3.])[0]
    projection = np.interp(1., pc.zero_curve.tenors, pc.zero_curve.rates)
    index = paths["LPR1Y"][0]["rate"] if paths else 0.
    return {"base": {"eve": pv - 2_500_000, "asset_pv": pv,
                     "liability_pv": 2_500_000.,
                     "nii_12m": 100_000 + 700_000 * projection + 500_000 * index}}


def test_separate_curve_and_path_risks_match_analytic_derivatives_without_mutation():
    paths = {"LPR1Y": [{"date": AS_OF.isoformat(), "rate": .031}]}
    before = copy.deepcopy(paths)
    dc, pc = curve(), curve(.03, [1 / 365, .5, 2., 7., 10.])
    result = risk_report(analytic_evaluator, discount_curve=dc, projection_curve=pc,
                         index_paths=paths, currency="CNY", key_tenors=KEYS)
    assert paths == before
    json.dumps(result, allow_nan=False)
    for mode in result["behavior_modes"].values():
        assert mode["projection"]["eve_dv01"] == [0.] * len(KEYS)
        assert mode["discount"]["nii_dv01"] == [0.] * len(KEYS)
        expected = 2_000_000 * math.exp(-.04 * 3) * math.sinh(3e-4)
        assert mode["discount"]["parallel_eve_dv01"] == pytest.approx(expected)
        assert sum(mode["joint"]["eve_dv01"]) == pytest.approx(expected)
        assert mode["projection"]["parallel_nii_dv01"] == pytest.approx(-70)
        assert mode["index_path"][0]["nii_dv01"] == pytest.approx(-50)
        assert mode["index_path"][0]["eve_dv01"] == 0
        assert "as_of anchor" in mode["index_path"][0]["scope"]


def test_curve_stress_does_not_silently_shift_explicit_index_path():
    paths = {"LPR1Y": [{"date": AS_OF.isoformat(), "rate": .03}]}
    inputs = apply_scenario(curve(), curve(), paths, basel_scenarios("CNY")[0])
    assert inputs["index_paths"] == paths
    inputs["index_paths"]["LPR1Y"][0]["rate"] = .99
    assert paths["LPR1Y"][0]["rate"] == .03


def test_only_target_curve_is_shocked_in_basis_validation():
    spec = {"name": "basis", "kind": "parallel", "shock_bps": 80., "target": "projection"}
    result = apply_scenario(curve(), curve(.03), {}, spec)
    assert result["discount_curve"].zero_curve.rates == curve().zero_curve.rates
    assert result["projection_curve"].zero_curve.rates == pytest.approx([.038] * len(KEYS))


def swap_spec(**changes):
    return {"name": "swap", "type": "swap", "maturity_date": "2027-11-16",
            "payment_months": 6, "floating_payment_months": 3,
            "first_fixing": .03, **changes}


def manual_swap_value(fixed_rate, discount_rate, projection_rate, first_fixing=.03):
    # Hard-coded independent contractual dates, including May 16 Sunday -> May 17.
    fixed = [(date(2027, 5, 16), date(2027, 5, 17)), (date(2027, 11, 16), date(2027, 11, 16))]
    floating = [(date(2027, 2, 16), date(2027, 2, 16)), (date(2027, 5, 16), date(2027, 5, 17)),
                (date(2027, 8, 16), date(2027, 8, 16)), (date(2027, 11, 16), date(2027, 11, 16))]
    fixed_pv = floating_pv = fixed_interest = floating_interest = 0.
    previous = AS_OF
    for end, payment in fixed:
        coupon = 1_000_000 * fixed_rate * (end - previous).days / 365
        fixed_interest += coupon
        fixed_pv += coupon * math.exp(-discount_rate * (payment - AS_OF).days / 365)
        previous = end
    previous = AS_OF
    for i, (end, payment) in enumerate(floating):
        fraction = (end - previous).days / 365
        coupon = 1_000_000 * (first_fixing * fraction if i == 0 else math.expm1(projection_rate * fraction))
        floating_interest += coupon
        floating_pv += coupon * math.exp(-discount_rate * (payment - AS_OF).days / 365)
        previous = end
    return fixed_pv - floating_pv, fixed_interest - floating_interest


def test_swap_matches_independent_two_curve_cashflow_formula_and_known_fixing_is_frozen():
    dc, pc = curve(.04), curve(.05)
    instrument = prepare_hedge_instruments([swap_spec(fixed_rate=.045)], dc, pc, {})[0]
    for rd, rp in ((.04, .05), (.055, .065), (-.005, .01)):
        value = value_model_hedge(instrument, curve(rd), curve(rp), {})
        expected_pv, expected_nii = manual_swap_value(.045, rd, rp)
        assert value["pv"] == pytest.approx(expected_pv, abs=1e-7)
        assert value["nii_12m"] == pytest.approx(expected_nii, abs=1e-7)
        assert value["first_fixing"] == .03


def test_par_swap_coupon_is_calibrated_once_and_stress_changes_value():
    instrument = prepare_hedge_instruments([swap_spec()], curve(), curve(.05), {})[0]
    initial = value_model_hedge(instrument, curve(), curve(.05), {})
    assert initial["pv"] == pytest.approx(0, abs=1e-8)
    stressed = value_model_hedge(instrument, curve(.05), curve(.06), {})
    assert stressed["pv"] < 0
    assert stressed["fixed_rate"] == initial["fixed_rate"]
    expected_pv, expected_nii = manual_swap_value(initial["fixed_rate"], .05, .06)
    assert stressed["pv"] == pytest.approx(expected_pv, abs=1e-7)
    assert stressed["nii_12m"] == pytest.approx(expected_nii, abs=1e-7)


def test_funded_bond_is_zero_initial_outlay_with_fixed_funding_face_and_explicit_interest():
    spec = swap_spec(type="bond", fixed_rate=.07, maturity_date="2029-11-16", spread=.005)
    instrument = prepare_hedge_instruments([spec], curve(), curve(.03), {})[0]
    base = value_model_hedge(instrument, curve(), curve(.03), {})
    stress = value_model_hedge(instrument, curve(.05), curve(.04), {})
    assert base["pv"] == pytest.approx(0., abs=1e-8)
    assert base["floating_notional"] != pytest.approx(1_000_000)
    assert base["floating_notional"] == stress["floating_notional"]
    assert base["nii_12m"] == base["fixed_interest_12m"] - base["floating_interest_12m"]
    assert stress["floating_interest_12m"] > base["floating_interest_12m"]
    assert stress["nii_12m"] < base["nii_12m"]


def hedge_specs():
    return [swap_spec(name="two-year bond", type="bond", maturity_date="2028-11-16"),
            swap_spec(name="five-year swap", maturity_date="2031-11-16")]


def test_joint_grid_constraints_pareto_metrics_and_full_stress_accounting():
    settings = {"gross_limit": 6., "per_instrument_limit": 4., "cost_bps": .5, "ridge": 1e-8}
    specs = hedge_specs()
    before = copy.deepcopy(specs)
    result = hedge_report(analytic_evaluator, discount_curve=curve(), projection_curve=curve(.03),
                          index_paths={}, currency="USD", key_tenors=KEYS,
                          instrument_specs=specs, settings=settings)
    assert specs == before
    assert set(result["methods"]) == {"none", "parallel", "key_rate"}
    assert [r["eve_weight"] for r in result["joint_grid"]] == [0., .25, .5, .75, 1.]
    assert len(result["validation_scenarios"]) == 8
    assert result["base"]["eve"] < 0  # Negative EVE cannot be the cost normalizer.
    json.dumps(result, allow_nan=False)
    all_methods = [*result["methods"].values(), *result["joint_grid"]]
    for method in all_methods:
        weights = np.asarray(method["weights"])
        assert abs(weights).sum() <= 6. + 1e-6
        assert max(abs(weights)) <= 4. + 1e-6
        assert method["solver"]["max_constraint_violation"] <= 1e-6
        assert method["base_eve_after_cost"] == pytest.approx(result["base"]["eve"] - method["cost"])
        assert method["base_nii_12m"] == pytest.approx(result["base"]["nii_12m"] + method["incremental_base_nii"])
        for scenario in method["validation"]:
            assert scenario["pnl_vs_unhedged_base_after_cost"] == pytest.approx(scenario["delta_eve"] - method["cost"])
            assert scenario["nii_12m"] - method["base_nii_12m"] == pytest.approx(scenario["delta_nii"])
    low, high = result["joint_grid"][0], result["joint_grid"][-1]
    assert low["nii_risk_l2"] <= high["nii_risk_l2"] + 1e-6
    assert high["eve_risk_l2"] <= low["eve_risk_l2"] + 1e-6
    assert any(r["nondominated_in_grid"] for r in result["joint_grid"])


def test_zero_limits_produce_unhedged_results_and_cny_units():
    result = hedge_report(analytic_evaluator, discount_curve=curve(), projection_curve=curve(),
                          index_paths={}, currency="CNY", key_tenors=KEYS,
                          instrument_specs=[swap_spec()], joint_weights=[0., 1.],
                          settings={"gross_limit": 0., "per_instrument_limit": 2., "cost_bps": 1., "ridge": 0.})
    assert result["instruments"][0]["calendar"] == "CN_IB"
    assert result["risk_unit"] == "CNY/bp"
    for method in [*result["methods"].values(), *result["joint_grid"]]:
        assert method["weights"] == [0.]
        assert method["incremental_base_nii"] == 0
        assert method["cost"] == 0
    assert result["methods"]["parallel"]["risk_scale_unit"] == "CNY/bp"
    assert result["joint_grid"][0]["risk_scale_unit"] == "dimensionless"


def test_equivalent_curve_node_insertion_preserves_krd_and_hedge_weights():
    settings = {"gross_limit": 6., "per_instrument_limit": 4., "cost_bps": .5, "ridge": 1e-8}
    reports = []
    for nodes in ([1 / 365, 10.], sorted(set(KEYS + [.6, 2.2, 4.1, 7.]))):
        reports.append(hedge_report(
            analytic_evaluator, discount_curve=curve(.02, nodes), projection_curve=curve(.03, nodes),
            index_paths={}, currency="USD", key_tenors=KEYS, instrument_specs=hedge_specs(),
            settings=settings, joint_weights=[0., .5, 1.]))
    sparse, dense = reports
    assert sparse["base"] == dense["base"]
    for metric in ("eve_dv01", "nii_dv01"):
        np.testing.assert_allclose(sparse["book_risk"][metric], dense["book_risk"][metric], atol=1e-7)
        for left, right in zip(sparse["instrument_risks"], dense["instrument_risks"], strict=True):
            np.testing.assert_allclose(left[metric], right[metric], rtol=1e-8, atol=1e-7)
    for left, right in zip([*sparse["methods"].values(), *sparse["joint_grid"]],
                           [*dense["methods"].values(), *dense["joint_grid"]], strict=True):
        np.testing.assert_allclose(left["weights"], right["weights"], rtol=1e-6, atol=1e-6)


def test_hedge_comparison_rejects_unfunded_off_market_swap_upfront():
    with pytest.raises(ValueError, match="inception-par"):
        hedge_report(analytic_evaluator, discount_curve=curve(), projection_curve=curve(),
                     index_paths={}, currency="USD", key_tenors=KEYS,
                     instrument_specs=[swap_spec(fixed_rate=.10)], joint_weights=[0., 1.],
                     settings={"gross_limit": 1., "per_instrument_limit": 1., "cost_bps": 1., "ridge": 0.})


@pytest.mark.parametrize("mutation", [
    lambda s: s.update(rule_version="unknown"),
    lambda s: s.update(long_bps=150.),
    lambda s: s.update(currency="EUR"),
    lambda s: s.update(floor_rate=True),
    lambda s: s.update(name=""),
])
def test_invalid_standard_scenario_fails(mutation):
    scenario = basel_scenarios("USD")[0]
    mutation(scenario)
    with pytest.raises(ValueError):
        apply_scenario(curve(), curve(), {}, scenario)


@pytest.mark.parametrize("kwargs", [
    {"bump_bps": 0}, {"bump_bps": True}, {"key_tenors": [1, 1]},
    {"behavior_modes": []}, {"behavior_modes": ["fixed", "fixed"]},
    {"index_paths": {"LPR1Y": [{"date": "2026-11-15", "rate": .03}]}},
    {"index_policy": "implicit_shift"},
])
def test_invalid_risk_inputs_fail(kwargs):
    options = dict(discount_curve=curve(), projection_curve=curve(), index_paths={},
                   currency="USD", key_tenors=KEYS, behavior_modes=["fixed"])
    options.update(kwargs)
    with pytest.raises(ValueError):
        risk_report(analytic_evaluator, **options)


@pytest.mark.parametrize("mutation", [
    lambda s: s.pop("first_fixing"), lambda s: s.update(first_fixing=True),
    lambda s: s.update(type="FR007_actual"), lambda s: s.update(name=""),
    lambda s: s.update(fixed_rate=float("nan")), lambda s: s.update(calendar="unknown"),
])
def test_invalid_hedge_instruments_fail(mutation):
    spec = swap_spec()
    mutation(spec)
    with pytest.raises(ValueError):
        prepare_hedge_instruments([spec], curve(), curve(), {})
