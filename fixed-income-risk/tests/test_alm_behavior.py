import calendar
import copy
import json
from datetime import date, timedelta

import pytest

from bank_risk.alm_behavior import constant_balance_projection, project_nmd
from bank_risk.cashflows import ScheduledCashflow, interest_accrual

AS_OF = date(2026, 11, 16)
HORIZON = date(2027, 11, 16)


def month(day, offset):
    year, zero_month = divmod(day.year * 12 + day.month - 1 + offset, 12)
    return date(year, zero_month + 1,
                min(day.day, calendar.monthrange(year, zero_month + 1)[1]))


def deposit(**changes):
    return {
        "name": "retail-current", "balance": 1000, "initial_rate": .01,
        "initial_reference_rate": .03, "beta": .5, "lag_months": 0,
        "core_fraction": .6, "core_runoff_annual": 0., "noncore_runoff_annual": 0.,
        "terminal_months": 24, **changes,
    }


def nmd(spec=None, rate=.03, mode="dynamic"):
    return project_nmd(spec or deposit(), AS_OF, lambda start, end: rate,
                       lambda day: day, behavior_mode=mode)


def test_nmd_conserves_principal_with_known_first_rate_and_terminal_payment():
    spec = deposit()
    before = copy.deepcopy(spec)
    flows, details = nmd(spec, .04)
    assert spec == before
    assert len(flows) == 24
    assert flows[0].interest_amount == pytest.approx(1000 * .01 * 30 / 365)
    assert details[0]["rate_source"] == "known_administered_rate"
    assert details[1]["coupon_rate"] == pytest.approx(.015)
    assert sum(flow.principal_amount for flow in flows) == 1000
    assert flows[-1].principal_amount == 1000
    assert details[-1]["closing_principal"] == 0
    assert details[-1]["terminal_payment"]
    json.dumps(details, allow_nan=False)


def test_nmd_zero_beta_and_lag_are_separate_boundaries():
    flat, flat_rows = nmd(deposit(beta=0), .10)
    baseline, _ = nmd(deposit(beta=0), .03)
    assert flat == baseline
    assert all(row["coupon_rate"] == .01 for row in flat_rows)
    _, lagged = nmd(deposit(lag_months=2), .04)
    assert [row["coupon_rate"] for row in lagged[:4]] == pytest.approx([.01, .01, .015, .015])


def test_nmd_annual_survival_is_based_on_actual_days_and_separate_cohorts():
    flows, details = nmd(deposit(core_runoff_annual=.1, noncore_runoff_annual=.5))
    assert details[11]["closing_core"] == pytest.approx(600 * .9)
    assert details[11]["closing_noncore"] == pytest.approx(400 * .5)
    assert details[11]["closing_principal"] == pytest.approx(740)
    assert sum(flow.principal_amount for flow in flows) == pytest.approx(1000)
    for row in details:
        assert row["opening_principal"] - row["principal_amount"] == pytest.approx(row["closing_principal"])


def test_dynamic_runoff_responds_to_unpaid_market_spread_while_fixed_keeps_pricing():
    spec = deposit(runoff_sensitivity_per_100bp=.2)
    fixed, fixed_rows = nmd(spec, .04, "fixed")
    dynamic, dynamic_rows = nmd(spec, .04, "dynamic")
    assert fixed[0].principal_amount == 0
    assert dynamic[0].principal_amount > 0
    assert fixed_rows[1]["coupon_rate"] == dynamic_rows[1]["coupon_rate"]
    assert dynamic_rows[0]["core_runoff_annual"] == pytest.approx(.2)
    assert dynamic_rows[1]["core_runoff_annual"] == pytest.approx(.1)
    assert sum(flow.principal_amount for flow in dynamic) == pytest.approx(1000)


def test_full_runoff_ends_pool_after_first_month_without_lost_principal():
    flows, details = nmd(deposit(core_runoff_annual=1, noncore_runoff_annual=1))
    assert len(flows) == 1
    assert flows[0].principal_amount == 1000
    assert details[-1]["closing_principal"] == 0


def test_rate_floor_cap_and_negative_interest_have_explicit_semantics():
    _, capped = nmd(deposit(rate_floor=0., rate_cap=.012), .10)
    _, floored = nmd(deposit(rate_floor=0., rate_cap=.012), -.10)
    assert capped[0]["coupon_rate"] == floored[0]["coupon_rate"] == .01
    assert capped[1]["coupon_rate"] == .012
    assert floored[1]["coupon_rate"] == 0
    flows, _ = nmd(deposit(initial_rate=-.01, beta=0))
    assert flows[0].interest_amount < 0


def test_nmd_payment_delay_does_not_extend_accrual_and_act360_only_changes_interest():
    spec = deposit(day_count="ACT/360", core_runoff_annual=.2)
    flows, rows = project_nmd(spec, AS_OF, lambda a, b: .03,
                             lambda day: day + timedelta(days=2))
    other, other_rows = nmd(deposit(core_runoff_annual=.2))
    assert flows[0].interest_amount == pytest.approx(other[0].interest_amount * 365 / 360)
    assert rows[0]["closing_principal"] == other_rows[0]["closing_principal"]
    assert flows[0].payment_date == flows[0].accrual_end + timedelta(days=2)
    assert interest_accrual(flows, flows[-1].accrual_end, flows[-1].payment_date) == 0


@pytest.mark.parametrize("change", [
    {"balance": 0}, {"balance": True}, {"beta": -1}, {"lag_months": True},
    {"terminal_months": 0}, {"core_fraction": 1.1}, {"core_runoff_annual": -.1},
    {"noncore_runoff_annual": float("nan")}, {"rate_floor": .02},
    {"rate_cap": -.01}, {"day_count": "ACT/ACT"}, {"unknown": 0},
])
def test_invalid_deposit_inputs_fail(change):
    with pytest.raises(ValueError):
        nmd(deposit(**change))


def test_invalid_callbacks_and_behavior_mode_fail():
    with pytest.raises(ValueError, match="behavior_mode"):
        nmd(mode="calibrated")
    with pytest.raises(ValueError, match="reference rate"):
        nmd(rate=float("inf"))
    with pytest.raises(ValueError, match="accrual"):
        project_nmd(deposit(), AS_OF, lambda a, b: .03, lambda day: day - timedelta(days=1))


def term_flows(start, amount, *, months=3, rate=.06, amortizing=False, delay=0):
    ends = (month(start, months), month(start, 2 * months)) if amortizing else (month(start, months),)
    flows, opening, previous = [], amount, start
    for end in ends:
        principal = amount / len(ends)
        flow = ScheduledCashflow(previous, end, end + timedelta(days=delay),
                                 opening * rate * (end - previous).days / 365, principal)
        flows.append(flow)
        opening -= principal
        previous = end
    return tuple(flows), [flow.as_dict() for flow in flows]


def renewal_product(side="asset", **flow_settings):
    flows, _ = term_flows(AS_OF, 1000, **flow_settings)
    return {"name": "term", "side": side, "opening_principal": 1000, "flows": flows}


def renewal(products=None, callback=None, **kwargs):
    return constant_balance_projection(
        products or [renewal_product()], AS_OF, HORIZON,
        callback or (lambda name, start, amount: term_flows(start, amount)),
        borrowing_rate=kwargs.pop("borrowing_rate", .05),
        lending_rate=kwargs.pop("lending_rate", .02), **kwargs,
    )


def test_bullet_renewals_recur_only_before_horizon_and_do_not_include_original_interest():
    result = renewal()
    assert len(result["renewal_events"]) == 3
    expected = 1000 * .06 * (HORIZON - date(2027, 2, 16)).days / 365
    assert result["new_interest_income"] == pytest.approx(expected)
    assert result["incremental_nii"] == pytest.approx(expected)
    assert result["new_interest_expense"] == result["bridge_expense"] == 0
    assert sum(row["incremental_nii"] for row in result["monthly"]) == pytest.approx(expected)
    assert all(row["closing_principal"] == pytest.approx(1000) for row in result["balance_ledger"])
    assert result["max_balance_residual"] == 0
    json.dumps(result, allow_nan=False)


def test_amortization_cohorts_are_grouped_without_double_counting_principal():
    result = renewal([renewal_product(amortizing=True)],
                     lambda name, start, amount: term_flows(start, amount, amortizing=True))
    assert [row["principal_replaced"] for row in result["renewal_events"]] == pytest.approx([500, 750, 625])
    assert len(result["renewal_events"]) == 3
    assert all(row["closing_principal"] == pytest.approx(1000) for row in result["balance_ledger"])
    assert result["max_balance_residual"] < 1e-8


def test_asset_bridge_is_expense_and_liability_bridge_is_income():
    asset = renewal([renewal_product(delay=2)])
    liability = renewal([renewal_product("liability", delay=2)])
    assert asset["bridge_expense"] == pytest.approx(1000 * .05 * 2 / 365)
    assert asset["bridge_income"] == 0
    assert liability["bridge_income"] == pytest.approx(1000 * .02 * 2 / 365)
    assert liability["bridge_expense"] == 0
    assert liability["incremental_nii"] == pytest.approx(-liability["new_interest_expense"] + liability["bridge_income"])


def test_bridge_is_truncated_at_nii_horizon_and_matched_sides_cancel_with_equal_rates():
    start, end = AS_OF, HORIZON - timedelta(days=1)
    flow = ScheduledCashflow(start, end, HORIZON + timedelta(days=2), 0, 1000)
    product = {"name": "asset", "side": "asset", "opening_principal": 1000, "flows": (flow,)}
    result = renewal([product])
    assert result["bridge_expense"] == pytest.approx(1000 * .05 / 365)
    liability = {**product, "name": "liability", "side": "liability"}
    matched = renewal([product, liability], borrowing_rate=.03, lending_rate=.03)
    assert matched["incremental_nii"] == pytest.approx(0)
    assert all(row["incremental_nii"] == pytest.approx(0) for row in matched["monthly"])


def test_initial_pending_principal_is_excluded_from_target_and_not_renewed():
    pending = ScheduledCashflow(date(2026, 8, 15), date(2026, 11, 15),
                                AS_OF + timedelta(days=1), 10, 200)
    product = renewal_product()
    product["flows"] += (pending,)
    result = renewal([product])
    assert result["target_principal"][0]["amount"] == 1000
    assert sum(row["principal_replaced"] for row in result["renewal_events"]) == 3000
    assert result["bridge_expense"] == 0


def test_empty_accruing_product_has_no_future_business():
    product = {"name": "matured", "side": "asset", "opening_principal": 0, "flows": ()}
    result = renewal([product])
    assert result["renewal_events"] == []
    assert result["incremental_nii"] == 0


def test_future_new_business_does_not_change_earlier_months():
    baseline = renewal()
    shifted = renewal(callback=lambda name, start, amount: term_flows(
        start, amount, rate=.12 if start >= date(2027, 8, 16) else .06,
    ))
    assert baseline["monthly"][:9] == shifted["monthly"][:9]
    assert shifted["incremental_nii"] > baseline["incremental_nii"]


def test_nmd_attrition_can_be_replaced_by_future_deposits_without_entering_eve():
    spec = deposit(core_runoff_annual=.2, noncore_runoff_annual=.5, terminal_months=12)
    flows, _ = nmd(spec)
    product = {"name": spec["name"], "side": "liability", "opening_principal": 1000, "flows": flows}

    def replace(name, start, amount):
        return project_nmd({**spec, "balance": amount}, start, lambda a, b: .03, lambda day: day)

    result = renewal([product], replace)
    assert len(result["renewal_events"]) == 11
    assert result["new_interest_expense"] > 0
    assert result["max_balance_residual"] < 1e-8
    assert "eve" not in result


@pytest.mark.parametrize("mutation", [
    lambda rows: rows[0].update(opening_principal=999),
    lambda rows: rows[0].update(side="short"),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows[0].update(flows=[{}]),
    lambda rows: rows[0].update(unknown=1),
])
def test_invalid_renewal_products_fail(mutation):
    products = [renewal_product()]
    mutation(products)
    with pytest.raises(ValueError):
        renewal(products)


def test_invalid_new_business_fails_without_publishing_a_partial_projection():
    with pytest.raises(ValueError, match="repay replacement principal"):
        renewal(callback=lambda name, start, amount: term_flows(start, amount / 2))
    with pytest.raises(ValueError, match="issuance onward"):
        renewal(callback=lambda name, start, amount: term_flows(start + timedelta(days=1), amount))
    with pytest.raises(ValueError, match="return"):
        renewal(callback=lambda name, start, amount: ())
    with pytest.raises(ValueError, match="borrowing_rate"):
        renewal(borrowing_rate=.01, lending_rate=.02)
