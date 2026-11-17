import copy
import json
import math
from pathlib import Path

import pytest

from bank_risk.lifecycle import analyze_lifecycle


def simple_book():
    dates = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"]
    return {
        "portfolio_name": "analytic book", "currency": "USD", "source": "synthetic",
        "description": "Zero curve and explicit rates for analytic accounting checks",
        "bonds": [{"name": "bond", "dated_date": "2025-11-21", "maturity_date": "2026-11-21",
                   "coupon_rate": 0.0, "notional": 1000}],
        "initial_units": {"bond": 1}, "initial_cash": -100, "cost_bps": 0,
        "curves": [{"date": day, "tenors": [1 / 365, 5.0], "rates": [0, 0]} for day in dates],
        "funding": [{"date": day, "lending_rate": 0, "borrowing_rate": 0} for day in dates],
        "orders": [],
    }


def test_zero_rate_maturity_moves_principal_to_cash_without_profit():
    result = analyze_lifecycle(simple_book())
    assert [row["wealth"] for row in result["ledger"]] == [900] * 4
    assert [row["values"]["bond"] for row in result["ledger"]] == [1000, 1000, 0, 0]
    assert [row["cash"] for row in result["ledger"]] == [-100, -100, 900, 900]
    assert result["summary"]["total_principal_paid"] == 1000
    assert result["summary"]["total_pnl"] == 0


def test_negative_holdings_pay_principal_instead_of_receiving_it():
    config = simple_book()
    config["initial_units"]["bond"] = -1
    config["initial_cash"] = 2000
    result = analyze_lifecycle(config)
    assert [row["wealth"] for row in result["ledger"]] == [1000] * 4
    assert result["summary"]["total_principal_paid"] == -1000
    assert result["ledger"][-1]["cash"] == 1000


def test_predecided_purchase_is_self_financing_and_fee_is_charged_once():
    config = simple_book()
    config["cost_bps"] = 10
    config["orders"] = [{"instrument": "bond", "decided_on": "2026-11-19",
                         "execute_on": "2026-11-20", "target_units": 2}]
    result = analyze_lifecycle(config)
    assert [row["wealth"] for row in result["ledger"]] == [900, 899, 899, 899]
    assert result["summary"]["total_principal_paid"] == 2000
    assert result["summary"]["total_trade_cost"] == 1
    assert result["trades"][0]["cash_transfer"] == -1000
    assert result["ledger"][1]["units"]["bond"] == 2


def test_coupon_on_execution_day_belongs_to_opening_holder():
    config = simple_book()
    config["bonds"][0].update(dated_date="2025-11-20", maturity_date="2027-11-20", coupon_rate=.1)
    config["orders"] = [{"instrument": "bond", "decided_on": "2026-11-19",
                         "execute_on": "2026-11-20", "target_units": 2}]
    result = analyze_lifecycle(config)
    assert result["ledger"][1]["coupon_paid"] == 50  # Old one unit, not today's two units.
    assert result["summary"]["total_pnl"] == 0
    assert result["ledger"][1]["carry"] == pytest.approx(50 / 184)
    assert result["ledger"][1]["carry"] + result["ledger"][1]["roll_and_pull_to_par"] == pytest.approx(0)


@pytest.mark.parametrize("cash, rate", [(1000, .03), (-1000, .06)])
def test_funding_uses_opening_balance_previous_rate_and_actual_weekend_days(cash, rate):
    config = simple_book()
    config["initial_units"]["bond"] = 0
    config["initial_cash"] = cash
    for row in config["funding"]:
        row.update(lending_rate=.03, borrowing_rate=.06)
    # The Monday rate cannot affect interest for Friday-to-Monday.
    config["funding"][2].update(lending_rate=.5, borrowing_rate=.6)
    result = analyze_lifecycle(config)
    friday_cash = cash * (1 + rate / 365)
    monday = result["ledger"][2]
    assert monday["interval_days"] == 3
    assert monday["applied_funding_rate"] == rate
    assert monday["cash_interest"] == pytest.approx(friday_cash * rate * 3 / 365)
    assert monday["cash"] == pytest.approx(friday_cash * (1 + rate * 3 / 365))


def test_discount_accretion_and_curve_shock_have_an_independent_analytic_price():
    config = simple_book()
    config["curves"][0]["rates"] = [.04, .04]
    config["curves"][1]["rates"] = [.05, .05]
    config["funding"][0].update(lending_rate=0, borrowing_rate=0)
    result = analyze_lifecycle(config)
    row = result["ledger"][1]
    old = 1000 * math.exp(-.04 * 4 / 365)
    aged = 1000 * math.exp(-.04 * 3 / 365)
    current = 1000 * math.exp(-.05 * 3 / 365)
    assert row["carry"] == 0
    assert row["roll_and_pull_to_par"] == pytest.approx(aged - old)
    assert row["curve_pnl"] == pytest.approx(current - aged)
    assert row["wealth_change"] == pytest.approx(current - old)


def test_future_curves_funding_and_orders_cannot_change_the_past():
    config = simple_book()
    config["bonds"][0].update(dated_date="2025-11-20", maturity_date="2027-11-20", coupon_rate=.04)
    original = analyze_lifecycle(config)
    changed = copy.deepcopy(config)
    changed["curves"][2]["rates"] = [.08, .09]
    changed["funding"][2].update(lending_rate=.02, borrowing_rate=.08)
    changed["orders"] = [{"instrument": "bond", "decided_on": "2026-11-20",
                          "execute_on": "2026-11-23", "target_units": -2}]
    altered = analyze_lifecycle(changed)
    assert altered["ledger"][:2] == original["ledger"][:2]


def test_canonical_demo_contains_required_events_and_closes_every_identity():
    config = json.loads((Path(__file__).parents[1] / "configs/lifecycle.json").read_text())
    before = copy.deepcopy(config)
    result = analyze_lifecycle(config)
    assert config == before
    json.dumps(result, allow_nan=False)
    assert result["summary"]["trade_count"] == 2
    assert result["summary"]["total_trade_cost"] == pytest.approx(60)
    assert result["summary"]["total_principal_paid"] == 200000
    assert result["summary"]["total_cash_interest"] < 0
    assert result["summary"]["total_curve_pnl"] < 0
    for row in result["ledger"]:
        assert row["wealth"] == pytest.approx(row["cash"] + sum(
            row["units"][name] * value for name, value in row["values"].items()), abs=1e-7)
        assert abs(row["pnl_identity_residual"]) <= row["identity_tolerance"]
        assert abs(row["cash_identity_residual"]) <= row["identity_tolerance"]
    assert result["summary"]["total_pnl"] == pytest.approx(result["summary"]["total_attributed_pnl"], abs=1e-7)


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(source="market"),
    lambda c: c.update(initial_cash=float("nan")),
    lambda c: c.update(cost_bps=-1),
    lambda c: c["initial_units"].update(bond=True),
    lambda c: c["initial_units"].update(unknown=0),
    lambda c: c["curves"].pop(1),
    lambda c: c["curves"].reverse(),
    lambda c: c["curves"][1].update(date="2026-11-21"),
    lambda c: c["curves"][1].update(tenors=[1 / 365, 6]),
    lambda c: c["curves"][1].update(rates=[float("inf"), .02]),
    lambda c: c["funding"].pop(),
    lambda c: c["funding"].append(c["funding"][0]),
    lambda c: c["funding"][0].update(lending_rate=.1, borrowing_rate=.05),
    lambda c: c["funding"][0].update(lending_rate=-400, borrowing_rate=-400),
    lambda c: c["bonds"].append(c["bonds"][0]),
    lambda c: c["bonds"][0].update(dated_date="2026-11-21", maturity_date="2027-11-21"),
])
def test_invalid_inputs_fail(mutation):
    config = simple_book()
    mutation(config)
    with pytest.raises(ValueError):
        analyze_lifecycle(config)


@pytest.mark.parametrize("changes", [
    {"instrument": "unknown"}, {"decided_on": "2026-11-20"},
    {"decided_on": "2026-11-15"}, {"execute_on": "2026-11-19"},
    {"execute_on": "2026-11-21"}, {"execute_on": "2026-11-23"},
    {"target_units": float("inf")}, {"target_units": True},
])
def test_invalid_or_anticipating_orders_fail(changes):
    config = simple_book()
    config["orders"] = [{"instrument": "bond", "decided_on": "2026-11-19",
                         "execute_on": "2026-11-20", "target_units": 2} | changes]
    with pytest.raises(ValueError):
        analyze_lifecycle(config)


def test_duplicate_orders_and_curve_coverage_fail():
    config = simple_book()
    order = {"instrument": "bond", "decided_on": "2026-11-19",
             "execute_on": "2026-11-20", "target_units": 2}
    config["orders"] = [order, order]
    with pytest.raises(ValueError, match="one target order"):
        analyze_lifecycle(config)
    config["orders"] = []
    for row in config["curves"]:
        row["tenors"] = [.1, 5]
    with pytest.raises(ValueError, match="outside"):
        analyze_lifecycle(config)
