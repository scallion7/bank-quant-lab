"""Product conventions and separate projection/discount inputs."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from bank_risk.alm import ALMContract, analyze_alm, payment_date, project_contract
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve


def synthetic_book(*, full=False):
    """Independent offline scenario; removing market_data is explicit, never a fallback."""
    path = Path(__file__).parents[2] / "asset-liability/configs/cny_book.json"
    book = json.loads(path.read_text())
    book.pop("market_data", None)
    if not full:
        for field in ("risk", "hedging", "behavior_sensitivity"):
            book.pop(field, None)
    return book


def test_china_calendar_has_holidays_and_working_weekends():
    assert payment_date(date(2026, 10, 1), "CN_IB") == date(2026, 10, 8)
    assert payment_date(date(2026, 10, 10), "CN_IB") == date(2026, 10, 10)
    assert payment_date(date(2026, 10, 10), "US_FED") == date(2026, 10, 13)


def test_separate_projection_changes_future_coupons_but_discount_does_not():
    as_of = date(2026, 11, 16)
    dc = DateCurve(as_of, ZeroCurve((1/365, 10), (.02, .02)))
    pc = DateCurve(as_of, ZeroCurve((1/365, 10), (.04, .04)))
    c = ALMContract("float", "asset", 1000, as_of, date(2028, 11, 16),
                    3, "bullet", "floating", historical_fixings={as_of: .03})
    old, _ = project_contract(c, dc, as_of)
    same, _ = project_contract(c, dc, as_of, projection_curve=dc)
    changed, _ = project_contract(c, dc, as_of, projection_curve=pc)
    assert same == old
    assert changed[0] == old[0]
    assert changed[1].interest_amount > old[1].interest_amount
    altered_discount, _ = project_contract(c, pc, as_of, projection_curve=pc)
    assert altered_discount == changed


def test_annual_lpr_reset_is_independent_of_quarterly_payments():
    as_of = date(2026, 11, 16)
    dc = DateCurve(as_of, ZeroCurve((1/365, 10), (.02, .02)))
    c = ALMContract("LPR", "asset", 1000, as_of, date(2028, 11, 16),
                    3, "bullet", "floating", historical_fixings={as_of: .03},
                    reset_months=12, index="LPR1Y", calendar="CN_IB")
    paths = {"LPR1Y": [{"date": as_of.isoformat(), "rate": .05}]}
    _, details = project_contract(c, dc, as_of, index_paths=paths)
    assert [d["coupon_rate"] for d in details] == [.03]*4 + [.05]*4
    c360 = replace(c, day_count="ACT/360")
    flows365, _ = project_contract(c, dc, as_of, index_paths=paths)
    flows360, _ = project_contract(c360, dc, as_of, index_paths=paths)
    assert flows360[0].interest_amount / flows365[0].interest_amount == pytest.approx(365/360)
    with pytest.raises(ValueError, match="missing explicit projection"):
        project_contract(c, dc, as_of)


def test_monthly_resets_with_quarterly_payment_preserve_payment_principal():
    as_of = date(2026, 11, 16)
    dc = DateCurve(as_of, ZeroCurve((1/365, 10), (.02, .02)))
    c = ALMContract("monthly", "asset", 1200, as_of, date(2027, 11, 16),
                    3, "equal_principal", "floating", historical_fixings={as_of: .03}, reset_months=1)
    flows, _ = project_contract(c, dc, as_of)
    assert len(flows) == 12
    assert flows[0].payment_date == flows[1].payment_date == flows[2].payment_date
    assert [f.principal_amount for f in flows[:3]] == [0, 0, 300]
    assert sum(f.principal_amount for f in flows) == 1200


def test_cny_book_runs_with_explicit_index_assumptions():
    result = analyze_alm(synthetic_book())
    assert result["currency"] == "CNY"
    assert all(c["calendar"] == "CN_IB" for c in result["contracts"])
    assert sum(m["nii"] for m in result["monthly"]) == pytest.approx(result["base"]["nii_12m"])
