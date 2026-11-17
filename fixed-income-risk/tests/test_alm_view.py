"""Saved ALM result compatibility and interactive read-only views."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_alm_cny import synthetic_book

from bank_risk.alm import analyze_alm


def app(result):
    application = AppTest.from_string(
        "import streamlit as st\nfrom bank_risk.presentation import _alm\n"
        "_alm(st.session_state['fixture'])"
    )
    application.session_state["fixture"] = result
    return application.run(timeout=30)


def test_unversioned_saved_result_remains_readable():
    config = json.loads((Path(__file__).parents[2] / "asset-liability/configs/book.json").read_text())
    current = analyze_alm(config)
    old = {k: v for k, v in current.items() if k not in ("schema_version", "monthly", "behavior_mode")}
    old["scenarios"] = [{k: row[k] for k in ("name", "shock_bps", "asset_pv", "liability_pv",
                                            "eve", "interest_income_12m", "interest_expense_12m",
                                            "nii_12m", "delta_eve", "delta_nii")}
                        for row in current["scenarios"]]
    old["contracts"] = [{k: v for k, v in row.items() if k not in (
        "monthly", "accruing_principal", "pending_principal", "remaining_principal", "signed_interest_12m")}
        for row in current["contracts"]]
    application = app(old)
    assert not application.exception
    assert not application.error
    assert len(application.metric) == 4
    assert len(application.get("plotly_chart")) == 1


@pytest.fixture(scope="module")
def extended_result():
    return analyze_alm(synthetic_book(full=True))


def test_extended_cny_views_select_saved_results_without_computing(extended_result, monkeypatch):
    before = copy.deepcopy(extended_result)

    def forbidden(*args, **kwargs):
        raise AssertionError("read-only view must not compute")

    monkeypatch.setattr("bank_risk.alm.analyze_alm", forbidden)
    application = app(extended_result)
    assert not application.exception
    assert not application.error
    metrics = {m.label: m.value for m in application.metric}
    assert metrics["恒定计息余额 NII（CNY）"] == f"{extended_result['operating']['nii_12m']:,.2f}"
    application.selectbox(key="alm_risk_mode").set_value("dynamic").run()
    application.selectbox(key="alm_hedge_method").set_value("key_rate").run()
    assert not application.exception
    assert not application.error
    table = next(item.value for item in application.dataframe
                 if "pnl_vs_unhedged_base_after_cost" in item.value.columns)
    pd.testing.assert_frame_equal(table, pd.DataFrame(extended_result["hedging"]["methods"]["key_rate"]["validation"]))
    assert extended_result == before


def test_behavior_sensitivity_is_visible_without_operating_projection():
    book = synthetic_book(full=True)
    for key in ("balance_sheet", "risk", "hedging"):
        book.pop(key)
    result = analyze_alm(book)
    application = app(result)
    assert not application.exception
    assert any("deposit" in table.value.columns for table in application.dataframe)
