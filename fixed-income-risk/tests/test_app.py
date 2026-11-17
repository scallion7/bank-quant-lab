"""Exercise real analysis through Streamlit; no network calls or saved reports."""

import csv
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def app():
    return AppTest.from_file(APP_PATH, default_timeout=20).run()


def dataframe_with(application, column):
    frames = [item.value for item in application.dataframe if column in item.value.columns]
    assert len(frames) == 1
    return frames[0]


def test_default_app_runs_offline_from_unrelated_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    application = app()
    assert not application.exception
    assert not application.error
    assert len(application.metric) == 3
    assert any("synthetic" in message.value for message in application.info)
    assert [tab.label for tab in application.tabs] == ["组合概览", "压力与对冲", "来源与口径"]
    assert len(application.get("plotly_chart")) == 3
    scenarios = dataframe_with(application, "净损益（USD）")
    assert len(scenarios) == 12
    assert len(scenarios["方案"].unique()) == 3


def test_cost_widget_recomputes_real_hedges_and_net_pnl():
    application = app()
    before = dataframe_with(application, "单次成本（USD）").copy()
    before_pnl = dataframe_with(application, "净损益（USD）")["净损益（USD）"].to_numpy().copy()
    application.number_input(key="cost_bps").set_value(30.0).run()
    assert not application.exception
    assert not application.error
    diagnostics = dataframe_with(application, "单次成本（USD）")
    scenarios = dataframe_with(application, "净损益（USD）")
    assert not np.allclose(before["单次成本（USD）"], diagnostics["单次成本（USD）"])
    assert not np.allclose(before_pnl, scenarios["净损益（USD）"])
    for _, row in diagnostics.iterrows():
        expected_cost = row["总对冲面值（百万 USD）"] * 1_000_000 * 30e-4
        assert row["单次成本（USD）"] == pytest.approx(expected_cost)
        selected = scenarios[scenarios["方案"] == row["方案"]]
        np.testing.assert_allclose(
            selected["毛损益（USD）"] - selected["净损益（USD）"], expected_cost, atol=1e-8
        )


def test_zero_budget_removes_positions_costs_and_hedging_effect():
    application = app()
    original = dataframe_with(application, "单次成本（USD）")
    assert original["总对冲面值（百万 USD）"].max() > 0
    application.number_input(key="gross_limit").set_value(0.0).run()
    assert not application.exception
    assert not application.error
    diagnostics = dataframe_with(application, "单次成本（USD）")
    assert np.all(diagnostics["总对冲面值（百万 USD）"] == 0)
    assert np.all(diagnostics["单次成本（USD）"] == 0)
    assert np.all(diagnostics["求解迭代次数"] == 0)
    scenarios = dataframe_with(application, "净损益（USD）")
    for _, rows in scenarios.groupby("情景"):
        np.testing.assert_allclose(rows["净损益（USD）"], rows["净损益（USD）"].iloc[0])
        np.testing.assert_allclose(rows["毛损益（USD）"], rows["净损益（USD）"])
    positions = dataframe_with(application, "对冲工具")
    assert np.all(positions.drop(columns="对冲工具").to_numpy() == 0)


def test_missing_gsw_file_stops_with_download_instruction_and_no_fallback(tmp_path):
    application = app()
    application.session_state["gsw_path"] = str(tmp_path / "missing.csv")
    application.selectbox(key="source").select("gsw").run()
    assert not application.exception
    assert any("未找到 GSW 本地文件" in message.value for message in application.error)
    assert any("bank-risk fetch-gsw" in code.value for code in application.code)
    assert len(application.metric) == 0
    assert not any("synthetic" in message.value for message in application.info)


def test_gsw_date_defaults_to_latest_valid_and_change_uses_exact_observation(tmp_path):
    path = tmp_path / "gsw.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", *[f"SVENY{year:02d}" for year in range(1, 11)]])
        writer.writerow(["2025-01-02", *(["2.0"] * 10)])
        writer.writerow(["2025-01-03", *(["5.0"] * 10)])
        writer.writerow(["2025-01-06", *(["NA"] * 10)])
    application = app()
    application.session_state["gsw_path"] = str(path)
    application.selectbox(key="source").select("gsw").run()
    assert not application.exception
    assert not application.error
    assert application.selectbox(key="observation_date").value == "2025-01-03"
    assert any("实际观察日：2025-01-03" in message.value for message in application.info)
    latest_value = application.metric[0].value
    application.selectbox(key="observation_date").select("2025-01-02").run()
    assert not application.exception
    assert not application.error
    assert any("实际观察日：2025-01-02" in message.value for message in application.info)
    assert application.metric[0].value != latest_value
