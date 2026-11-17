"""Exercise real analysis through Streamlit; no network calls or saved reports."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
REPORT_PATH = APP_PATH.parent / "reports/analysis.json"


@pytest.fixture(autouse=True)
def saved_report(monkeypatch):
    """Isolate UI tests from the canonical report and concurrent research runs."""
    state = {"text": None}
    original_read, original_write = Path.read_text, Path.write_text

    def read_text(path, *args, **kwargs):
        if path.resolve() == REPORT_PATH:
            if state["text"] is None:
                raise FileNotFoundError(path)
            return state["text"]
        return original_read(path, *args, **kwargs)

    def write_text(path, *args, **kwargs):
        if path.resolve() == REPORT_PATH:
            raise AssertionError("The app must not write its canonical report")
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "write_text", write_text)
    return state


@pytest.fixture
def research_report(saved_report):
    def metrics(rms, extra_loss=0):
        return {"count": 8, "mean": 0, "std": rms, "rms": rms,
                "loss_quantile_95": rms + extra_loss,
                "tail_mean_loss_95": rms * 1.5 + extra_loss}

    results = {method: {
        "gross": metrics(rms), "net": metrics(rms, 10),
        "rms_reduction_vs_parallel_pct": 100 - rms,
    } for method, rms in (("none", 150), ("parallel", 100),
                          ("key_rate", 80), ("covariance", 70))}
    report = {
        "historical_study": {
            "study_id": "artificial-ui-fixture",
            "provenance": {"source": "test-fixture", "file_sha256": "fixture-only"},
            "anchor": {"date": "2017-12-29", "portfolio_value": 1234567.0},
            "coverage": {split: {"candidate_pairs": 10, "retained_pairs": 8}
                         for split in ("train", "validation", "test")},
            "selection": {"selected_alpha": 0.5, "candidates": [
                {"alpha": 0.1, "validation_gross_rms": 90},
                {"alpha": 0.5, "validation_gross_rms": 80},
            ]},
            "main_results": results,
            "comparisons": {
                "covariance_vs_parallel": {"delta_rms": -30, "ci95": [-45, -10]},
                "key_rate_vs_parallel": {"delta_rms": -20, "ci95": [-35, 5]},
            },
            "annual_results": {"2021": results, "2022": results},
            "sensitivity": [{
                "gross_limit": limit, "cost_bps": cost,
                "methods": {method: {**values, "weights": [0, 0, 0], "cost": cost * 10}
                            for method, values in results.items()},
            } for limit, cost in ((1.5, 0), (3.0, 2))],
            "limitations": ["人工界面测试记录，不代表金融实验结论。"],
        },
        "benchmark": {"cases": [{"portfolio_size": 10, "scenario_count": 8}]},
    }
    saved_report["text"] = json.dumps(report, ensure_ascii=False)
    return report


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
    assert [tab.label for tab in application.tabs] == [
        "组合概览", "压力与对冲", "来源与口径", "保留历史研究"
    ]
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


def test_missing_research_section_offers_command_without_recomputing(saved_report):
    saved_report["text"] = '{"schema_version": 1}'
    application = app()
    assert not application.exception
    assert not application.error
    assert any("尚未包含历史研究章节" in item.value for item in application.info)
    assert any("bank-risk research" in item.value for item in application.code)
    assert len(application.get("plotly_chart")) == 3


@pytest.mark.parametrize("text", ["not-json", '{"historical_study": {}}'])
def test_unreadable_or_incomplete_research_keeps_live_analysis_available(saved_report, text):
    saved_report["text"] = text
    application = app()
    assert not application.exception
    assert not application.error
    assert application.warning
    assert len(application.metric) == 3
    assert len(dataframe_with(application, "净损益（USD）")) == 12


def test_frozen_research_displays_report_values_from_project_path(
    tmp_path, monkeypatch, research_report
):
    monkeypatch.chdir(tmp_path)
    application = app()
    assert not application.exception
    assert not application.error
    assert any("侧栏的曲线来源、观察日、预算和成本不会改变" in item.value
               for item in application.info)
    assert any("2017-12-29" in item.value and "0.5" in item.value
               for item in application.markdown)
    main = dataframe_with(application, "相对总体DV01的RMS下降（%）")
    assert list(main["毛损益 RMS（USD）"]) == [150, 100, 80, 70]
    assert list(main["相对总体DV01的RMS下降（%）"]) == [-50, 0, 20, 30]
    comparisons = dataframe_with(application, "95%区间上界（USD）")
    assert list(comparisons["角色"]) == ["预定主比较", "辅助比较"]
    assert list(comparisons["RMS差（USD）"]) == [-30, -20]
    assert list(comparisons["95%区间上界（USD）"]) == [-10, 5]
    assert len(dataframe_with(application, "研究总限额（百万 USD）")) == 8
    assert len(application.get("plotly_chart")) == 4
    assert any(item.label == "组合总值批量重估性能记录" for item in application.expander)


def test_frozen_study_is_unchanged_by_live_cost_budget_and_date(
    tmp_path, research_report, saved_report
):
    application = app()
    main = dataframe_with(application, "相对总体DV01的RMS下降（%）").copy()
    comparisons = dataframe_with(application, "95%区间上界（USD）").copy()
    sensitivity = dataframe_with(application, "研究总限额（百万 USD）").copy()
    frozen_text = saved_report["text"]
    application.number_input(key="cost_bps").set_value(30.0).run()
    application.number_input(key="gross_limit").set_value(0.0).run()
    assert not application.exception
    assert np.all(dataframe_with(application, "单次成本（USD）")["单次成本（USD）"] == 0)

    path = tmp_path / "gsw.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", *[f"SVENY{year:02d}" for year in range(1, 11)]])
        writer.writerow(["2025-01-02", *(["2.0"] * 10)])
        writer.writerow(["2025-01-03", *(["5.0"] * 10)])
    application.session_state["gsw_path"] = str(path)
    application.selectbox(key="source").select("gsw").run()
    latest = application.metric[0].value
    application.selectbox(key="observation_date").select("2025-01-02").run()
    assert not application.exception
    assert not application.error
    assert latest != application.metric[0].value
    pd.testing.assert_frame_equal(main, dataframe_with(application, "相对总体DV01的RMS下降（%）"))
    pd.testing.assert_frame_equal(comparisons, dataframe_with(application, "95%区间上界（USD）"))
    pd.testing.assert_frame_equal(sensitivity, dataframe_with(application, "研究总限额（百万 USD）"))
    assert saved_report["text"] == frozen_text
