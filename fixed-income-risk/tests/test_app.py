"""Exercise real analysis through Streamlit; no network calls or saved reports."""

import csv
import json
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bank_risk import __version__
from bank_risk.config import load_dated_config
from bank_risk.dated_pipeline import analyze_treasury_dated
from bank_risk.treasury import PAR_NODES

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
REPORT_PATH = APP_PATH.parent / "reports/analysis.json"
DATED_CONFIG_PATH = APP_PATH.parent / "configs/dated_bonds.json"


@pytest.fixture(autouse=True)
def no_ui_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The UI must only read local market files")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)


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
        if path.resolve() in {REPORT_PATH, DATED_CONFIG_PATH}:
            raise AssertionError("The app must not write its report or dated config")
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


def tab(application, label):
    return next(item for item in application.tabs if item.label == label)


def annual_metrics(application):
    labels = {"原组合模型价值（USD）", "原组合 DV01（USD/bp）", "平移久期（年）"}
    return [item for item in application.metric if item.label in labels]


def test_default_app_runs_offline_from_unrelated_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    application = app()
    assert not application.exception
    assert not application.error
    assert len(annual_metrics(application)) == 3
    assert any("synthetic" in message.value for message in application.info)
    assert [tab.label for tab in application.tabs] == [
        "组合概览", "压力与对冲", "来源与口径", "保留历史研究", "日期化估值",
        "实券复核", "跨日账簿", "资产负债管理", "任务与性能", "信用风险"
    ]
    assert len(tab(application, "组合概览").get("plotly_chart")) == 2
    assert len(tab(application, "压力与对冲").get("plotly_chart")) == 1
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


def test_missing_gsw_file_stops_annual_model_without_blocking_dated_tab(tmp_path):
    application = app()
    application.session_state["gsw_path"] = str(tmp_path / "missing.csv")
    application.selectbox(key="source").select("gsw").run()
    assert not application.exception
    assert any("未找到 GSW 本地文件" in message.value for message in application.error)
    assert any("bank-risk fetch-gsw" in code.value for code in application.code)
    assert len(annual_metrics(application)) == 0
    assert not any("曲线来源：synthetic" in message.value for message in application.info)
    dated = tab(application, "日期化估值")
    assert not dated.error
    assert len(dated.metric) == 5
    assert any("结算日：2026-11-16" in message.value for message in dated.markdown)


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
    latest_value = annual_metrics(application)[0].value
    application.selectbox(key="observation_date").select("2025-01-02").run()
    assert not application.exception
    assert not application.error
    assert any("实际观察日：2025-01-02" in message.value for message in application.info)
    assert annual_metrics(application)[0].value != latest_value


def test_missing_research_section_offers_command_without_recomputing(saved_report):
    saved_report["text"] = '{"schema_version": 1}'
    application = app()
    assert not application.exception
    assert not application.error
    assert any("尚未包含历史研究章节" in item.value for item in application.info)
    assert any("bank-risk research" in item.value for item in application.code)
    assert len(tab(application, "保留历史研究").get("plotly_chart")) == 0


@pytest.mark.parametrize("text", ["not-json", '{"historical_study": {}}'])
def test_unreadable_or_incomplete_research_keeps_live_analysis_available(saved_report, text):
    saved_report["text"] = text
    application = app()
    assert not application.exception
    assert not application.error
    assert application.warning
    assert len(annual_metrics(application)) == 3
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
    assert len(tab(application, "保留历史研究").get("plotly_chart")) == 1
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
    latest = annual_metrics(application)[0].value
    application.selectbox(key="observation_date").select("2025-01-02").run()
    assert not application.exception
    assert not application.error
    assert latest != annual_metrics(application)[0].value
    pd.testing.assert_frame_equal(main, dataframe_with(application, "相对总体DV01的RMS下降（%）"))
    pd.testing.assert_frame_equal(comparisons, dataframe_with(application, "95%区间上界（USD）"))
    pd.testing.assert_frame_equal(sensitivity, dataframe_with(application, "研究总限额（百万 USD）"))
    assert saved_report["text"] == frozen_text


def test_dated_view_distinguishes_quotes_amounts_and_payment_entitlement():
    application = app()
    dated = tab(application, "日期化估值")
    assert not application.exception
    assert not dated.error
    assert len(dated.metric) == 5
    figures = [json.loads(chart.proto.spec) for chart in dated.get("plotly_chart")]
    assert any(any(trace.get("name") == "归本次买方" for trace in figure["data"])
               for figure in figures)
    assert any("结算日：2026-11-16" in item.value for item in dated.markdown)
    assert any("保持节点利率不变" in item.value for item in dated.caption)
    positions = dataframe_with(dated, "全价（每100面值）")
    np.testing.assert_allclose(positions["全价（每100面值）"],
                               positions["净价（每100面值）"] + positions["应计（每100面值）"])
    np.testing.assert_allclose(positions["结算全价金额（USD）"],
                               positions["全价（每100面值）"] * positions["面值（USD）"] / 100)
    cashflows = dataframe_with(dated, "归本次买方")
    deferred = cashflows[cashflows["合同计息终日"] == "2026-11-15"].iloc[0]
    assert deferred["实际支付日"] == "2026-11-16"
    assert not deferred["归本次买方"]
    assert deferred["权属说明"] == "结算当日排除"
    assert deferred["买方结算现值（USD）"] == 0


def test_dated_settlement_lag_changes_same_day_entitlement_and_accrual():
    application = app()
    before = dataframe_with(tab(application, "日期化估值"), "应计（每100面值）").copy()
    application.number_input(key="dated_settlement_days").set_value(0).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert any("结算日：2026-11-13" in item.value for item in dated.markdown)
    cashflows = dataframe_with(dated, "归本次买方")
    deferred = cashflows[cashflows["合同计息终日"] == "2026-11-15"].iloc[0]
    assert deferred["归本次买方"]
    after = dataframe_with(dated, "应计（每100面值）")
    assert after["应计（每100面值）"].iloc[0] > before["应计（每100面值）"].iloc[0]


def test_dated_calendar_skips_juneteenth_and_weekend_without_silently_adjusting_trade():
    application = app()
    application.date_input(key="dated_trade_date").set_value(date(2026, 6, 18)).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert any("结算日：2026-06-22" in item.value for item in dated.markdown)
    application.date_input(key="dated_trade_date").set_value(date(2026, 6, 20)).run()
    dated = tab(application, "日期化估值")
    assert not application.exception
    assert any("日期化估值未完成" in item.value for item in dated.error)
    assert len(dated.metric) == 0
    assert len(annual_metrics(application)) == 3
    assert len(dataframe_with(tab(application, "压力与对冲"), "净损益（USD）")) == 12


def test_dated_page_is_independent_of_annual_controls_and_does_not_write(
    tmp_path, saved_report, research_report
):
    application = app()
    before = dataframe_with(tab(application, "日期化估值"), "全价（每100面值）").copy()
    frozen = saved_report["text"]
    application.number_input(key="cost_bps").set_value(30.0).run()
    application.number_input(key="gross_limit").set_value(0.0).run()
    path = tmp_path / "gsw.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", *[f"SVENY{year:02d}" for year in range(1, 11)]])
        writer.writerow(["2025-01-02", *(["2.0"] * 10)])
    application.session_state["gsw_path"] = str(path)
    application.selectbox(key="source").select("gsw").run()
    assert not application.exception and not application.error
    pd.testing.assert_frame_equal(before, dataframe_with(tab(application, "日期化估值"), "全价（每100面值）"))
    assert saved_report["text"] == frozen


def test_dated_provided_curve_disables_reference_date_relabelling(monkeypatch):
    config = json.loads(DATED_CONFIG_PATH.read_text())
    config["curve"]["source"] = "provided"
    config["curve"]["description"] = "人工测试的用户曲线"
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if path.resolve() == DATED_CONFIG_PATH:
            return json.dumps(config)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    application = app()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert application.date_input(key="dated_trade_date").disabled
    assert any("用户提供曲线的参考日固定" in item.value for item in dated.caption)


def test_dated_short_curve_error_keeps_other_tabs_available(monkeypatch):
    config = json.loads(DATED_CONFIG_PATH.read_text())
    config["curve"]["tenors"] = [1.0, 10.0]
    config["curve"]["rates"] = [0.04, 0.04]
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if path.resolve() == DATED_CONFIG_PATH:
            return json.dumps(config)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    application = app()
    dated = tab(application, "日期化估值")
    assert not application.exception
    assert any("日期化估值未完成" in item.value for item in dated.error)
    assert len(annual_metrics(application)) == 3
    assert len(dataframe_with(tab(application, "压力与对冲"), "净损益（USD）")) == 12


@pytest.fixture
def treasury_file(tmp_path):
    """Small synthetic quotes only; no dependency on a real downloaded XML."""
    def create(rows=None):
        atom = "{http://www.w3.org/2005/Atom}"
        metadata = "{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}"
        data = "{http://schemas.microsoft.com/ado/2007/08/dataservices}"
        root = ET.Element(f"{atom}feed")
        observations = rows if rows is not None else [
            ("2026-11-12", 2.0), ("2026-11-13", 4.0),
            ("2026-11-16", 5.0), ("2026-11-17", None),
        ]
        for observation, quote in observations:
            entry = ET.SubElement(root, f"{atom}entry")
            content = ET.SubElement(entry, f"{atom}content")
            properties = ET.SubElement(content, f"{metadata}properties")
            ET.SubElement(properties, f"{data}NEW_DATE").text = observation + "T00:00:00"
            for column, _ in PAR_NODES:
                field = ET.SubElement(properties, f"{data}{column}")
                if quote is None:
                    field.set(f"{metadata}null", "true")
                else:
                    field.text = str(quote)
        path = tmp_path / "treasury_par.xml"
        path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
        return path

    return create


def use_treasury(application, path):
    application.session_state["dated_treasury_path"] = str(path)
    return application.selectbox(key="dated_source").select("treasury").run()


def dated_source_record(dated_tab):
    records = [json.loads(item.value) for item in dated_tab.json]
    return next(record for record in records if "provenance" in record and "config" in record)


def test_treasury_precise_date_binds_quotes_model_curve_and_trade(treasury_file):
    path = treasury_file()
    config = load_dated_config(DATED_CONFIG_PATH)
    application = use_treasury(app(), path)
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert application.selectbox(key="dated_treasury_date").value == config["trade_date"]
    assert application.selectbox(key="dated_treasury_date").options == [
        "2026-11-12", "2026-11-13", "2026-11-16"
    ]
    assert not any(widget.key == "dated_trade_date" for widget in application.date_input)
    expected = analyze_treasury_dated(config, "2026-11-13", path)
    record = dated_source_record(dated)
    assert record["config"]["trade_date"] == record["config"]["curve"]["reference_date"] == "2026-11-13"
    assert record["config"]["curve"]["source"] == "provided"
    assert record["provenance"]["source"] == "treasury_par_bootstrap"
    assert record["provenance"]["file_sha256"] == expected["provenance"]["file_sha256"]
    assert record["config"]["curve"]["rates"] == expected["config"]["curve"]["rates"]
    before_value = dated.metric[0].value

    application.selectbox(key="dated_treasury_date").select("2026-11-12").run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    record = dated_source_record(dated)
    expected = analyze_treasury_dated(config, "2026-11-12", path)
    assert record["provenance"]["observation_date"] == record["config"]["trade_date"] == "2026-11-12"
    assert record["config"]["curve"]["reference_date"] == "2026-11-12"
    assert record["config"]["curve"]["rates"] == expected["config"]["curve"]["rates"]
    assert dated.metric[0].value != before_value
    assert float(dated.metric[0].value.replace(",", "")) == pytest.approx(
        expected["totals"]["dirty_value"], abs=0.005
    )


def test_treasury_missing_config_date_defaults_explicitly_to_latest_complete_quote(treasury_file):
    path = treasury_file([("2026-11-12", 2.0), ("2026-11-16", 5.0), ("2026-11-17", None)])
    application = use_treasury(app(), path)
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert application.selectbox(key="dated_treasury_date").value == "2026-11-16"
    assert any("配置交易日 2026-11-13 不在完整报价列表" in item.value for item in dated.caption)
    assert any("实际选择：2026-11-16" in item.value for item in dated.caption)
    assert dated_source_record(dated)["provenance"]["observation_date"] == "2026-11-16"


def test_treasury_view_distinguishes_par_model_zero_and_unobserved_day_anchor(treasury_file):
    application = use_treasury(app(), treasury_file())
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    nodes = dataframe_with(dated, "日期原始 par 报价（%）")
    assert len(nodes) == 11
    np.testing.assert_allclose(nodes["日期原始 par 报价（%）"], 4.0)
    assert not np.allclose(nodes["日期原始 par 报价（%）"], nodes["日期模型 zero 利率（%）"])
    assert np.max(np.abs(nodes["日期报价误差（bp）"])) <= 1e-6
    assert any("1日节点沿用1月模型 zero" in item.value and "非观测隔夜报价" in item.value
               for item in dated.caption)
    figures = [json.loads(chart.proto.spec) for chart in dated.get("plotly_chart")]
    curve = next(figure for figure in figures
                 if any(trace.get("name") == "官方 par 报价" for trace in figure["data"]))
    anchor = next(trace for trace in curve["data"] if trace.get("name") == "1日推导节点（非报价）")
    assert anchor["x"] == pytest.approx([1 / 365])
    record = dated_source_record(dated)
    assert record["provenance"]["calibration"]["short_end_anchor"]["observed_quote"] is False


@pytest.mark.parametrize("kind", ["missing", "malformed", "incomplete"])
def test_unusable_treasury_file_only_blocks_dated_tab_and_never_downloads(
    tmp_path, treasury_file, kind, saved_report, research_report
):
    path = tmp_path / "missing.xml"
    if kind == "malformed":
        path.write_bytes(b"<feed><broken")
    elif kind == "incomplete":
        path = treasury_file([("2026-11-13", None)])
    frozen = saved_report["text"]
    application = use_treasury(app(), path)
    dated = tab(application, "日期化估值")
    assert not application.exception
    assert any("日期 Treasury 本地文件无法使用" in item.value for item in dated.error)
    assert any("fetch-treasury --year 2026" in item.value for item in dated.code)
    assert len(dated.metric) == 0
    assert len(annual_metrics(application)) == 3
    assert len(dataframe_with(tab(application, "压力与对冲"), "净损益（USD）")) == 12
    assert not tab(application, "保留历史研究").error
    assert saved_report["text"] == frozen


def test_dated_cost_and_zero_budget_are_independent_and_recompute_four_scenarios(
    saved_report, research_report
):
    application = app()
    dated = tab(application, "日期化估值")
    before = dataframe_with(dated, "日期净损益（USD）").copy()
    annual = dataframe_with(application, "净损益（USD）").copy()
    frozen = saved_report["text"]
    assert len(before) == 12 and before["日期情景"].nunique() == 4
    application.number_input(key="dated_cost_bps").set_value(30.0).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    diagnostics = dataframe_with(dated, "日期单次成本（USD）")
    scenarios = dataframe_with(dated, "日期净损益（USD）")
    assert not np.allclose(before["日期净损益（USD）"], scenarios["日期净损益（USD）"])
    for _, item in diagnostics.iterrows():
        expected = item["日期总对冲面值（百万 USD）"] * 1_000_000 * 30e-4
        assert item["日期单次成本（USD）"] == pytest.approx(expected)
        selected = scenarios[scenarios["日期方案"] == item["日期方案"]]
        np.testing.assert_allclose(selected["日期毛损益（USD）"] - selected["日期净损益（USD）"],
                                   expected, atol=1e-8)
    application.number_input(key="dated_gross_limit").set_value(0.0).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    diagnostics = dataframe_with(dated, "日期单次成本（USD）")
    assert np.all(diagnostics["日期总对冲面值（百万 USD）"] == 0)
    assert np.all(diagnostics["日期单次成本（USD）"] == 0)
    risk = dataframe_with(dated, "日期风险期限（年）")
    np.testing.assert_allclose(risk["日期不对冲 KRD（USD/bp）"], risk["日期总体 DV01 对冲 KRD（USD/bp）"])
    scenarios = dataframe_with(dated, "日期净损益（USD）")
    for _, rows in scenarios.groupby("日期情景"):
        np.testing.assert_allclose(rows["日期净损益（USD）"], rows["日期净损益（USD）"].iloc[0])
    pd.testing.assert_frame_equal(annual, dataframe_with(application, "净损益（USD）"))
    assert saved_report["text"] == frozen


def test_dated_single_instrument_limit_is_applied_without_changing_annual_budget():
    application = app()
    application.number_input(key="dated_per_instrument_limit").set_value(0.0).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    positions = dataframe_with(dated, "日期对冲工具")
    assert np.all(positions.drop(columns="日期对冲工具").to_numpy() == 0)
    assert dataframe_with(application, "总对冲面值（百万 USD）")["总对冲面值（百万 USD）"].max() > 0


def enable_quote_risk(path):
    application = use_treasury(app(), path)
    return application.checkbox(key="dated_quote_risk").check().run()


def has_quote_results(application):
    return any("报价资产组合 DV01（USD/bp）" in item.value.columns
               for item in tab(application, "日期化估值").dataframe)


def test_quote_checkbox_is_explicit_and_source_switch_removes_results(treasury_file, monkeypatch):
    import bank_risk.quote_analysis as module

    original = module.analyze_quotes
    calls = []

    def measured(config, quotes):
        calls.append(config["trade_date"])
        return original(config, quotes)

    monkeypatch.setattr(module, "analyze_quotes", measured)
    path = treasury_file()
    application = use_treasury(app(), path)
    assert not application.checkbox(key="dated_quote_risk").value
    assert not calls and not has_quote_results(application)
    application.checkbox(key="dated_quote_risk").check().run()
    assert not application.exception and not tab(application, "日期化估值").error
    assert calls == ["2026-11-13"] and has_quote_results(application)
    application.checkbox(key="dated_quote_risk").uncheck().run()
    assert not has_quote_results(application) and len(calls) == 1
    application.checkbox(key="dated_quote_risk").check().run()
    application.selectbox(key="dated_source").select("config").run()
    assert not has_quote_results(application) and len(calls) == 2
    assert not any(widget.key == "dated_quote_risk" for widget in application.checkbox)
    application.session_state["dated_treasury_path"] = str(path)
    application.selectbox(key="dated_source").select("treasury").run()
    assert not application.checkbox(key="dated_quote_risk").value
    assert len(calls) == 2 and not has_quote_results(application)


def test_quote_risks_jacobian_and_model_comparison_use_real_current_outputs(treasury_file):
    path = treasury_file()
    application = enable_quote_risk(path)
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    expected = analyze_treasury_dated(load_dated_config(DATED_CONFIG_PATH), "2026-11-13", path,
                                      include_quote_risk=True)
    quote = expected["quote_analysis"]
    risks = dataframe_with(dated, "报价资产组合 DV01（USD/bp）")
    assert len(risks) == 11
    np.testing.assert_allclose(risks["报价资产组合 DV01（USD/bp）"], quote["totals"]["quote_dv01"])
    residuals = dataframe_with(dated, "报价剩余节点 DV01（USD/bp）")
    assert set(residuals["报价头寸来源"]) == {"报价风险优化", "既有零息风险优化"}
    zero = residuals[(residuals["报价头寸来源"] == "既有零息风险优化") &
                     (residuals["报价残余方案"] == "关键期限风险对冲")]
    matrix = np.array([item["quote_dv01"] for item in quote["unit_hedge_positions"]]).T
    mapped = quote["totals"]["quote_dv01"] + matrix @ expected["hedging"]["methods"]["key_rate"]["weights"]
    np.testing.assert_allclose(zero["报价剩余节点 DV01（USD/bp）"], mapped)
    figures = [json.loads(chart.proto.spec) for chart in dated.get("plotly_chart")]
    heatmap = next(trace for figure in figures for trace in figure["data"] if trace["type"] == "heatmap")
    assert np.shape(heatmap["z"]) == (12, 11)
    np.testing.assert_allclose(heatmap["z"], quote["zero_jacobian"])
    assert heatmap["y"][0] == "1日（推导）"
    assert any("∂zero小数 / ∂par小数" in item.value for item in dated.caption)
    diagnostics = dataframe_with(dated, "报价诊断步长（bp）")
    assert sorted(diagnostics["报价诊断步长（bp）"].unique()) == [.1, .5, 1.]
    assert len(diagnostics) == 9 and diagnostics["报价诊断通过"].all()
    model = dataframe_with(dated, "模型资产价值差（USD）")
    assert model["模型锚点利差（bp）"].tolist() == [-25., 25.]
    np.testing.assert_allclose(model["模型资产价值差（USD）"],
                               [case["asset_value_difference"] for case in quote["model_sensitivity"]["cases"]])
    assert len(dataframe_with(dated, "模型重优化工具")) == 6
    assert len(dataframe_with(dated, "模型重优化报价期限（年）")) == 22
    scenarios = dataframe_with(dated, "报价全量减一阶（USD）")
    assert len(scenarios) == 18
    np.testing.assert_allclose(scenarios["报价毛损益（USD）"] - scenarios["报价一阶毛损益（USD）"],
                               scenarios["报价全量减一阶（USD）"])


def test_failed_quote_diagnostics_warn_without_hiding_actual_results(treasury_file, monkeypatch):
    import bank_risk.quote_analysis as module

    original = module.analyze_quotes

    def failed_diagnostic(config, quotes):
        result = original(config, quotes)
        result["diagnostics_passed"] = False
        result["step_diagnostics"][0]["chain_check"].update(
            passed=False, max_absolute_error=123., max_tolerance_ratio=456.)
        return result

    monkeypatch.setattr(module, "analyze_quotes", failed_diagnostic)
    application = enable_quote_risk(treasury_file())
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert any("报价风险数值诊断未通过" in item.value for item in dated.warning)
    diagnostics = dataframe_with(dated, "报价诊断步长（bp）")
    failed = diagnostics[~diagnostics["报价诊断通过"]]
    assert failed["报价最大绝对误差（USD/bp）"].tolist() == [123.]
    assert failed["报价最大误差/容限"].tolist() == [456.]
    assert has_quote_results(application)


def test_negative_par_stress_is_unavailable_without_fabricated_pnl(treasury_file):
    application = enable_quote_risk(treasury_file([("2026-11-13", 0.)]))
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    warnings = [item.value for item in dated.warning if "不可计算" in item.value]
    assert len(warnings) == 4  # Three stress cases and the small twist would cross zero.
    assert all("负par" in item for item in warnings)
    scenarios = dataframe_with(dated, "报价毛损益（USD）")
    assert set(scenarios["报价情景"]) == {"报价平移 +25bp", "报价平移 +1bp"}
    assert len(scenarios) == 6 and not scenarios.isna().any().any()
    templates = dataframe_with(dated, "报价校准步长（bp）")
    assert (templates["报价平移差分"] == "二阶前向差分").all()


def test_quote_budget_cost_recompute_without_writing_or_changing_other_pages(
    treasury_file, saved_report, research_report
):
    path = treasury_file()
    before_input, before_config, before_report = path.read_bytes(), DATED_CONFIG_PATH.read_bytes(), saved_report["text"]
    application = enable_quote_risk(path)
    annual = dataframe_with(application, "净损益（USD）").copy()
    before = dataframe_with(application, "报价净损益（USD）").copy()
    application.number_input(key="dated_cost_bps").set_value(30.).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    scenarios = dataframe_with(dated, "报价净损益（USD）")
    assert not np.allclose(before["报价净损益（USD）"], scenarios["报价净损益（USD）"])
    costs = dataframe_with(dated, "报价单次成本（USD）")
    for _, row in costs.iterrows():
        expected = row["报价总面值（百万 USD）"] * 1e6 * 30e-4
        assert row["报价单次成本（USD）"] == pytest.approx(expected)
        selected = scenarios[scenarios["报价情景方案"] == row["报价对冲方案"]]
        np.testing.assert_allclose(selected["报价毛损益（USD）"] - selected["报价净损益（USD）"],
                                   expected, atol=1e-8)
    application.number_input(key="dated_gross_limit").set_value(0.).run()
    dated = tab(application, "日期化估值")
    assert not application.exception and not dated.error
    assert np.all(dataframe_with(dated, "报价对冲工具").drop(columns="报价对冲工具").to_numpy() == 0)
    assert np.all(dataframe_with(dated, "报价单次成本（USD）")["报价单次成本（USD）"] == 0)
    model = dataframe_with(dated, "模型重优化工具").drop(columns=["模型重优化工具", "模型重优化锚点（bp）"])
    assert np.all(model.to_numpy() == 0)
    pd.testing.assert_frame_equal(annual, dataframe_with(application, "净损益（USD）"))
    assert path.read_bytes() == before_input and DATED_CONFIG_PATH.read_bytes() == before_config
    assert saved_report["text"] == before_report


def test_quote_calculation_failure_removes_previous_results_and_preserves_other_pages(
    treasury_file, monkeypatch
):
    import bank_risk.quote_analysis as module

    application = enable_quote_risk(treasury_file())
    assert has_quote_results(application)

    def fail(config, quotes):
        raise ValueError("fixture calibration failure")

    monkeypatch.setattr(module, "analyze_quotes", fail)
    application.number_input(key="dated_cost_bps").set_value(3.).run()
    dated = tab(application, "日期化估值")
    assert not application.exception
    assert any("fixture calibration failure" in item.value for item in dated.error)
    assert not has_quote_results(application)
    assert len(dated.metric) == 0
    assert not dated.get("plotly_chart")
    assert len(annual_metrics(application)) == 3
    assert len(dataframe_with(application, "净损益（USD）")) == 12


def test_page_uses_package_version_and_discloses_research_release():
    application = app()
    captions = [item.value for item in application.caption]
    assert sum(f"v{__version__}" in item and "研究展示版" in item for item in captions) == 2
    assert any("演示路径" in item for item in captions)
