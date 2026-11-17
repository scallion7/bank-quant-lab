"""CLI/Streamlit integration with real calculations and isolated canonical stores."""

import base64
import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bank_risk import presentation
from bank_risk.alm import analyze_alm
from bank_risk.jobs import JobStore
from bank_risk.lifecycle import analyze_lifecycle

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"
FROZEN_JSON = ROOT / "reports/analysis.json"


def test_failed_auction_validation_is_an_error_not_a_success_banner():
    application = AppTest.from_string(
        "from bank_risk.presentation import _auctions\n"
        "_auctions({'passed': False, 'records': []})"
    ).run()
    assert not application.exception
    assert len(application.error) == 1
    assert not application.success
CONFIGS = {
    "lifecycle": ROOT / "configs/lifecycle.json",
    "alm": ROOT.parent / "asset-liability/configs/book.json",
}


@pytest.fixture(autouse=True)
def isolated_presentation(tmp_path, monkeypatch):
    """Never read the operational DB or permit UI writes to the frozen report."""
    path = tmp_path / "results.sqlite"
    monkeypatch.setattr(presentation, "DATABASE_PATH", path)
    frozen = hashlib.sha256(FROZEN_JSON.read_bytes()).hexdigest()
    original_write, original_replace = Path.write_text, os.replace

    def write_text(target, *args, **kwargs):
        if target.resolve() == FROZEN_JSON:
            raise AssertionError("extension views must not write the frozen JSON")
        return original_write(target, *args, **kwargs)

    def replace(source, target, *args, **kwargs):
        if Path(target).resolve() == FROZEN_JSON:
            raise AssertionError("extension views must not replace the frozen JSON")
        return original_replace(source, target, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise AssertionError("extension views must not download data")

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    yield path
    assert hashlib.sha256(FROZEN_JSON.read_bytes()).hexdigest() == frozen


def _complete(store, task, config, result):
    job = store.submit(task, {"config": config})
    claim = store.claim("ui-fixture", job_id=job["id"])
    assert claim is not None
    store.complete(job["id"], claim["epoch"], result)
    return job["id"]


@pytest.fixture
def populated_store(isolated_presentation):
    store = JobStore(isolated_presentation)
    results, identifiers = {}, {}
    for task, calculator in (("lifecycle", analyze_lifecycle), ("alm", analyze_alm)):
        config = json.loads(CONFIGS[task].read_text())
        results[task] = calculator(config)
        identifiers[task] = _complete(store, task, config, results[task])
        results[task] = store.read_result(identifiers[task])
    return store, results, identifiers


def _app():
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def _tab(application, label):
    return next(tab for tab in application.tabs if tab.label == label)


def _frame(container, column):
    frames = [item.value for item in container.dataframe if column in item.value.columns]
    assert len(frames) == 1
    return frames[0]


def _plot_values(value):
    if isinstance(value, dict) and "bdata" in value:
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
    return np.asarray(value)


def _database_state(store):
    with store.connect() as conn:
        counts = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("jobs", "attempts", "inputs", "results")}
        heads = [tuple(row) for row in conn.execute("SELECT * FROM section_heads ORDER BY task")]
    return store.list_jobs(), counts, heads


def test_tabs_show_ledger_and_alm_metrics_tables_and_charts_from_same_results(
    populated_store, tmp_path, monkeypatch
):
    store, results, _ = populated_store
    monkeypatch.chdir(tmp_path)
    application = _app()
    assert not application.exception
    assert not application.error
    assert [tab.label for tab in application.tabs] == [
        "组合概览", "压力与对冲", "来源与口径", "保留历史研究", "日期化估值",
        "实券复核", "跨日账簿", "资产负债管理", "任务与性能", "信用风险",
    ]
    lifecycle = _tab(application, "跨日账簿")
    expected = results["lifecycle"]
    metrics = {item.label: item.value for item in lifecycle.metric}
    assert metrics["持有期模型损益（USD）"] == f"{expected['summary']['total_pnl']:,.2f}"
    assert metrics["最大现金恒等残差（USD）"] == (
        f"{expected['summary']['max_cash_identity_residual']:.2e}"
    )
    ledger = _frame(lifecycle, "wealth_change")
    expected_frame = pd.DataFrame(expected["ledger"])
    pd.testing.assert_frame_equal(ledger, expected_frame[ledger.columns])
    pd.testing.assert_frame_equal(_frame(lifecycle, "traded_units"), pd.DataFrame(expected["trades"]))
    chart = json.loads(lifecycle.get("plotly_chart")[0].proto.spec)
    for trace, field in zip(chart["data"], ("wealth", "cash", "positions_value"), strict=True):
        assert list(_plot_values(trace["x"])) == list(expected_frame["date"])
        np.testing.assert_allclose(_plot_values(trace["y"]), expected_frame[field], rtol=1e-14)

    alm = _tab(application, "资产负债管理")
    expected = results["alm"]
    metrics = {item.label: item.value for item in alm.metric}
    for key, label in (("asset_pv", "资产 PV"), ("liability_pv", "负债 PV"),
                       ("eve", "经济价值 EVE"), ("nii_12m", "12个月 NII")):
        assert metrics[f"{label}（USD）"] == f"{expected['base'][key]:,.2f}"
    stress = pd.DataFrame(expected["scenarios"])
    pd.testing.assert_frame_equal(_frame(alm, "eve"),
                                  stress[["name", "eve", "nii_12m", "delta_eve", "delta_nii"]])
    gaps = [item.value for item in alm.dataframe if "bucket" in item.value.columns]
    pd.testing.assert_frame_equal(gaps[0], pd.DataFrame(expected["repricing_gap"]))
    pd.testing.assert_frame_equal(gaps[1], pd.DataFrame(expected["maturity_gap"]))
    contributions = next(item.value for item in alm.dataframe
                         if "delta_eve" in item.value.columns and "eve" not in item.value.columns)
    pd.testing.assert_frame_equal(contributions, pd.DataFrame(expected["scenarios"][0]["contributions"]))
    chart = json.loads(alm.get("plotly_chart")[0].proto.spec)
    for trace, field in zip(chart["data"], ("delta_eve", "delta_nii"), strict=True):
        assert list(_plot_values(trace["x"])) == list(stress["name"])
        np.testing.assert_allclose(_plot_values(trace["y"]), stress[field], rtol=1e-14)
    monitor = _frame(_tab(application, "任务与性能"), "epoch")
    assert set(monitor["status"]) == {"succeeded"}
    assert len(monitor) == len(store.list_jobs()) == 2


def test_refresh_and_live_settings_never_submit_or_recompute_extension_results(
    populated_store, monkeypatch
):
    store, results, ids = populated_store
    before = _database_state(store)

    def forbidden(*args, **kwargs):
        raise AssertionError("a read-only view must not submit or recompute jobs")

    monkeypatch.setattr(JobStore, "submit", forbidden)
    monkeypatch.setattr("bank_risk.lifecycle.analyze_lifecycle", forbidden)
    monkeypatch.setattr("bank_risk.alm.analyze_alm", forbidden)
    monkeypatch.setattr("bank_risk.dated_benchmark.run_dated_benchmark", forbidden)
    application = _app()
    first = _frame(_tab(application, "跨日账簿"), "wealth_change").copy()
    application.run()
    application.number_input(key="gross_limit").set_value(0).run()
    assert not application.exception
    assert not application.error
    assert _database_state(store) == before
    pd.testing.assert_frame_equal(first, _frame(_tab(application, "跨日账簿"), "wealth_change"))
    assert store.read_result(ids["lifecycle"]) == results["lifecycle"]
    assert store.read_result(ids["alm"]) == results["alm"]


def test_failed_latest_request_is_explicit_while_previous_success_remains(populated_store):
    store, results, _ = populated_store
    job = store.submit("alm", {"config": {"invalid": True}}, run_tag="failed-ui-request")
    claim = store.claim("ui-fixture", job_id=job["id"])
    store.fail(job["id"], claim["epoch"], "invalid config")
    application = _app()
    assert not application.exception
    alm = _tab(application, "资产负债管理")
    assert any(f"#{job['id']}" in item.value and "failed" in item.value
               and "此前成功任务" in item.value for item in alm.warning)
    metrics = {item.label: item.value for item in alm.metric}
    assert metrics["经济价值 EVE（USD）"] == f"{results['alm']['base']['eve']:,.2f}"
    monitor = _frame(_tab(application, "任务与性能"), "epoch")
    assert monitor.loc[monitor["id"] == job["id"], "status"].item() == "failed"


def test_queued_request_without_result_is_only_monitored(isolated_presentation):
    store = JobStore(isolated_presentation)
    config = json.loads(CONFIGS["alm"].read_text())
    job = store.submit("alm", {"config": config})
    application = _app()
    assert not application.exception
    alm = _tab(application, "资产负债管理")
    assert not alm.metric
    assert any("还没有成功结果" in item.value for item in alm.info)
    assert store.get(job["id"])["status"] == "queued"
    assert store.health()["result_count"] == 0


def test_failed_request_warning_is_not_hidden_by_other_task_history(
    populated_store, monkeypatch
):
    store, _, _ = populated_store
    monkeypatch.setattr("bank_risk.jobs.code_identity", lambda: "ui-history-fixture")
    failed = store.submit("alm", {"config": {"invalid": True}}, run_tag="failed-before-traffic")
    claim = store.claim("ui-fixture", job_id=failed["id"])
    store.fail(failed["id"], claim["epoch"], "invalid config")
    for index in range(101):
        store.submit("dated_analysis", {"config": {"queued_fixture": index}})
    application = _app()
    assert not application.exception
    alm = _tab(application, "资产负债管理")
    assert any(f"#{failed['id']}" in item.value and "failed" in item.value
               and "此前成功任务" in item.value for item in alm.warning)


def test_missing_database_is_not_created_by_view(isolated_presentation):
    application = _app()
    assert not application.exception
    assert not application.error
    for label in ("实券复核", "跨日账簿", "资产负债管理", "任务与性能"):
        assert any("尚未生成增强版结果" in message.value for message in _tab(application, label).info)
    assert not isolated_presentation.exists()


@pytest.mark.parametrize("kind", ["corrupt", "unsupported-schema"])
def test_bad_database_errors_are_contained_to_extension_tabs(isolated_presentation, kind):
    if kind == "corrupt":
        isolated_presentation.write_bytes(b"this is not a sqlite database")
    else:
        store = JobStore(isolated_presentation)
        with store.connect() as conn:
            conn.execute("UPDATE metadata SET value='999' WHERE key='schema_version'")
    application = _app()
    assert not application.exception
    for label in ("实券复核", "跨日账簿", "资产负债管理", "任务与性能"):
        assert any("无法读取本模块结果" in message.value for message in _tab(application, label).error)
    assert not _tab(application, "组合概览").error
    assert not _tab(application, "日期化估值").error


def test_dated_performance_ui_projects_saved_schema_without_running_benchmark(
    populated_store, monkeypatch
):
    store, _, _ = populated_store
    config = json.loads((ROOT / "configs/dated_benchmark.json").read_text())
    config.update(portfolio_sizes=[2], scenario_count=2, repetitions=1, warmups=0)
    # Display-only fixture with the real output schema; these are not measurements.
    result = {
        "benchmark_id": "presentation-schema-fixture", "engine_version": "test",
        "settings": config, "settings_sha256": "0" * 64,
        "environment": {"source": "fixture-only"},
        "methodology": {"scope": "schema fixture, not a measured performance result"},
        "cases": [{
            "portfolio_size": 2, "scenario_count": 2, "unique_contract_schedules": 2,
            "unique_payment_dates": 12, "included_cashflows": 20, "compiled_array_bytes": 2048,
            "returned_scenario_array_bytes": 256, "portfolio_sha256": "1" * 64,
            "scenario_rates_sha256": "2" * 64, "quote_calibrations_per_risk_call": 25,
            "execution_orders": [], "timings": {}, "errors": {}, "memory": {},
            "speedups": {
                "scalar_scenarios_over_compiled_end_to_end": 2.25,
                "scalar_scenarios_over_prepared": 4.0,
                "scalar_quote_risk_over_compiled_end_to_end": 1.5,
                "scalar_quote_risk_over_prepared": 1.75,
            },
            "tolerance_passed": True,
        }],
        "all_tolerances_passed": True,
    }
    _complete(store, "dated_benchmark", config, result)

    def forbidden(*args, **kwargs):
        raise AssertionError("benchmark UI must read the stored result")

    monkeypatch.setattr("bank_risk.dated_benchmark.run_dated_benchmark", forbidden)
    application = _app()
    assert not application.exception
    operations = _tab(application, "任务与性能")
    assert any("等价性门槛通过" in item.value for item in operations.success)
    frame = _frame(operations, "编译数组字节")
    assert frame["债券数量"].tolist() == [2]
    assert frame["情景数量"].tolist() == [2]
    assert frame["编译数组字节"].tolist() == [2048]
    for key, value in result["cases"][0]["speedups"].items():
        assert frame[key].item() == value


def _cli(*args, check=True):
    completed = subprocess.run(
        [sys.executable, "-m", "bank_risk.cli", *map(str, args)], cwd=ROOT,
        text=True, capture_output=True, timeout=60,
    )
    if check:
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
    return completed


@pytest.mark.parametrize("task", ["lifecycle", "alm"])
def test_real_synchronous_cli_result_and_idempotent_reuse(task, isolated_presentation):
    first = _cli(task, "--config", CONFIGS[task], "--db", isolated_presentation)
    summary = json.loads(first.stdout)
    assert summary["status"] == "succeeded"
    second = json.loads(_cli(task, "--config", CONFIGS[task], "--db", isolated_presentation).stdout)
    assert second == summary
    status = json.loads(_cli("jobs", "status", "--db", isolated_presentation,
                             "--job-id", summary["id"]).stdout)
    assert len(status["attempts"]) == 1
    assert status["attempts"][0]["outcome"] == "succeeded"
    result = json.loads(_cli("jobs", "status", "--db", isolated_presentation,
                             "--job-id", summary["id"], "--result").stdout)
    config = json.loads(CONFIGS[task].read_text())
    expected = (analyze_lifecycle if task == "lifecycle" else analyze_alm)(config)
    assert result == expected
    health = json.loads(_cli("jobs", "health", "--db", isolated_presentation).stdout)
    assert health["integrity_check"] == "ok"
    assert health["job_counts"] == {"succeeded": 1}
    assert health["result_count"] == 1


def test_real_submit_worker_status_cli_and_no_arbitrary_task(isolated_presentation):
    summary = json.loads(_cli("jobs", "submit", "--task", "alm", "--config", CONFIGS["alm"],
                              "--db", isolated_presentation, "--idempotency-key", "integration").stdout)
    assert summary["status"] == "queued"
    again = json.loads(_cli("jobs", "submit", "--task", "alm", "--config", CONFIGS["alm"],
                            "--db", isolated_presentation, "--idempotency-key", "integration").stdout)
    assert again["id"] == summary["id"]
    worker = _cli("jobs", "worker", "--db", isolated_presentation, "--drain", "--timeout", 30)
    reports = [json.loads(line) for line in worker.stdout.splitlines() if line.strip()]
    assert len(reports) == 1
    assert reports[0]["id"] == summary["id"]
    assert reports[0]["status"] == "succeeded"
    assert _cli("jobs", "worker", "--db", isolated_presentation, "--drain").stdout == ""
    status = json.loads(_cli("jobs", "status", "--db", isolated_presentation).stdout)
    assert len(status) == 1
    assert status[0]["status"] == "succeeded"
    rejected = _cli("jobs", "submit", "--task", "shell", "--db", isolated_presentation, check=False)
    assert rejected.returncode == 2
    assert "invalid choice" in rejected.stderr
    conflict = _cli("jobs", "submit", "--task", "alm", "--config", CONFIGS["alm"],
                    "--db", isolated_presentation, "--idempotency-key", "integration",
                    "--run-tag", "changed", check=False)
    assert conflict.returncode == 2
    assert "different inputs or code" in conflict.stderr
    assert len(JobStore(isolated_presentation).list_jobs()) == 1


@pytest.mark.parametrize("task", ["lifecycle", "alm"])
def test_unknown_config_fields_create_explicit_failed_job_without_result(
    isolated_presentation, tmp_path, task
):
    config = copy.deepcopy(json.loads(CONFIGS[task].read_text()))
    config["unknown_field"] = "must not be silently ignored"
    path = tmp_path / "invalid-config.json"
    path.write_text(json.dumps(config))
    completed = _cli(task, "--config", path, "--db", isolated_presentation, check=False)
    assert completed.returncode == 2
    summary = json.loads(completed.stdout)
    assert summary["status"] == "failed"
    assert summary["result_hash"] is None
    store = JobStore(isolated_presentation)
    job = store.get(summary["id"])
    assert len(job["attempts"]) == 1
    assert job["attempts"][0]["outcome"] == "failed"
    assert store.health()["result_count"] == 0
    assert store.head(task) is None
    result = _cli("jobs", "status", "--db", isolated_presentation,
                  "--job-id", summary["id"], "--result", check=False)
    assert result.returncode == 2
    assert "no successful result" in result.stderr


def test_cli_rejects_missing_result_id_and_bad_database(isolated_presentation, tmp_path):
    missing = _cli("jobs", "status", "--db", isolated_presentation, "--result", check=False)
    assert missing.returncode == 2
    assert "requires --job-id" in missing.stderr
    bad = tmp_path / "corrupt.sqlite"
    bad.write_bytes(b"not sqlite")
    completed = _cli("jobs", "health", "--db", bad, check=False)
    assert completed.returncode == 2
    assert "not a database" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_database_fixture_has_real_sqlite_integrity(populated_store):
    store, _, _ = populated_store
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT count(*) FROM results").fetchone()[0] == 2
