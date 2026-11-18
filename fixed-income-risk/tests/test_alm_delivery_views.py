"""Saved ALM delivery results, imports and comparisons remain read-only."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bank_risk import presentation
from bank_risk.alm import analyze_alm
from bank_risk.alm_calibration import analyze_behavior_validation
from bank_risk.jobs import JobStore

ROOT = Path(__file__).parents[2]


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "results.sqlite"
    monkeypatch.setattr(presentation, "DATABASE_PATH", path)
    return JobStore(path)


@pytest.fixture(scope="module")
def book_result():
    return analyze_alm(json.loads((ROOT / "asset-liability/configs/book.json").read_text()))


def saved(store, task, result, tag):
    # View fixtures exercise persisted task types independently of executor setup.
    job = store.submit("alm", {"config": {"view_fixture": tag}}, run_tag=tag)
    claim = store.claim("view-fixture", job_id=job["id"])
    store.complete(job["id"], claim["epoch"], result)
    if task != "alm":
        with store.transaction() as connection:
            connection.execute("UPDATE jobs SET task=? WHERE id=?", (task, job["id"]))
            connection.execute("DELETE FROM section_heads WHERE job_id=?", (job["id"],))
            connection.execute("INSERT OR REPLACE INTO section_heads(task,job_id) VALUES(?,?)", (task, job["id"]))
    return job["id"]


def snapshot(store):
    with store.connect() as connection:
        return {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]
                for table in ("jobs", "attempts", "inputs", "results", "section_heads")}


def readonly(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("saved-result views must not compute, submit, complete or fetch")

    for target in ("bank_risk.alm.analyze_alm", "bank_risk.alm_calibration.analyze_behavior_validation",
                   "bank_risk.alm_study.run_alm_study", "bank_risk.alm_benchmark.run_alm_benchmark",
                   "bank_risk.alm_fr007.analyze_fr007", "bank_risk.alm_quote_risk.analyze_quote_risk",
                   "bank_risk.jobs.JobStore.submit",
                   "bank_risk.jobs.JobStore.complete", "urllib.request.urlopen"):
        monkeypatch.setattr(target, forbidden)


def app():
    return AppTest.from_string("from bank_risk.presentation import render_extension\nrender_extension('alm')").run(timeout=30)


def frame(application, key):
    return next(item.value for item in application.dataframe if key in item.value.columns)


def test_imported_and_legacy_books_compare_without_cross_currency_or_date_pnl(store, book_result, monkeypatch):
    legacy = copy.deepcopy(book_result)
    legacy.pop("schema_version")
    first = saved(store, "alm", legacy, "legacy")
    imported = copy.deepcopy(book_result)
    imported.update(book_name="Imported view fixture", currency="CNY", as_of="2026-11-17",
                    import_audit={"rows": 4, "reconciled": True})
    second = saved(store, "alm_import", imported, "import")
    before = snapshot(store)
    readonly(monkeypatch)
    application = app()
    assert not application.exception and not application.error
    assert application.selectbox(key="alm_result_job").value == second
    application.multiselect(key="alm_compare_jobs").set_value([first, second]).run()
    table = frame(application, "job_id")
    assert table["currency"].tolist() == ["USD", "CNY"]
    assert table["as_of"].tolist() == [book_result["as_of"], "2026-11-17"]
    assert "eve_difference_to_first" not in table
    assert "runoff_nii_difference_to_first" not in table
    assert any("不解释为期间损益" in item.value for item in application.caption)
    application.selectbox(key="alm_result_job").set_value(first).run()
    assert not application.exception and not application.error
    assert any(metric.label == "经济价值 EVE（USD）" for metric in application.metric)
    assert before == snapshot(store)


def test_matching_books_show_only_cross_sectional_differences(store, book_result):
    first = saved(store, "alm", book_result, "first")
    changed = copy.deepcopy(book_result)
    changed["base"]["eve"] += 100
    second = saved(store, "alm_import", changed, "second")
    application = app()
    application.multiselect(key="alm_compare_jobs").set_value([first, second]).run()
    assert not application.exception and not application.error
    table = frame(application, "eve_difference_to_first")
    assert table["eve_difference_to_first"].tolist() == [0, 100]


def test_behavior_result_is_accessible_without_an_ordinary_book(store, monkeypatch):
    config = json.loads((ROOT / "asset-liability/configs/behavior_validation.json").read_text())
    result = analyze_behavior_validation(config)
    saved(store, "alm_behavior_validation", result, "behavior")
    before = snapshot(store)
    readonly(monkeypatch)
    application = app()
    application.selectbox(key="alm_research_task").set_value("alm_behavior_validation").run()
    assert not application.exception and not application.error
    assert any("合成观测验收" in item.value for item in application.caption)
    fits = frame(application, "beta_identified")
    assert fits["product"].tolist() == [p["product"] for p in result["products"]]
    application.selectbox(key="alm_behavior_product").set_value(result["products"][1]["product"]).run()
    pd.testing.assert_frame_equal(frame(application, "forecast_origin"),
                                  pd.DataFrame(result["products"][1]["predictions"]), check_like=True)
    assert before == snapshot(store)


RESEARCH_FIXTURES = {
    "alm_study": {
        "schema_version": 1, "case_count": 12, "selected_joint_eve_weight": .5,
        "development_dates": ["2025-01-02"], "evaluation_dates": ["2026-01-05"],
        "aggregate": [{"split": "evaluation", "method": "selected_joint", "scenario_group": "basis",
                       "mean_case_eve_rms": 120., "mean_case_nii_rms": 25.}],
        "evaluation_tradeoff_cases": [{"as_of": "2026-01-05", "method": "parallel", "scenario_group": "basis"}],
    },
    "alm_fr007": {
        "schema_version": 1, "currency": "CNY", "input_label": "Synthetic contract for view verification",
        "base": {"npv": 100., "signed_accrued": 2., "cashflows": [
            {"payment_date": "2027-01-05", "fixed_amount": 20., "floating_amount": 19., "resets": []}]},
        "reference": {"passed": True, "npv_error": 1e-8},
        "quote_risk": {"terms": ["1Y", "2Y"], "quote_dv01": [2., 3.], "half_step_quote_dv01": [2., 3.]},
    },
    "alm_benchmark": {
        "schema_version": 1, "cases": [{"term_contracts": 20, "nmd_cohorts": 2,
                                        "base_cashflow_count": 300, "renewal_event_count": 50,
                                        "analysis": {"median_seconds": 1.2}, "serialization": {"median_seconds": .02},
                                        "memory": {"peak_rss_bytes": 100*1024**2}, "output_bytes": 50000,
                                        "repeat_outputs_identical": True}],
    },
}


@pytest.mark.parametrize("task,column", [("alm_study", "mean_case_eve_rms"),
                                         ("alm_fr007", "quote_dv01"),
                                         ("alm_benchmark", "peak_rss_mib")])
def test_research_summaries_render_only_saved_results(store, monkeypatch, task, column):
    saved(store, task, RESEARCH_FIXTURES[task], task)
    before = snapshot(store)
    readonly(monkeypatch)
    application = app()
    application.selectbox(key="alm_research_task").set_value(task).run()
    assert not application.exception and not application.error
    assert not frame(application, column).empty
    assert any(item.label == "完整已存结果与审计口径" for item in application.expander)
    assert before == snapshot(store)


def test_missing_research_shows_explicit_commands_without_creating_store(tmp_path, monkeypatch):
    path = tmp_path / "does-not-exist.sqlite"
    monkeypatch.setattr(presentation, "DATABASE_PATH", path)
    readonly(monkeypatch)
    application = app()
    for task, command in (("alm_study", "alm-study"), ("alm_behavior_validation", "alm-behavior-validation"),
                           ("alm_fr007", "alm-fr007"), ("alm_benchmark", "alm-benchmark")):
        application.selectbox(key="alm_research_task").set_value(task).run()
        assert not application.exception and not application.error
        assert any(f"bank-risk {command}" in item.value for item in application.code)
    assert not path.exists()


def test_invalid_research_version_is_a_local_read_error(store):
    saved(store, "alm_study", {"schema_version": 999}, "future-version")
    application = app()
    assert not application.exception
    assert any("unsupported ALM research" in item.value for item in application.error)


@pytest.mark.parametrize("collision", [False, True])
def test_quote_matrix_switches_measure_and_direction_without_recomputing(store, monkeypatch, collision):
    rows = [{"quote_tenor": term, "scope": scope, "group": group, "product": product,
             "up_eve": amount, "up_operating_nii": amount + 2, "down_operating_nii": -amount,
             "stable_eve": True, "stable_operating_nii": True}
            for term, amount in (("2Y", 3.), ("10Y", 10.))
            for scope, group, product in (("product", "贷款", "A"), ("whole_book", "账簿", "含互换整本"))]
    if collision:
        for row in rows:
            if row["scope"] == "product":
                row.update(group="账簿", product="含互换整本")
    result = {"schema_version": 1, "as_of": "2026-11-16", "risk": rows,
              "checks": {"curves_valued": 9, "max_attribution_error_cny": 1e-10,
                         "max_swap_ql_npv_error_cny": 1e-8, "unstable_cells": 0}}
    saved(store, "alm_quote_risk", result, "quotes")
    before = snapshot(store)
    readonly(monkeypatch)
    application = app()
    application.selectbox(key="alm_research_task").set_value("alm_quote_risk").run()
    assert not application.exception and not application.error
    assert frame(application, "报价期限")["报价期限"].tolist() == ["2Y", "10Y"]
    assert frame(application, "报价期限")["1. 账簿 · 含互换整本" if collision else "贷款 · A"].tolist() == [3., 10.]
    application.selectbox(key="alm_quote_measure").set_value("12 个月经营 NII").run()
    application.selectbox(key="alm_quote_shock").set_value("下移 1bp 变化（元）").run()
    assert not application.exception and not application.error
    assert frame(application, "报价期限")["2. 账簿 · 含互换整本" if collision else "账簿 · 含互换整本"].tolist() == [-3., -10.]
    assert before == snapshot(store)
