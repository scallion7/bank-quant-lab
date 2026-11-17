"""Credit views read isolated durable results without submitting or fitting."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bank_risk import jobs, presentation
from bank_risk.credit import registry
from bank_risk.jobs import JobStore


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "results.sqlite"
    monkeypatch.setattr(presentation, "DATABASE_PATH", path)
    monkeypatch.setattr(jobs, "code_identity", lambda: "credit-ui-fixture")
    return path


def _app():
    return AppTest.from_string(
        "from bank_risk.credit.views import render_credit\nrender_credit()",
        default_timeout=30,
    ).run()


def _payload(store, task):
    """Valid task inputs; rendering fixtures never execute or read these local paths."""
    if task == "credit_temporal":
        return {"config": {}}
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "credit-risk/configs/uci.json").read_text())
    source = str(store.path.parent / "uci_credit.csv")
    if task == "credit_evaluate":
        score_job = store.head("credit_score")
        return {"db_path": str(store.path), "score_job_id": score_job,
                "score_result_hash": store.get(score_job)["result_hash"],
                "labels_path": str(store.path.parent / "labels.csv"),
                "labels_sha256": "e" * 64, "as_of": "2005-11-05", "label_kind": "synthetic"}
    if task in {"credit_audit", "credit_train", "credit_stability"}:
        payload = {"config": config, "data_path": source, "sha256": config["source"]["sha256"]}
        if task == "credit_train":
            payload["artifact_dir"] = str(store.path.parent / "artifacts")
        elif task == "credit_stability":
            from bank_risk.credit.stability import STABILITY_PROTOCOL

            payload["development_protocol"] = copy.deepcopy(STABILITY_PROTOCOL)
        return payload
    model_job = store.head("credit_train")
    return {"data_path": source, "sha256": config["source"]["sha256"],
            "artifact": {"path": str(store.path.parent / "model.pkl"), "sha256": "b" * 64},
            "model_job_id": model_job or 1, "study_id": config["study_id"], "scenario": "base",
            "training_result_hash": store.get(model_job)["result_hash"] if model_job else "c" * 64}


def _complete(store, task, result, run_tag=""):
    job = store.submit(task, _payload(store, task), run_tag=run_tag)
    claim = store.claim("ui-fixture", job_id=job["id"])
    store.complete(job["id"], claim["epoch"], result)
    return job["id"]


def _evaluation():
    return {
        "count": 3, "event_count": 1, "event_rate": 1 / 3, "roc_auc": 1.0,
        "average_precision": 1.0, "ks": 1.0, "brier": 0.03, "log_loss": 0.2,
        "undefined_reasons": {},
        "calibration_bins": [
            {"lower": 0.0, "upper": 0.5, "count": 2, "mean_probability": 0.15,
             "event_rate": 0.0},
            {"lower": 0.5, "upper": 1.0, "count": 1, "mean_probability": 0.8,
             "event_rate": 1.0},
        ],
        "cost_scenarios": [
            {"false_negative_cost_ratio": 5, "threshold": 1 / 6, "tp": 1, "fp": 1,
             "tn": 1, "fn": 0, "cost_per_record": 1 / 3},
        ],
    }


@pytest.fixture
def results():
    identity = {"schema_version": 1, "study_id": "credit-ui-study", "evidence_kind": "real_static"}
    model = {"parameters": {}, "tune_brier": 0.08,
             "test_raw": _evaluation(), "test_calibrated": _evaluation(),
             "subgroups": [{"group": "X2", "value": 1, "count": 3, "event_count": 1,
                            "event_rate": 1 / 3, "brier": 0.03, "roc_auc": 1.0,
                            "average_precision": 1.0}]}
    return {
        "credit_audit": {
            **identity, "rows": 30, "source": {"source": "uci", "sha256": "a" * 64},
            "config_sha256": "d" * 64,
            "event_count": 6, "event_rate": 0.2, "currency": "NTD",
            "quality": {"conflicting_target_feature_groups": 1},
            "field_mapping": {"X1": "LIMIT_BAL"}, "limits": ["static only"],
            "splits": {"train": {"rows": 18}, "tune": {"rows": 4},
                       "calibration": {"rows": 3}, "test": {"rows": 5}},
        },
        "credit_train": {
            **identity, "selection": {"family": "logistic", "metric": "tune_brier",
                                       "selection_scores": {"logistic": 0.08},
                                       "calibration": "sigmoid", "test_used": False},
            "source": {"source": "uci", "sha256": "a" * 64}, "config_sha256": "d" * 64,
            "models": {"constant": copy.deepcopy(model), "logistic": copy.deepcopy(model),
                       "hist_gradient": copy.deepcopy(model)},
            "split_summary": {"train": {"count": 18}},
            "comparison": [{"delta_brier": -0.01, "ci95": [-0.02, 0.01]}],
            "interpretation": {"description": "association only"},
            "artifact": {"path": "local-model.pkl", "sha256": "b" * 64},
        },
        "credit_score": {
            **identity, "model_family": "logistic", "row_count": 3,
            "artifact": {"path": "local-model.pkl", "sha256": "b" * 64},
            "predictions": [{"ID": 11, "probability": 0.1}, {"ID": 12, "probability": 0.2},
                            {"ID": 13, "probability": 0.8}],
            "summary": {"mean_probability": 1.1 / 3, "min_probability": 0.1,
                        "max_probability": 0.8},
        },
        "credit_monitor": {
            **identity, "evidence_kind": "synthetic_stress", "scenario": "missing",
            "artifact": {"path": "local-model.pkl", "sha256": "b" * 64},
            "reference_rows": 18, "batch_rows": 3,
            "summary": {"feature_alert_count": 1, "unknown_category_count": 0,
                        "out_of_range_count": 0, "missing_cell_count": 1,
                        "prediction_alert": False},
            "diagnostics": [{"feature": "X1", "kind": "numeric", "missing_rate": 1 / 3,
                             "reference_missing_rate": 0.0, "missing_rate_increase": 1 / 3,
                             "psi": 0.05, "total_variation": None, "unknown_count": 0,
                             "out_of_range_count": 0, "alerts": ["missing_rate"]}],
            "prediction": {"mean": 1.1 / 3, "reference_mean": 0.3, "psi": 0.02},
            "thresholds": {"psi": 0.2}, "limitations": ["not a performance test"],
        },
        "credit_temporal": {
            **identity, "evidence_kind": "synthetic_mechanism", "passed": True,
            "checks": [{"name": "censor_incomplete", "passed": True,
                        "expected": {"label": None}, "actual": {"label": None}}],
            "conventions": {"window": "(t,t+h]"}, "limitations": ["synthetic only"],
        },
    }


def _database_state(store):
    with store.connect() as conn:
        counts = {name: conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                  for name in ("jobs", "attempts", "inputs", "results")}
        heads = [tuple(row) for row in conn.execute("SELECT * FROM section_heads ORDER BY task")]
        schema = [tuple(row) for row in conn.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")]
        lifecycle = {name: [tuple(row) for row in conn.execute(f"SELECT * FROM {name} ORDER BY 1")]
                     for name in ("credit_active_models", "credit_model_history")
                     if any(row[0] == name for row in schema)}
    return store.list_jobs(), counts, heads, schema, lifecycle


def _populated(database, results):
    store = JobStore(database)
    for task, result in results.items():
        _complete(store, task, result)
    return store


def test_missing_database_gives_setup_commands_without_creating_it(database):
    application = _app()
    assert not application.exception
    assert not application.error
    assert not database.exists()
    assert any("credit-audit" in value.value for value in application.code)
    assert any("尚未生成" in value.value for value in application.info)


def test_empty_credit_heads_do_not_show_invented_metrics(database):
    store = JobStore(database)
    before = _database_state(store)
    application = _app()
    assert not application.exception
    assert not application.error
    assert not application.metric
    assert len([item for item in application.info if "还没有成功结果" in item.value]) == 8
    assert any("尚未启用信用模型" in item.value for item in application.info)
    assert _database_state(store) == before


def test_metrics_predictions_and_simulated_monitor_are_identified(database, results):
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert not application.error
    values = {value.label: value.value for value in application.metric}
    assert values["评分记录"] == "3"
    assert values["审查记录"] == "30"
    assert values["样本事件率"] == "20.00%"
    assert values["平均预测概率"] == "36.67%"
    assert values["缺失单元格"] == "1"
    frames = [item.value for item in application.dataframe]
    model_frame = next(frame for frame in frames if "roc_auc" in frame and "概率" in frame)
    assert len(model_frame) == 5  # A constant reference is not redundantly calibrated.
    np.testing.assert_allclose(model_frame["brier"], 0.03)
    predictions = next(frame for frame in frames if "probability" in frame)
    pd.testing.assert_frame_equal(predictions, pd.DataFrame(results["credit_score"]["predictions"]))
    assert len(application.get("plotly_chart")) == 1
    assert any("模拟压力" in value.value for value in application.warning)
    assert any("合成时间机制检查通过" in value.value for value in application.success)
    assert any("真实跨年份 OOT" in value.value for value in application.caption)


def test_refresh_cannot_submit_download_or_change_canonical_state(database, results, monkeypatch):
    store = _populated(database, results)
    before = _database_state(store)

    def forbidden(*args, **kwargs):
        raise AssertionError("credit UI must not submit, download or fit")

    monkeypatch.setattr(JobStore, "submit", forbidden)
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    application = _app()
    application.run()
    assert not application.exception
    assert not application.error
    assert _database_state(store) == before


def test_failed_latest_request_keeps_and_identifies_previous_success(database, results):
    store = _populated(database, results)
    failed = store.submit("credit_train", _payload(store, "credit_train"),
                          run_tag="failed-ui-request")
    claim = store.claim("ui-fixture", job_id=failed["id"])
    store.fail(failed["id"], claim["epoch"], "invalid credit input")
    application = _app()
    assert not application.exception
    assert any(f"#{failed['id']}" in item.value and "failed" in item.value
               and "此前成功任务" in item.value for item in application.warning)
    assert any("roc_auc" in frame.value for frame in application.dataframe)
    assert store.get(failed["id"])["status"] == "failed"


def test_malformed_train_report_does_not_hide_score_or_time_checks(database, results):
    results["credit_train"]["schema_version"] = 99
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert any("无法读取训练候选与冻结评价结果" in value.value for value in application.error)
    assert any(value.label == "评分记录" for value in application.metric)
    assert any("合成时间机制检查通过" in value.value for value in application.success)


def test_different_protocol_and_model_are_not_presented_as_one_study(database, results):
    results["credit_train"]["study_id"] = "different-study"
    results["credit_score"]["artifact"]["sha256"] = "c" * 64
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert not application.error
    assert any("研究名称与上方数据审查不同" in item.value for item in application.warning)
    assert any("模型与上方训练结果不同" in item.value for item in application.warning)
    assert any(value.label == "评分记录" for value in application.metric)


@pytest.mark.parametrize("field,label", [("config_sha256", "协议配置"), ("source", "原始数据")])
def test_reused_study_name_does_not_hide_changed_protocol_or_data(database, results, field, label):
    if field == "source":
        results["credit_train"][field]["sha256"] = "e" * 64
    else:
        results["credit_train"][field] = "e" * 64
    assert results["credit_audit"]["study_id"] == results["credit_train"]["study_id"]
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert not application.error
    assert any(f"{label}与上方数据审查不同" in item.value for item in application.warning)
    assert any("roc_auc" in frame.value for frame in application.dataframe)


@pytest.mark.parametrize("task,field", [
    ("credit_audit", "config_sha256"), ("credit_train", "config_sha256"),
    ("credit_audit", "source"), ("credit_train", "source"),
    ("credit_train", "study_id"),
])
def test_missing_audit_or_training_identity_cannot_imply_consistency(database, results, task, field):
    results[task].pop(field)
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert not application.error
    assert any("不能确认两者属于同一次研究" in item.value for item in application.warning)


def test_new_scoring_batch_is_allowed_to_have_a_different_source(database, results):
    results["credit_score"]["source"] = {"sha256": "e" * 64}
    results["credit_monitor"]["source"] = {"sha256": "f" * 64}
    _populated(database, results)
    application = _app()
    assert not application.exception
    assert not application.error
    assert not any("与上方" in item.value or "不能确认" in item.value for item in application.warning)


def _extended_results(results):
    from test_credit_data import fixture_data

    from bank_risk.credit.data import parse_csv
    from bank_risk.credit.outcomes import evaluate_outcomes
    from bank_risk.credit.stability import run_stability

    results = copy.deepcopy(results)
    scored = results["credit_score"]
    scored.update(kind="credit_score", model_job_id=2,
                  prediction_context={"as_of": "2005-09-30", "horizon_months": 1})
    for row in scored["predictions"]:
        row["groups"] = {"X2": 1, "X3": 2, "X4": 1}
    labels = pd.DataFrame({
        "ID": [11, 12, 13], "observation_date": ["2005-09-30"] * 3,
        "horizon_months": [1] * 3, "Y": [0, 0, 1],
        "label_available_at": ["2005-10-30", "2005-11-10", "2005-10-30"],
    })
    evaluated = evaluate_outcomes(scored, labels, "2005-11-05")
    evaluated.update(evidence_kind="synthetic_delayed_labels", label_kind="synthetic",
                     score_job_id=3, score_result_hash="e" * 64)
    results["credit_evaluate"] = evaluated
    raw, config = fixture_data()
    results["credit_stability"] = run_stability(parse_csv(raw), config, seeds=(1731,))
    results["credit_benchmark"] = {
        "schema_version": 1, "kind": "credit_benchmark", "study_id": "credit-ui-study",
        "evidence_kind": "local_runtime_measurement", "row_count": 3, "repeats": 3,
        "seconds": [0.01, 0.02, 0.03], "median_seconds": 0.02,
        "rows_per_second": 150.0, "process_peak_rss_bytes": 128 * 1024**2,
        "predictions_identical": True, "environment": {"python": "3.11"},
        "platform": "UI test fixture", "limitations": ["single-scale local measurement"],
    }
    return results


def test_new_panels_show_label_coverage_stability_and_runtime_limits(database, results):
    extended = _extended_results(results)
    _populated(database, extended)
    application = _app()
    assert not application.exception
    assert not application.error
    metrics = {value.label: value.value for value in application.metric}
    assert metrics["成熟且已回流"] == "2"
    assert metrics["可评价标签覆盖率"] == "66.67%"
    assert metrics["进程峰值RSS（MiB）"] == "128.0"
    assert any("合成延迟标签" in item.value for item in application.warning)
    assert any("选择偏差" in item.value for item in application.warning)
    assert any("先固定队列再关联标签" in item.value for item in application.caption)
    assert any("不是独立实验置信区间" in item.value for item in application.caption)
    assert any("不构成容量或吞吐保证" in item.value for item in application.caption)
    summary = next(item.value for item in application.dataframe if "defined_count" in item.value)
    assert summary["runs"].eq(1).all()
    assert summary["sample_std"].isna().all()


def test_no_mature_labels_render_coverage_without_inventing_metrics(database, results):
    extended = _extended_results(results)
    evaluation = extended["credit_evaluate"]
    evaluation["metrics"] = None
    evaluation["coverage"].update(eligible_rows=0, eligible_fraction=0, complete=False)
    evaluation["undefined_reasons"] = {"metrics": "no mature labels available"}
    for group in evaluation["subgroups"]:
        group.update(eligible_count=0, label_coverage=0, metrics=None,
                     undefined_reasons={"metrics": "no mature labels"})
    _populated(database, extended)
    application = _app()
    assert not application.exception
    assert not application.error
    assert any("没有可评价的成熟标签" in item.value for item in application.info)
    assert next(item.value for item in application.metric if item.label == "可评价标签覆盖率") == "0.00%"


def test_activation_and_candidates_remain_distinct_and_refresh_is_strictly_readonly(
    database, results, monkeypatch,
):
    results["credit_train"]["kind"] = "credit_train"
    store = _populated(database, results)
    active_job = store.head("credit_train")
    monkeypatch.setattr(registry, "load_bundle", lambda *args: {
        "study_id": "credit-ui-study", "config_sha256": "d" * 64, "selected_family": "logistic",
    })
    registry.activate_model(store, "credit-ui-study", "behavior_pd", active_job, "fixture activation")
    candidate = _complete(store, "credit_train", results["credit_train"], "another candidate")
    before = _database_state(store)

    def forbidden(*args, **kwargs):
        raise AssertionError("credit UI must only open read-only connections")

    with monkeypatch.context() as read_only:
        read_only.setattr(JobStore, "__init__", forbidden)
        read_only.setattr(JobStore, "connect", forbidden)
        read_only.setattr(JobStore, "submit", forbidden)
        read_only.setattr(registry, "activate_model", forbidden)
        read_only.setattr("bank_risk.credit.model.train_model", forbidden)
        application = _app()
        application.run()
    assert not application.exception
    assert not application.error
    frames = [item.value for item in application.dataframe]
    active = next(frame for frame in frames if "activated_at" in frame)
    assert active["model_job_id"].tolist() == [active_job]
    candidates = next(frame for frame in frames if "active_purposes" in frame)
    assert candidates.loc[candidates.model_job_id == candidate, "status"].item() == "candidate"
    assert candidates.loc[candidates.model_job_id == active_job, "status"].item() == "active"
    assert any("不会自动替换启用模型" in item.value for item in application.caption)
    assert any("reason" in frame for frame in frames)
    assert _database_state(store) == before


def test_malformed_stability_does_not_hide_batch_evaluation(database, results):
    extended = _extended_results(results)
    extended["credit_stability"]["outer_holdout"]["evaluated"] = True
    _populated(database, extended)
    application = _app()
    assert not application.exception
    assert any("无法读取开发部分稳定性研究结果" in item.value for item in application.error)
    assert any(item.label == "成熟且已回流" for item in application.metric)
    assert any(item.label == "进程峰值RSS（MiB）" for item in application.metric)
