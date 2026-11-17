"""Credit tasks use the real durable registry, input identity, and scoring artifacts."""

import copy
import json
from pathlib import Path

import pytest
from test_credit_data import fixture_data

from bank_risk import jobs
from bank_risk.credit import commands
from bank_risk.credit.registry import activate_model, active_model
from bank_risk.jobs import JobStore, execute_task, run_one
from bank_risk.operations import build_payload


@pytest.fixture
def credit_input(tmp_path):
    raw, config = fixture_data()
    source = tmp_path / "input.csv"
    source.write_bytes(raw)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(config))
    payload = build_payload("credit_audit", config_path=protocol, data_path=source)
    return source, protocol, payload


def _publish(store, task, payload, *, run_tag=""):
    result = execute_task(task, payload)
    job = store.submit(task, payload, run_tag=run_tag)
    claim = store.claim("fixture", job_id=job["id"])
    store.complete(job["id"], claim["epoch"], result)
    return store.get(job["id"])


@pytest.fixture
def trained_credit(credit_input, tmp_path, monkeypatch):
    source, protocol, _ = credit_input
    monkeypatch.setattr(commands, "CREDIT_ROOT", tmp_path)
    payload = build_payload("credit_train", config_path=protocol, data_path=source)
    store = JobStore(tmp_path / "results.sqlite")
    job = _publish(store, "credit_train", payload)
    return store, source, protocol, payload, job


@pytest.fixture
def evaluation_input(trained_credit, tmp_path):
    store, source, _, _, trained = trained_credit
    payload = build_payload("credit_score", data_path=source, db_path=store.path,
                            model_job_id=trained["id"], as_of="2024-01-31")
    scored = _publish(store, "credit_score", payload)
    labels = commands.parse_csv(source.read_bytes())[["ID", "Y"]].copy()
    labels["observation_date"] = "2024-01-31"
    labels["horizon_months"] = 1
    labels["label_available_at"] = "2024-02-29"
    path = tmp_path / "labels.csv"
    labels.to_csv(path, index=False)
    return store, source, trained, scored, path


def test_audit_spine_and_idempotence(credit_input, tmp_path):
    source, protocol, payload = credit_input
    store = JobStore(tmp_path / "results.sqlite")
    first = store.submit("credit_audit", payload)
    assert store.submit("credit_audit", payload)["id"] == first["id"]
    done = run_one(store, job_id=first["id"], timeout_seconds=30)
    assert done["status"] == "succeeded", done["error"]
    result = store.read_result(first["id"])
    assert result["source"]["path"] == str(source)
    assert result["rows"] == 160
    assert store.head("credit_audit") == first["id"]


def test_mutated_input_cannot_publish_over_success(credit_input, tmp_path):
    source, _, payload = credit_input
    store = JobStore(tmp_path / "results.sqlite")
    good = store.submit("credit_audit", payload)
    claim = store.claim("fixture", job_id=good["id"])
    store.complete(good["id"], claim["epoch"], execute_task("credit_audit", payload))
    bad = store.submit("credit_audit", payload, run_tag="mutated-input")
    source.write_bytes(source.read_bytes() + b"\n")
    done = run_one(store, job_id=bad["id"], timeout_seconds=30)
    assert done["status"] == "failed"
    assert "changed since submission" in done["error"]
    assert store.head("credit_audit") == good["id"]


def test_nested_credit_source_changes_code_identity(tmp_path, monkeypatch):
    package = tmp_path / "src/bank_risk"
    (package / "credit").mkdir(parents=True)
    module = package / "credit/model.py"
    module.write_text("value = 1\n")
    monkeypatch.setattr(jobs, "__file__", str(package / "jobs.py"))
    before = jobs.code_identity()
    module.write_text("value = 2\n")
    assert jobs.code_identity() != before


def test_scoring_requires_successful_training_reference(credit_input, tmp_path):
    source, _, _ = credit_input
    with pytest.raises(ValueError, match="train a credit model"):
        build_payload("credit_score", data_path=source, db_path=tmp_path / "missing.sqlite")
    store = JobStore(tmp_path / "empty.sqlite")
    with pytest.raises(ValueError, match="no successful"):
        build_payload("credit_score", data_path=source, db_path=store.path)


def test_train_score_monitor_task_chain(credit_input, tmp_path, monkeypatch):
    source, protocol, _ = credit_input
    monkeypatch.setattr(commands, "CREDIT_ROOT", tmp_path)
    payload = build_payload("credit_train", config_path=protocol, data_path=source)
    result = execute_task("credit_train", payload)
    assert Path(result["artifact"]["path"]).exists()
    store = JobStore(tmp_path / "results.sqlite")
    job = store.submit("credit_train", payload)
    claim = store.claim("fixture", job_id=job["id"])
    store.complete(job["id"], claim["epoch"], result)
    score_payload = build_payload("credit_score", data_path=source, db_path=store.path,
                                  model_job_id=job["id"])
    scored = execute_task("credit_score", score_payload)
    assert scored["row_count"] == 160
    assert scored["model_job_id"] == job["id"]
    assert scored["artifact"] == result["artifact"]
    assert "Y" not in scored["predictions"][0]
    monitored = execute_task("credit_monitor", score_payload)
    assert monitored["kind"] == "credit_monitor"
    pressure = copy.deepcopy(score_payload)
    pressure["scenario"] = "category"
    assert execute_task("credit_monitor", pressure)["evidence_kind"] == "synthetic_stress"
    artifact = Path(result["artifact"]["path"])
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA"):
        execute_task("credit_score", score_payload)


def test_temporal_task_is_explicitly_synthetic():
    payload = build_payload("credit_temporal")
    result = execute_task("credit_temporal", payload)
    assert result["evidence_kind"] == "synthetic_mechanism"
    with pytest.raises(ValueError):
        build_payload("credit_temporal", data_path=Path("unused.csv"))


def test_new_training_remains_candidate_and_queued_scoring_keeps_bound_model(trained_credit):
    store, source, _, training_payload, first = trained_credit
    study = training_payload["config"]["study_id"]
    activate_model(store, study, "behavior_pd", first["id"], "initial fixture activation")
    bound = build_payload("credit_score", data_path=source, db_path=store.path, study_id=study,
                          as_of="2024-01-31")
    queued = store.submit("credit_score", bound)
    second_payload = copy.deepcopy(training_payload)
    second_payload["config"]["seed"] += 1
    second = _publish(store, "credit_train", second_payload)
    assert store.head("credit_train") == second["id"]
    unchanged = build_payload("credit_score", data_path=source, db_path=store.path, study_id=study)
    assert unchanged["model_job_id"] == first["id"]
    activate_model(store, study, "behavior_pd", second["id"], "candidate reviewed")
    assert active_model(store.path, study, "behavior_pd")["model_job_id"] == second["id"]
    now = build_payload("credit_score", data_path=source, db_path=store.path, study_id=study)
    assert now["model_job_id"] == second["id"]
    done = run_one(store, job_id=queued["id"], timeout_seconds=30)
    assert done["status"] == "succeeded", done["error"]
    result = store.read_result(queued["id"])
    assert result["model_job_id"] == first["id"]
    assert result["model_selection"]["generation"] == 1
    assert result["training_result_hash"] == first["result_hash"]
    assert result["predictions"] == execute_task("credit_score", bound)["predictions"]


def test_explicit_model_rejects_wrong_study_and_does_not_activate(trained_credit):
    store, source, _, _, trained = trained_credit
    with pytest.raises(ValueError, match="model study differs"):
        build_payload("credit_score", data_path=source, db_path=store.path,
                      model_job_id=trained["id"], study_id="different_study")
    with pytest.raises(ValueError, match="enabled"):
        build_payload("credit_score", data_path=source, db_path=store.path,
                      study_id="synthetic_test")


@pytest.mark.parametrize("label_kind", ["observed", "synthetic"])
def test_evaluation_binds_references_without_duplicating_predictions(evaluation_input, label_kind):
    store, _, trained, scored, path = evaluation_input
    payload = build_payload("credit_evaluate", db_path=store.path,
                            score_job_id=scored["id"], labels_path=path,
                            as_of="2024-02-29", label_kind=label_kind)
    assert set(payload) == {"db_path", "score_job_id", "score_result_hash", "labels_path",
                            "labels_sha256", "as_of", "label_kind"}
    assert payload["score_result_hash"] == scored["result_hash"]
    assert "predictions" not in json.dumps(payload)
    job = _publish(store, "credit_evaluate", payload)
    result = store.read_result(job["id"])
    assert result["score_job_id"] == scored["id"]
    assert result["model_job_id"] == trained["id"]
    assert result["coverage"]["complete"]
    assert result["coverage"]["eligible_rows"] == 160
    assert result["evidence_kind"] == "synthetic_delayed_labels"
    assert result["label_kind"] == label_kind
    assert result["supports_oot"] is False
    assert store.submit("credit_evaluate", payload)["id"] == job["id"]


def test_signed_unknown_groups_survive_score_to_evaluation_without_relaxing_validation(
    evaluation_input, tmp_path,
):
    from bank_risk.credit.outcomes import evaluate_outcomes, parse_labels

    store, source, trained, _, labels_path = evaluation_input
    batch = commands.parse_csv(source.read_bytes())
    unknown = {"X2": -1, "X3": -2, "X4": -3}
    for row, (feature, code) in enumerate(unknown.items()):
        batch.loc[row, feature] = code
    path = tmp_path / "signed_categories.csv"
    batch.to_csv(path, index=False)
    score_payload = build_payload("credit_score", data_path=path, db_path=store.path,
                                  model_job_id=trained["id"], as_of="2024-01-31")
    score_job = _publish(store, "credit_score", score_payload)
    scored = store.read_result(score_job["id"])
    for row, (feature, code) in enumerate(unknown.items()):
        assert scored["predictions"][row]["groups"][feature] == code
    payload = build_payload("credit_evaluate", db_path=store.path,
                            score_job_id=score_job["id"], labels_path=labels_path,
                            as_of="2024-02-29", label_kind="synthetic")
    evaluated = store.read_result(_publish(store, "credit_evaluate", payload)["id"])
    assert evaluated["coverage"]["eligible_rows"] == 160
    for feature, code in unknown.items():
        subgroup = next(row for row in evaluated["subgroups"]
                        if row["group"] == feature and row["value"] == code)
        assert subgroup["scored_count"] == subgroup["eligible_count"] == 1
        assert subgroup["metrics"]["count"] == 1
    json.dumps(evaluated, allow_nan=False)

    labels = parse_labels(labels_path.read_bytes())
    for value in (-0.1, 1.1, float("nan"), float("inf")):
        invalid_score = copy.deepcopy(scored)
        invalid_score["predictions"][0]["probability"] = value
        with pytest.raises(ValueError, match="score probabilities"):
            evaluate_outcomes(invalid_score, labels, "2024-02-29")
    missing_path = tmp_path / "missing_category.csv"
    for feature in unknown:
        missing = batch.copy()
        missing[feature] = missing[feature].astype(float)
        missing.loc[0, feature] = float("nan")
        missing.to_csv(missing_path, index=False)
        invalid_payload = build_payload("credit_score", data_path=missing_path, db_path=store.path,
                                        model_job_id=trained["id"], as_of="2024-01-31")
        with pytest.raises(ValueError, match="categorical credit features must not be missing"):
            execute_task("credit_score", invalid_payload)
        invalid_score = copy.deepcopy(scored)
        invalid_score["predictions"][0]["groups"][feature] = None
        with pytest.raises(ValueError, match=feature):
            evaluate_outcomes(invalid_score, labels, "2024-02-29")


@pytest.mark.parametrize("mutation,match", [
    ("labels", "labels changed since submission"),
    ("reference", "result identity changed"),
    ("result_body", "result SHA256 mismatch"),
])
def test_evaluation_rejects_changed_label_or_score_identity(evaluation_input, mutation, match):
    store, _, _, scored, path = evaluation_input
    payload = build_payload("credit_evaluate", db_path=store.path,
                            score_job_id=scored["id"], labels_path=path, as_of="2024-02-29")
    if mutation == "labels":
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "reference":
        payload["score_result_hash"] = "0" * 64
    else:
        with store.transaction() as conn:
            conn.execute("UPDATE results SET body=body || ' ' WHERE hash=?", (scored["result_hash"],))
    with pytest.raises(ValueError, match=match):
        execute_task("credit_evaluate", payload)


def test_old_score_without_observation_date_cannot_be_evaluated(trained_credit, tmp_path):
    store, source, _, _, trained = trained_credit
    payload = build_payload("credit_score", data_path=source, db_path=store.path,
                            model_job_id=trained["id"])
    scored = _publish(store, "credit_score", payload)
    with pytest.raises(ValueError, match="no observation date"):
        build_payload("credit_evaluate", db_path=store.path, score_job_id=scored["id"],
                      labels_path=tmp_path / "not-read.csv", as_of="2024-02-29")


def test_stability_is_registered_with_frozen_development_protocol(credit_input, tmp_path):
    source, protocol, _ = credit_input
    payload = build_payload("credit_stability", config_path=protocol, data_path=source)
    assert "credit_stability" in jobs.TASKS
    store = JobStore(tmp_path / "results.sqlite")
    assert store.submit("credit_stability", payload)["status"] == "queued"
    changed = copy.deepcopy(payload)
    changed["development_protocol"]["default_seeds"] = [1]
    with pytest.raises(ValueError, match="development stability protocol"):
        store.submit("credit_stability", changed)


def test_mutating_prepared_stability_input_cannot_change_declared_protocol(credit_input, monkeypatch):
    from bank_risk.credit import stability

    declared = copy.deepcopy(stability.STABILITY_PROTOCOL)
    monkeypatch.setattr(stability, "STABILITY_PROTOCOL", copy.deepcopy(declared))
    source, protocol, _ = credit_input
    payload = build_payload("credit_stability", config_path=protocol, data_path=source)
    payload["development_protocol"]["default_seeds"][0] = 999
    assert stability.STABILITY_PROTOCOL == declared
    with pytest.raises(ValueError, match="development stability protocol"):
        commands.validate_payload("credit_stability", payload)


def test_benchmark_dispatch_records_actual_input_size_and_scoring_consistency(trained_credit):
    store, source, _, _, trained = trained_credit
    payload = build_payload("credit_benchmark", data_path=source, db_path=store.path,
                            model_job_id=trained["id"])
    assert "credit_benchmark" in jobs.TASKS
    job = _publish(store, "credit_benchmark", payload)
    result = store.read_result(job["id"])
    assert result["row_count"] == 160
    assert result["model_job_id"] == trained["id"]
    assert result["predictions_identical"]
    assert len(result["seconds"]) == 3
    assert all(value > 0 for value in result["seconds"])
    assert result["process_peak_rss_bytes"] > 0
    assert "predictions" not in result


@pytest.mark.parametrize("task,options,match", [
    ("credit_stability", {"model_job_id": 1}, "audit/training"),
    ("credit_stability", {"scenario": "missing"}, "audit/training"),
    ("credit_stability", {"as_of": "2024-01-31"}, "as-of applies"),
    ("credit_benchmark", {"as_of": "2024-01-31"}, "as-of applies"),
    ("credit_benchmark", {"labels_path": Path("unused.csv")}, "score-job, labels-path"),
    ("credit_temporal", {"study_id": "synthetic_test"}, "study-id and purpose"),
    ("credit_train", {"label_kind": "synthetic"}, "score-job, labels-path"),
    ("credit_audit", {"artifact_dir": Path("unused")}, "artifact-dir applies"),
])
def test_new_task_options_cannot_be_silently_ignored(task, options, match, credit_input):
    source, protocol, _ = credit_input
    with pytest.raises(ValueError, match=match):
        build_payload(task, config_path=protocol, data_path=source, **options)
