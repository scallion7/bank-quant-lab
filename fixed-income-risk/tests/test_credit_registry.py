"""Explicit activation, scope isolation and atomic lifecycle history."""

import json
import platform
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import sklearn
from test_credit_data import fixture_data

from bank_risk.credit.artifacts import save_bundle
from bank_risk.credit.registry import activate_model, active_model, list_models
from bank_risk.jobs import JobStore


@pytest.fixture
def registry(tmp_path):
    store = JobStore(tmp_path / "results.sqlite")
    source = tmp_path / "input.csv"
    raw, config = fixture_data()
    source.write_bytes(raw)

    def candidate(study="registry_test", *, status="succeeded", artifact_study=None):
        local_config = json.loads(json.dumps(config))
        local_config["study_id"] = study
        payload = {"config": local_config, "data_path": str(source),
                   "sha256": local_config["source"]["sha256"],
                   "artifact_dir": str(tmp_path / "artifacts")}
        job = store.submit("credit_train", payload, run_tag=str(len(store.list_jobs())))
        claim = store.claim("registry-test", job_id=job["id"])
        if status == "failed":
            store.fail(job["id"], claim["epoch"], "training failure")
            return job["id"], None
        bundle = {"schema_version": 1, "study_id": artifact_study or study,
                  "config_sha256": "protocol-test", "feature_names": [],
                  "selected_family": "logistic", "pipeline": None, "calibrator": None,
                  "reference_profile": {}, "config": local_config,
                  "environment": {"python": platform.python_version(),
                                  "sklearn": sklearn.__version__, "numpy": np.__version__}}
        artifact = save_bundle(bundle, tmp_path / "artifacts")
        store.complete(job["id"], claim["epoch"], {
            "schema_version": 1, "kind": "credit_train", "study_id": study,
            "config_sha256": "protocol-test", "selection": {"family": "logistic"},
            "evidence_kind": "synthetic_fixture", "artifact": artifact,
        })
        return job["id"], artifact

    return store, candidate


def test_read_missing_database_does_not_create_files(tmp_path):
    path = tmp_path / "not-created" / "results.sqlite"
    assert active_model(path, "study", "behavior_pd") is None
    assert list_models(path) == {"schema_version": 1, "active": [], "history": [], "candidates": []}
    assert not path.parent.exists()


def test_training_is_only_candidate_and_read_creates_no_registry_tables(registry):
    store, candidate = registry
    model_id, _ = candidate()
    assert active_model(store.path, "registry_test", "behavior_pd") is None
    listing = list_models(store.path)
    assert listing["candidates"][0]["model_job_id"] == model_id
    assert listing["candidates"][0]["status"] == "candidate"
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'credit_%'").fetchall() == []


def test_activation_never_follows_newer_training_and_same_model_is_idempotent(registry):
    store, candidate = registry
    first, _ = candidate()
    enabled = activate_model(store, "registry_test", "behavior_pd", first, "validated baseline",
                             expected_generation=0)
    second, _ = candidate()
    assert store.head("credit_train") == second
    assert active_model(store.path, "registry_test", "behavior_pd")["model_job_id"] == first
    repeated = activate_model(store, "registry_test", "behavior_pd", first, "repeat request",
                              expected_generation=1)
    assert enabled["changed"] and not repeated["changed"]
    assert repeated["generation"] == enabled["generation"] == 1
    assert len(list_models(store.path)["history"]) == 1


def test_switch_and_rollback_preserve_history_and_scope(registry):
    store, candidate = registry
    first, _ = candidate()
    second, _ = candidate()
    third, _ = candidate()
    activate_model(store, "registry_test", "behavior_pd", first, "first baseline")
    activate_model(store, "registry_test", "behavior_pd", second, "new validation evidence",
                   expected_generation=1)
    with pytest.raises(ValueError, match="never active"):
        activate_model(store, "registry_test", "behavior_pd", third, "invalid rollback",
                       action="rollback", expected_generation=2)
    with pytest.raises(ValueError, match="never active"):
        activate_model(store, "registry_test", "review", first, "another purpose",
                       action="rollback")
    back = activate_model(store, "registry_test", "behavior_pd", first, "restore baseline",
                          action="rollback", expected_generation=2)
    assert back["generation"] == 3
    listing = list_models(store.path, "registry_test", "behavior_pd")
    assert [row["action"] for row in listing["history"]] == ["rollback", "activate", "activate"]
    assert listing["history"][0]["previous_model_job_id"] == second
    states = {row["model_job_id"]: row["status"] for row in listing["candidates"]}
    assert states == {first: "active", second: "retired", third: "candidate"}


def test_stale_generation_rejects_change_and_noop(registry):
    store, candidate = registry
    first, _ = candidate()
    second, _ = candidate()
    activate_model(store, "registry_test", "behavior_pd", first, "baseline")
    for target in (first, second):
        with pytest.raises(ValueError, match="generation changed"):
            activate_model(store, "registry_test", "behavior_pd", target, "stale view",
                           expected_generation=0)
    listing = list_models(store.path)
    assert len(listing["history"]) == 1
    assert listing["active"][0]["model_job_id"] == first


def test_invalid_training_study_and_artifact_do_not_replace_active(registry):
    store, candidate = registry
    first, _ = candidate()
    activate_model(store, "registry_test", "behavior_pd", first, "baseline")
    failed, _ = candidate(status="failed")
    with pytest.raises(ValueError, match="successful credit training"):
        activate_model(store, "registry_test", "behavior_pd", failed, "failed candidate")
    other, _ = candidate("another_study")
    with pytest.raises(ValueError, match="training study_id"):
        activate_model(store, "registry_test", "behavior_pd", other, "wrong study")
    mismatch, _ = candidate(artifact_study="another_study")
    with pytest.raises(ValueError, match="artifact study_id"):
        activate_model(store, "registry_test", "behavior_pd", mismatch, "wrong artifact")
    broken, artifact = candidate("broken_study")
    Path(artifact["path"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA"):
        activate_model(store, "broken_study", "behavior_pd", broken, "damaged candidate")
    assert active_model(store.path, "registry_test", "behavior_pd")["model_job_id"] == first
    assert len(list_models(store.path)["history"]) == 1


def test_failed_history_insert_rolls_back_active_change(registry):
    store, candidate = registry
    first, _ = candidate()
    second, _ = candidate()
    activate_model(store, "registry_test", "behavior_pd", first, "baseline")
    with store.connect() as conn:
        conn.execute("""CREATE TRIGGER reject_registry_event BEFORE INSERT ON credit_model_history
            BEGIN SELECT RAISE(ABORT, 'simulated event write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="simulated event write failure"):
        activate_model(store, "registry_test", "behavior_pd", second, "replacement")
    listing = list_models(store.path)
    assert listing["active"][0]["model_job_id"] == first
    assert listing["active"][0]["generation"] == 1
    assert len(listing["history"]) == 1


@pytest.mark.parametrize("field,value", [
    ("study_id", ""), ("purpose", " "), ("reason", ""),
    ("model_job_id", True), ("model_job_id", 0), ("expected_generation", True),
    ("expected_generation", -1), ("action", "retire"),
])
def test_activation_rejects_invalid_requests_without_writes(registry, field, value):
    store, candidate = registry
    model_id, _ = candidate()
    arguments = {"study_id": "registry_test", "purpose": "behavior_pd", "model_job_id": model_id,
                 "reason": "operator review"}
    arguments[field] = value
    with pytest.raises(ValueError):
        activate_model(store, **arguments)
    assert list_models(store.path)["active"] == []


def test_list_filters_studies_and_purposes(registry):
    store, candidate = registry
    first, _ = candidate()
    other, _ = candidate("another_study")
    activate_model(store, "registry_test", "behavior_pd", first, "baseline")
    activate_model(store, "registry_test", "review", first, "review baseline")
    activate_model(store, "another_study", "behavior_pd", other, "other study")
    listing = list_models(store.path, "registry_test", "review")
    assert len(listing["active"]) == len(listing["history"]) == len(listing["candidates"]) == 1
    assert listing["candidates"][0]["active_purposes"] == ["review"]
