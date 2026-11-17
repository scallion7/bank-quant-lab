"""Offline credit delivery through the public CLI from an unrelated directory."""

import csv
import io
import json
import os
import sqlite3
import subprocess
import sys

from test_credit_data import fixture_data


def test_offline_cli_model_activation_delayed_labels_and_runtime_measurement(tmp_path):
    raw, config = fixture_data()
    source, protocol = tmp_path / "credit.csv", tmp_path / "protocol.json"
    artifacts, database = tmp_path / "artifacts", tmp_path / "results.sqlite"
    source.write_bytes(raw)
    protocol.write_text(json.dumps(config))
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1"}

    def cli(*arguments, failure=None):
        process = subprocess.run(
            [sys.executable, "-m", "bank_risk.cli", *map(str, arguments), "--db", str(database)],
            cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=90,
        )
        if failure is not None:
            assert process.returncode == 2, process.stdout + process.stderr
            assert failure in process.stderr
            return None
        assert process.returncode == 0, process.stdout + process.stderr
        return json.loads(process.stdout)

    listing = cli("credit-models", "list")
    assert listing["active"] == listing["candidates"] == []
    assert not database.exists()
    trained = cli("credit-train", "--config", protocol, "--data-path", source,
                  "--artifact-dir", artifacts)
    assert trained["status"] == "succeeded"
    assert len(list(artifacts.glob("*.pkl"))) == 1
    cli("credit-score", "--data-path", source, "--study-id", config["study_id"],
        failure="no successful enabled credit model")
    listing = cli("credit-models", "list", "--study-id", config["study_id"])
    assert listing["active"] == []
    assert listing["candidates"][0]["status"] == "candidate"
    enabled = cli("credit-models", "activate", "--study-id", config["study_id"],
                  "--model-job", trained["id"], "--reason", "offline fixture acceptance",
                  "--expected-generation", "0")
    assert enabled["generation"] == 1 and enabled["changed"]
    score_arguments = ("credit-score", "--data-path", source,
                       "--study-id", config["study_id"], "--as-of", "2024-01-31")
    scored = cli(*score_arguments)
    assert scored["status"] == "succeeded"
    score_result = cli("jobs", "status", "--job-id", scored["id"], "--result")
    assert score_result["model_job_id"] == trained["id"]
    assert score_result["model_selection"] == {
        "mode": "active", "purpose": "behavior_pd", "generation": 1,
    }
    assert score_result["prediction_context"] == {"as_of": "2024-01-31", "horizon_months": 1}
    assert score_result["row_count"] == 160
    assert set(score_result["predictions"][0]["groups"]) == {"X2", "X3", "X4"}
    assert cli(*score_arguments)["id"] == scored["id"]

    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "ID", "observation_date", "horizon_months", "Y", "label_available_at",
        ))
        writer.writeheader()
        for row in csv.DictReader(io.StringIO(raw.decode())):
            writer.writerow({"ID": row["ID"], "observation_date": "2024-01-31",
                             "horizon_months": 1, "Y": row["Y"],
                             "label_available_at": "2024-02-29" if int(row["ID"]) <= 80
                             else "2024-03-05"})
    evaluate_arguments = ("credit-evaluate", "--score-job", scored["id"],
                          "--labels-path", labels, "--label-kind", "synthetic")
    partial = cli(*evaluate_arguments, "--as-of", "2024-03-01")
    partial_result = cli("jobs", "status", "--job-id", partial["id"], "--result")
    assert partial_result["coverage"]["eligible_rows"] == 80
    assert partial_result["coverage"]["eligible_fraction"] == 0.5
    assert not partial_result["coverage"]["complete"]
    complete = cli(*evaluate_arguments, "--as-of", "2024-03-05")
    complete_result = cli("jobs", "status", "--job-id", complete["id"], "--result")
    assert complete_result["coverage"]["eligible_rows"] == 160
    assert complete_result["coverage"]["complete"]
    assert complete_result["evidence_kind"] == "synthetic_delayed_labels"
    assert not complete_result["supports_oot"]
    assert complete_result["score_job_id"] == scored["id"]
    assert complete_result["metrics"]["event_count"] == 80
    assert partial_result["review_policy"]["selected_ids"] == complete_result[
        "review_policy"]["selected_ids"]

    measured = cli("credit-benchmark", "--data-path", source,
                   "--study-id", config["study_id"])
    measurement = cli("jobs", "status", "--job-id", measured["id"], "--result")
    assert measurement["row_count"] == 160
    assert measurement["repeats"] == len(measurement["seconds"]) == 3
    assert measurement["predictions_identical"]
    assert measurement["process_peak_rss_bytes"] > 0
    assert measurement["median_seconds"] > 0
    assert measurement["rows_per_second"] > 0
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 5
        assert conn.execute("SELECT DISTINCT status FROM jobs").fetchall() == [("succeeded",)]
        assert conn.execute("SELECT COUNT(*) FROM credit_model_history").fetchone()[0] == 1
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert list(tmp_path.glob("*.json")) == [protocol]
    assert len(list(artifacts.glob("*.pkl"))) == 1
