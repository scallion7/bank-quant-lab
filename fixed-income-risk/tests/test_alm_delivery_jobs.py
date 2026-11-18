"""Offline persistent CLI integration for ALM delivery tasks and retained inputs."""

import copy
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_alm_inputs import contract_csv, import_book
from test_alm_market import _body, _bundle, _put_body, _raw

from bank_risk import alm_commands
from bank_risk.alm_calibration import COLUMNS, synthetic_observations
from bank_risk.alm_commands import prepare_payload
from bank_risk.alm_inputs import FIXING_ENDPOINT, InputStore, read_bound_input
from bank_risk.jobs import JobStore, execute_task, validate_payload

CONFIG_DIR = Path(__file__).parents[2] / "asset-liability/configs"


def _config(name):
    return json.loads((CONFIG_DIR / name).read_text())


@pytest.fixture
def cli(tmp_path):
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import sys\n"
        "def offline(event,args):\n"
        "    if event=='socket.connect':\n"
        "        raise RuntimeError('network forbidden in ALM delivery acceptance')\n"
        "sys.addaudithook(offline)\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(guard) + os.pathsep + environment.get("PYTHONPATH", "")

    def run(*arguments):
        return subprocess.run([sys.executable, "-m", "bank_risk.cli", *map(str, arguments)],
                              cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=180)

    return run


@pytest.fixture
def market_store(tmp_path):
    path = tmp_path / "inputs.sqlite"
    binding = InputStore(path).put(_raw(_bundle()), "cfets")
    return path, binding


def _small_config(task):
    if task == "alm_study":
        config = _config("study.json")
        config.update(development_dates=["2026-11-11"], evaluation_dates=["2026-11-16"],
                      history_changes=1, structures=config["structures"][:1], betas=[.1],
                      joint_weights=[0., 1.], market_data={"path": "inputs.sqlite"})
        return config
    if task == "alm_benchmark":
        return {**_config("benchmark.json"), "portfolio_sizes": [1], "warmups": 0,
                "repetitions": 1, "scenario_count": 1}
    if task == "alm_behavior_validation":
        config = _config("behavior_validation.json")
        config["source"]["products"] = config["source"]["products"][:1]
        return config
    if task == "alm_fr007":
        config = _config("fr007_contract.json")
        config.pop("market_data")
        config.pop("calibration")
        config.update(curve={"tenors": [1 / 365, 10.], "rates": [.02, .02]},
                      fixing_source="Synthetic explicit fixing for offline acceptance",
                      input_label="Synthetic curve and fixing, real contract-rule implementation")
        return config
    return import_book()


@pytest.mark.parametrize("task", ["alm_study", "alm_benchmark", "alm_behavior_validation", "alm_fr007", "alm_import"])
def test_new_tasks_use_real_offline_cli_and_reuse_completed_job(task, tmp_path, cli, market_store):
    config = _small_config(task)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    db = tmp_path / "results.sqlite"
    arguments = [task.replace("_", "-"), "--config", config_path, "--db", db]
    if task == "alm_import":
        source = tmp_path / "contracts.csv"
        source.write_bytes(contract_csv())
        arguments += ["--data-path", source, "--asset-control", 1000, "--liability-control", 800]
    first = cli(*arguments)
    assert first.returncode == 0, first.stderr
    summary = json.loads(first.stdout)
    assert summary["status"] == "succeeded"
    assert summary["task"] == task
    again = cli(*arguments)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout) == summary
    store = JobStore(db)
    result = store.read_result(summary["id"])
    with store.connect() as conn:
        assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1
    assert result["schema_version"] in (1, 2)
    if task == "alm_study":
        assert result["case_count"] == 2
    elif task == "alm_benchmark":
        assert result["cases"][0]["memory"]["peak_rss_bytes"] > 0
    elif task == "alm_behavior_validation":
        assert result["synthetic"] is True
    elif task == "alm_fr007":
        assert result["reference"]["passed"] is True
    else:
        assert result["import_audit"]["row_count"] == 2


def test_prepare_binds_selected_historical_revision_and_rejects_bad_identity(tmp_path, market_store):
    path, old = market_store
    changed = _bundle()
    body = _body(changed, "fr007")
    body["records"][-1]["configPrice"][0] = "2.10"
    _put_body(changed, "fr007", body)
    latest = InputStore(path).put(_raw(changed), "cfets")
    config_path = tmp_path / "study.json"
    config_path.write_text(json.dumps(_small_config("alm_study")))
    current = prepare_payload("alm_study", config_path=config_path)
    historical = prepare_payload("alm_study", config_path=config_path, input_sha=old["sha256"])
    assert current["market_input"] == latest
    assert historical["market_input"] == old
    assert current["config"] == historical["config"]
    assert read_bound_input(historical["market_input"]) == _raw(_bundle())
    with pytest.raises(ValueError, match="not found"):
        prepare_payload("alm_study", config_path=config_path, input_sha="0" * 64)


@pytest.mark.parametrize("defect", ["missing_binding", "extra_field", "bad_sha", "empty_path"])
def test_new_task_market_payload_is_strict(defect, tmp_path, market_store):
    config_path = tmp_path / "study.json"
    config_path.write_text(json.dumps(_small_config("alm_study")))
    payload = prepare_payload("alm_study", config_path=config_path)
    if defect == "missing_binding":
        payload.pop("market_input")
    elif defect == "extra_field":
        payload["fetch_if_absent"] = True
    elif defect == "bad_sha":
        payload["market_input"]["sha256"] = "z" * 64
    else:
        payload["market_input"]["data_path"] = ""
    with pytest.raises(ValueError):
        validate_payload("alm_study", payload)


def test_provided_observations_retained_once_and_survive_source_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(alm_commands, "DEFAULT_STORE", tmp_path / "inputs.sqlite")
    config = _small_config("alm_behavior_validation")
    observations = synthetic_observations(config["source"])
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(observations)
    raw = output.getvalue().encode()
    source = tmp_path / "observations.csv"
    source.write_bytes(raw)
    config["source"] = {"kind": "provided_csv", "description": "Synthetic acceptance fixture supplied through CSV"}
    config_path = tmp_path / "behavior.json"
    config_path.write_text(json.dumps(config))
    payload = prepare_payload("alm_behavior_validation", config_path=config_path, data_path=source)
    assert prepare_payload("alm_behavior_validation", config_path=config_path, data_path=source) == payload
    source.write_bytes(b"source later replaced")
    assert read_bound_input(payload["observation_input"], kind="behavior_csv") == raw
    result = execute_task("alm_behavior_validation", payload)
    assert result["observations"] == len(observations)
    assert len(InputStore(tmp_path / "inputs.sqlite").inventory()) == 1


def test_official_fixing_binding_rejects_conflicting_declared_value(tmp_path, monkeypatch):
    path = tmp_path / "inputs.sqlite"
    monkeypatch.setattr(alm_commands, "DEFAULT_STORE", path)
    config = _small_config("alm_fr007")
    url = FIXING_ENDPOINT + "?lang=CN&startDate=2026-11-16&endDate=2026-11-16"
    raw = json.dumps({"url": url, "fetched_at": "2026-11-18T01:00:00+00:00",
                      "response_text": json.dumps({"head": {"rep_code": "200"},
                                                   "data": {"startDateCN": "2026-11-16", "endDateCN": "2026-11-16"},
                                                   "records": [{"lfiProducDate": "2026-11-16",
                                                                "frValueMap": {"date": "2026-11-16",
                                                                               "FR007": "1.42"}}]})}).encode()
    InputStore(path).put(raw, "fr007_fixings")
    config["fixing_source"] = url
    config["fixings"]["2026-11-16"] = .01
    config_path = tmp_path / "fr007.json"
    config_path.write_text(json.dumps(config))
    payload = prepare_payload("alm_fr007", config_path=config_path)
    assert "fixing_input" in payload
    with pytest.raises(ValueError, match="conflicts"):
        execute_task("alm_fr007", payload)


def test_replay_and_compare_read_canonical_results_without_copying_reports(tmp_path, cli):
    config_path = tmp_path / "import.json"
    config_path.write_text(json.dumps(import_book()))
    source = tmp_path / "contracts.csv"
    source.write_bytes(contract_csv())
    db = tmp_path / "results.sqlite"
    created = cli("alm-import", "--config", config_path, "--data-path", source, "--db", db,
                  "--asset-control", 1000, "--liability-control", 800)
    assert created.returncode == 0, created.stderr
    original_id = json.loads(created.stdout)["id"]
    source.unlink()
    replayed = cli("alm-replay", "--job-id", original_id, "--db", db, "--run-tag", "acceptance-replay")
    assert replayed.returncode == 0, replayed.stderr
    new_id = json.loads(replayed.stdout)["id"]
    assert new_id != original_id
    store = JobStore(db)
    assert store.read_result(original_id) == store.read_result(new_id)
    compared = cli("alm-compare", "--db", db, "--job-ids", original_id, new_id)
    assert compared.returncode == 0, compared.stderr
    result = json.loads(compared.stdout)
    assert result["same_date_currency_behavior"] is True
    assert result["rows"][1]["eve_difference_to_first"] == 0
    with store.connect() as conn:
        assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM results").fetchone()[0] == 1
    assert not list(tmp_path.glob("*report*.json"))


def test_import_payload_replay_uses_parsed_contracts_after_source_changes(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(import_book()))
    source = tmp_path / "contracts.csv"
    source.write_bytes(contract_csv())
    payload = prepare_payload("alm_import", config_path=config_path, data_path=source,
                              controls={"asset": 1000, "liability": 800})
    before = copy.deepcopy(payload)
    source.write_bytes(b"broken replacement")
    result = execute_task("alm_import", payload)
    assert payload == before
    assert result["import_audit"]["original_principal"]["asset"] == 1000


def test_quote_risk_cli_freezes_all_inputs_and_replays_offline(tmp_path, cli, market_store):
    path, binding = market_store
    quote = _config("quote_risk.json")
    book, swap = _config(quote["book_path"]), _config(quote["swap_path"])
    book["contracts"][1]["historical_fixings"]["2026-08-16"] = .031
    book["market_data"]["path"] = swap["market_data"]["path"] = path.name
    raw_fixing = {"url": swap["fixing_source"], "fetched_at": "2026-11-16T12:00:00+00:00",
                  "response_text": json.dumps({"head": {"rep_code": "200"},
                                               "data": {"startDateCN": book["as_of"], "endDateCN": book["as_of"]},
                                               "records": [{"lfiProducDate": book["as_of"],
                                                            "frValueMap": {"date": book["as_of"], "FR007": "1.42"}}]})}
    fixing = InputStore(path).put(json.dumps(raw_fixing).encode(), "fr007_fixings")
    for name, cfg in ((quote["book_path"], book), (quote["swap_path"], swap), ("protocol.json", quote)):
        (tmp_path / name).write_text(json.dumps(cfg))
    config = tmp_path / "protocol.json"
    payload = prepare_payload("alm_quote_risk", config_path=config, input_sha=binding["sha256"])
    assert payload["market_input"] == binding and payload["fixing_input"] == fixing
    bad = copy.deepcopy(payload)
    bad["config"]["swap"]["fixings"][book["as_of"]] = .5
    with pytest.raises(ValueError, match="conflicts"):
        execute_task("alm_quote_risk", bad)
    db = tmp_path / "results.sqlite"
    run = cli("alm-quote-risk", "--config", config, "--db", db)
    assert run.returncode == 0, run.stderr
    job = json.loads(run.stdout)
    result = JobStore(db).read_result(job["id"])
    assert result["checks"]["curves_valued"] == 45
    assert result["provenance"]["fixing_raw_sha256"] == fixing["sha256"]
    (tmp_path / quote["book_path"]).unlink()
    replay = cli("alm-replay", "--job-id", job["id"], "--db", db)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout) == job
    assert len(JobStore(db).list_jobs()) == 1


def test_four_management_tasks_use_offline_cli_and_bound_inputs(tmp_path, cli, market_store):
    path, _ = market_store
    protocol = _config("quote_risk.json")
    book, swap = _config(protocol["book_path"]), _config(protocol["swap_path"])
    book["contracts"][1]["historical_fixings"]["2026-08-16"] = .031
    book["market_data"]["path"] = swap["market_data"]["path"] = path.name
    raw = {"url": swap["fixing_source"], "fetched_at": "2026-11-17T00:00:00+00:00",
           "response_text": json.dumps({"head": {"rep_code": "200"},
               "data": {"startDateCN": book["as_of"], "endDateCN": book["as_of"]},
               "records": [{"lfiProducDate": book["as_of"], "frValueMap": {"date": book["as_of"], "FR007": "1.42"}}]})}
    fixing = InputStore(path).put(json.dumps(raw).encode(), "fr007_fixings")
    for name, config in [(protocol["book_path"], book), (protocol["swap_path"], swap), ("quote_risk.json", protocol),
                         *((n, _config(n)) for n in ("deposit_controls.json", "income_limit.json", "rollforward.json"))]:
        (tmp_path / name).write_text(json.dumps(config))
    db = tmp_path / "results.sqlite"
    for task, config, extra in (("alm-attribution", "quote_risk.json", []),
                                ("alm-deposit-controls", "deposit_controls.json", []),
                                ("alm-income-limit", "income_limit.json", ["--max-nii-loss", "0", "--gross-budget-cny", "0"]),
                                ("alm-rollforward", "rollforward.json", [])):
        out = cli(task, "--config", tmp_path/config, "--db", db, *extra)
        assert out.returncode == 0, out.stderr
        job = json.loads(out.stdout)
        result = JobStore(db).read_result(job["id"])
        assert job["status"] == "succeeded" and result["task"] == task.replace("-", "_")
        if task == "alm-rollforward":
            assert result["controls_passed"]
        else:
            assert result["provenance"]["fixing_raw_sha256"] == fixing["sha256"]
        if task == "alm-income-limit":
            assert not result["feasible"] and result["minimum_nii_loss"] > 0
            assert all(m["gross_notional_cny"] == 0 for m in result["strategies"])
        replay = cli("alm-replay", "--job-id", job["id"], "--db", db)
        assert replay.returncode == 0 and json.loads(replay.stdout) == job
