"""ALM raw-input identity and offline CLI tests using synthetic endpoint fixtures."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_alm_market import _bundle, _config, _raw

from bank_risk import alm_market, cli, jobs
from bank_risk.alm import analyze_alm
from bank_risk.alm_market import load_cny_market
from bank_risk.jobs import JobStore, digest, execute_task, validate_payload
from bank_risk.operations import build_payload


@pytest.fixture
def market_files(tmp_path):
    project = tmp_path / "independent_project"
    config_path = project / "configs" / "book.json"
    source = project / "data" / "raw" / "cny_market.json"
    config_path.parent.mkdir(parents=True)
    source.parent.mkdir(parents=True)
    config = _config()
    config["market_data"]["path"] = "../data/raw/cny_market.json"
    # Extend beyond the next annual reset to exercise an explicit future path.
    config["contracts"][0]["maturity_date"] = "2028-11-10"
    source.write_bytes(_raw(_bundle()))
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, source, config


@pytest.fixture
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("ALM analysis must never fetch missing market inputs")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr(alm_market, "fetch_cny_market", forbidden)


@pytest.fixture
def offline_cli(tmp_path):
    # Audit hook is inherited by spawned worker interpreters via PYTHONPATH.
    guard = tmp_path / "network_guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import sys\n"
        "def deny_network(event, args):\n"
        "    if event == 'socket.connect':\n"
        "        raise RuntimeError('network forbidden by offline ALM test')\n"
        "sys.addaudithook(deny_network)\n", encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(guard) + os.pathsep + environment.get("PYTHONPATH", "")

    def run(*arguments):
        return subprocess.run([sys.executable, "-m", "bank_risk.cli", *map(str, arguments)],
                              cwd=tmp_path, env=environment, capture_output=True,
                              text=True, timeout=45)

    return run


def test_raw_path_is_relative_to_config_and_identity_is_content_based(
    market_files, tmp_path, monkeypatch, no_network
):
    config_path, source, config = market_files
    monkeypatch.chdir(tmp_path)
    payload = build_payload("alm", config_path=config_path)
    assert payload == {"config": config, "market_input": {
        "data_path": str(source.resolve()), "sha256": digest(source.read_bytes())}}
    validate_payload("alm", payload)
    store = JobStore(tmp_path / "results.sqlite")
    first = store.submit("alm", payload)
    assert store.submit("alm", build_payload("alm", config_path=config_path))["id"] == first["id"]
    source.write_bytes(source.read_bytes() + b"\n")
    changed = build_payload("alm", config_path=config_path)
    assert changed["config"] == payload["config"]
    assert changed["market_input"]["sha256"] != payload["market_input"]["sha256"]
    assert store.submit("alm", changed)["id"] != first["id"]


@pytest.mark.parametrize("defect", ["missing_binding", "unrequested_binding", "bad_hash",
                                    "empty_path", "extra_binding_field", "extra_payload_field"])
def test_market_config_and_payload_binding_are_one_strict_schema(market_files, defect):
    config_path, _, _ = market_files
    payload = build_payload("alm", config_path=config_path)
    if defect == "missing_binding":
        del payload["market_input"]
    elif defect == "unrequested_binding":
        del payload["config"]["market_data"]
    elif defect == "bad_hash":
        payload["market_input"]["sha256"] = "z" * 64
    elif defect == "empty_path":
        payload["market_input"]["data_path"] = ""
    elif defect == "extra_binding_field":
        payload["market_input"]["download_if_missing"] = True
    else:
        payload["implicit_fetch"] = True
    with pytest.raises(ValueError):
        validate_payload("alm", payload)


def test_changed_raw_rejected_before_parsing_or_calculating(market_files, monkeypatch, no_network):
    config_path, source, _ = market_files
    payload = build_payload("alm", config_path=config_path)
    source.write_bytes(source.read_bytes() + b"\n")

    def forbidden(*args, **kwargs):
        raise AssertionError("changed input must be rejected before parsing or calculation")

    monkeypatch.setattr(alm_market, "load_cny_market", forbidden)
    monkeypatch.setattr("bank_risk.alm.analyze_alm", forbidden)
    with pytest.raises(ValueError, match="SHA256 changed"):
        execute_task("alm", payload)


def test_worker_hashes_and_parses_the_same_single_read_even_if_disk_changes(
    market_files, monkeypatch, no_network
):
    config_path, source, _ = market_files
    payload = build_payload("alm", config_path=config_path)
    original = source.read_bytes()
    original_read = Path.read_bytes
    original_digest, original_parser = jobs.digest, alm_market.load_cny_market
    reads, hashed, parsed = [], [], []

    def read_once(path):
        if path.resolve() == source.resolve():
            reads.append(path)
            assert len(reads) == 1, "worker must not reread a changed file after hashing"
            # The observation changes after the read, before parsing starts.
            source.write_bytes(b"invalid replacement after verified read")
            return original
        return original_read(path)

    def hash_bytes(raw):
        hashed.append(raw)
        return original_digest(raw)

    def parse_bytes(raw):
        parsed.append(raw)
        return original_parser(raw)

    monkeypatch.setattr(Path, "read_bytes", read_once)
    monkeypatch.setattr(jobs, "digest", hash_bytes)
    monkeypatch.setattr(alm_market, "load_cny_market", parse_bytes)
    result = execute_task("alm", payload)
    assert len(reads) == len(hashed) == len(parsed) == 1
    assert hashed[0] is parsed[0] is original
    assert result["provenance"]["raw_sha256"] == payload["market_input"]["sha256"]
    assert result["provenance"]["raw_path"] == str(source.resolve())


def test_known_lpr_and_explicit_future_path_reach_actual_cashflows_independently(
    market_files, no_network
):
    config_path, _, config = market_files
    before = copy.deepcopy(config)
    result = execute_task("alm", build_payload("alm", config_path=config_path))
    flows = result["contracts"][0]["remaining_cashflows"]
    known = [row for row in flows if row["rate_source"] == "known_fixing"]
    future = [row for row in flows if row["rate_source"] == "explicit_index_path"]
    assert known and future
    assert all(row["coupon_rate"] == pytest.approx(.03+.01) for row in known)
    assert all(row["coupon_rate"] == pytest.approx(.031+.01) for row in future)
    assert config == before
    assert all(row["delta_nii"] == pytest.approx(0, abs=1e-10) for row in result["scenarios"])
    assert any(abs(row["delta_eve"]) > 1 for row in result["scenarios"])
    history = [row for row in result["scenarios"] if row["family"] == "historical_zero_change"]
    assert len(history) == 2
    assert len(result["provenance"]["historical_scenario_names"]) == 2
    assert "historical_scenarios" not in result["provenance"]


def test_missing_verified_market_argument_or_missing_file_never_falls_back(
    market_files, no_network
):
    config_path, source, config = market_files
    with pytest.raises(ValueError, match="requires the verified raw input"):
        analyze_alm(config)
    parsed = load_cny_market(source.read_bytes())
    config_without_market = copy.deepcopy(config)
    del config_without_market["market_data"]
    with pytest.raises(ValueError, match="requires market_data"):
        analyze_alm(config_without_market, market=parsed)
    source.unlink()
    with pytest.raises(FileNotFoundError):
        build_payload("alm", config_path=config_path)
    assert not source.exists()


def test_offline_synchronous_cli_uses_bound_input_and_reuses_one_result(
    market_files, offline_cli, tmp_path
):
    config_path, source, _ = market_files
    database = tmp_path / "results.sqlite"
    raw_before, config_before = source.read_bytes(), config_path.read_bytes()
    first = offline_cli("alm", "--config", config_path, "--db", database)
    assert first.returncode == 0, first.stderr + first.stdout
    summary = json.loads(first.stdout)
    assert summary["status"] == "succeeded"
    again = offline_cli("alm", "--config", config_path, "--db", database)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["id"] == summary["id"]
    read = offline_cli("jobs", "status", "--db", database,
                       "--job-id", summary["id"], "--result")
    assert read.returncode == 0, read.stderr
    result = json.loads(read.stdout)
    assert result["provenance"]["raw_sha256"] == digest(raw_before)
    assert result["provenance"]["raw_path"] == str(source.resolve())
    store = JobStore(database)
    assert store.health()["result_count"] == 1
    assert len(store.list_jobs()) == 1
    assert len(store.get(summary["id"])["attempts"]) == 1
    assert source.read_bytes() == raw_before and config_path.read_bytes() == config_before


def test_cli_missing_raw_exits_without_creating_result_or_downloading(
    market_files, offline_cli, tmp_path
):
    config_path, source, _ = market_files
    source.unlink()
    database = tmp_path / "missing.sqlite"
    completed = offline_cli("alm", "--config", config_path, "--db", database)
    assert completed.returncode == 2
    assert "No such file" in completed.stderr
    assert "network forbidden" not in completed.stderr
    assert not source.exists()
    store = JobStore(database)
    assert not store.list_jobs()
    assert store.health()["result_count"] == 0


def test_fetch_cli_only_calls_explicit_download_with_requested_parameters(
    monkeypatch, capsys, tmp_path
):
    target = tmp_path / "cny_market.json"
    calls = []

    def fetch(path, start, end, *, lpr_start_date):
        calls.append((path, start, end, lpr_start_date))
        return {"path": str(path), "source": "synthetic dispatch fixture"}

    monkeypatch.setattr(alm_market, "fetch_cny_market", fetch)
    monkeypatch.setattr(sys, "argv", ["bank-risk", "fetch-alm-market", "--data-path", str(target),
                                      "--start-date", "2026-11-10", "--end-date", "2026-11-16",
                                      "--lpr-start-date", "2025-07-01"])
    cli.main()
    assert calls == [(target, "2026-11-10", "2026-11-16", "2025-07-01")]
    assert json.loads(capsys.readouterr().out)["path"] == str(target)
    assert not target.exists()
