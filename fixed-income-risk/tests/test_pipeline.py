"""End-to-end and failure semantics, with no network dependency."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bank_risk.config import load_config, validate_config
from bank_risk.core import ZeroCurve
from bank_risk.pipeline import analyze, write_report, write_research_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "configs/demo.json")


def test_analysis_aggregates_positions_and_serializes_finite_result(config, tmp_path):
    report = analyze(config)
    assert report["status"] == "calculated"
    assert report["provenance"]["source"] == "synthetic"
    assert report["portfolio"]["value"] == pytest.approx(
        sum(p["value"] for p in report["portfolio"]["positions"])
    )
    assert report["scenarios"][0]["unhedged_pnl"] < 0
    path = tmp_path / "analysis.json"
    write_report(report, path)
    assert json.loads(path.read_text()) == report


def test_external_curve_preserves_provenance_and_changes_valuation(config):
    curve = ZeroCurve(tuple(range(1, 11)), (0.1,) * 10)
    source = {"source": "test_fixture", "observation_date": "2025-01-02"}
    report = analyze(config, curve, source)
    assert report["provenance"] == source
    assert report["portfolio"]["value"] < analyze(config)["portfolio"]["value"]
    with pytest.raises(ValueError, match="provenance"):
        analyze(config, curve)


def test_report_retains_inputs_when_callers_mutate_original_objects(config):
    provenance = {"source": "fixture", "nested": {"date": "2025-01-02"}}
    curve = ZeroCurve(**config["synthetic_curve"])
    report = analyze(config, curve, provenance)
    notional = report["portfolio"]["positions"][0]["notional"]
    config["bonds"][0]["notional"] *= 2
    provenance["nested"]["date"] = "changed"
    assert report["config"]["bonds"][0]["notional"] == notional
    assert report["provenance"]["nested"]["date"] == "2025-01-02"


def test_report_serialization_failure_preserves_previous_file(tmp_path):
    path = tmp_path / "analysis.json"
    path.write_text("previous")
    with pytest.raises(ValueError):
        write_report({"broken": np.nan}, path)
    assert path.read_text() == "previous"


def test_post_replace_sync_failure_explicitly_reports_publication(tmp_path, monkeypatch):
    import os

    from bank_risk.pipeline import write_dated_report

    path = tmp_path / "analysis.json"
    path.write_text('{"existing": true}')
    original_fsync = os.fsync
    calls = 0

    def fsync(descriptor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected directory sync failure")
        return original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(RuntimeError, match="new content is visible"):
        write_dated_report({"updated": True}, path)
    assert json.loads(path.read_text()) == {"existing": True, "dated_bonds": {"updated": True}}
    assert list(tmp_path.iterdir()) == [path]


def test_snapshot_and_study_updates_preserve_independent_sections(config, tmp_path):
    path = tmp_path / "analysis.json"
    snapshot = analyze(config)
    write_report(snapshot, path)
    study = {"study_id": "test", "protocol_sha256": "fixed", "value": 1}
    write_research_report(study, {"value": 2}, path, {})
    assert json.loads(path.read_text())["portfolio"] == snapshot["portfolio"]
    changed = copy.deepcopy(snapshot)
    changed["portfolio"]["name"] = "new snapshot"
    write_report(changed, path)
    result = json.loads(path.read_text())
    assert result["historical_study"] == study
    assert result["benchmark"] == {"value": 2}
    assert result["portfolio"]["name"] == "new snapshot"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="protocol changed"):
        write_research_report({**study, "protocol_sha256": "changed"}, {}, path, {})
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        write_research_report(study, {"value": np.nan}, path, {})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_net_scenario_pnl_subtracts_cost_exactly_once(config):
    report = analyze(config)
    for row in report["scenarios"]:
        assert row["methods"]["none"]["gross_pnl"] == row["unhedged_pnl"]
        assert row["methods"]["none"]["net_pnl"] == row["unhedged_pnl"]
        for method, result in row["methods"].items():
            assert result["gross_pnl"] - result["net_pnl"] == pytest.approx(
                report["hedges"]["methods"][method]["cost"]
            )
    row = report["scenarios"][0]
    assert abs(row["second_order_pnl"] - row["unhedged_pnl"]) < abs(
        row["first_order_pnl"] - row["unhedged_pnl"]
    )


@pytest.mark.parametrize("bad", [True, "0.04", float("nan"), -0.01])
def test_invalid_coupon_is_rejected(config, bad):
    config["bonds"][0]["coupon_rate"] = bad
    with pytest.raises(ValueError):
        validate_config(config)


def test_unknown_fields_and_duplicate_names_rejected(config):
    bad = copy.deepcopy(config)
    bad["hedging"]["cost_bp"] = 3
    with pytest.raises(ValueError):
        validate_config(bad)
    config["bonds"].append(config["bonds"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_config(config)


def test_cli_actual_entry_and_missing_gsw_date_fail_without_fallback(tmp_path):
    output = tmp_path / "analysis.json"
    command = [sys.executable, "-m", "bank_risk.cli", "analyze", "--config",
               str(ROOT / "configs/demo.json"), "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    previous = output.read_text()
    result = subprocess.run(command + ["--source", "gsw"], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 2
    assert "--date" in result.stderr
    assert output.read_text() == previous


def test_cli_malformed_csv_has_controlled_error_and_preserves_report(tmp_path):
    path = tmp_path / "broken.csv"
    header = "Date," + ",".join(f"SVENY{year:02d}" for year in range(1, 11))
    path.write_text(header + '\n"2026-11-06,4,4,4,4,4,4,4,4,4,4\n')
    output = tmp_path / "analysis.json"
    output.write_text("previous report")
    result = subprocess.run([
        sys.executable, "-m", "bank_risk.cli", "analyze", "--config",
        str(ROOT / "configs/demo.json"), "--source", "gsw", "--date", "2026-11-06",
        "--data-path", str(path), "--output", str(output),
    ], capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "分析失败" in result.stderr
    assert "Malformed GSW CSV" in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_text() == "previous report"
