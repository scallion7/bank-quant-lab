"""Financial/data leakage and reproducibility invariants for the frozen study."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bank_risk.research import (
    paired_rms_comparisons,
    pnl_metrics,
    run_research,
    scenario_sets,
    validate_protocol,
)

ROOT = Path(__file__).resolve().parents[1]


def row(value=3.0):
    return {f"SVENY{year:02d}": str(value) for year in range(1, 11)}


def test_raw_adjacency_missing_weekends_and_split_boundaries():
    rows = {day: row() for day in ["2020-12-25", "2020-12-26", "2020-12-27",
                                    "2020-12-28", "2020-12-29", "2020-12-30",
                                    "2020-12-31", "2021-01-01", "2021-01-04",
                                    "2021-01-06"]}
    rows["2020-12-29"]["SVENY01"] = "NA"
    rows["2021-01-04"] = row(3.01)
    splits = {"train": ["2020-01-01", "2020-12-31"],
              "validation": ["2021-01-01", "2021-12-31"],
              "test": ["2022-01-01", "2022-12-31"]}
    sets, coverage = scenario_sets(rows, splits)
    assert sets["train"]["start_dates"] == ["2020-12-30"]
    assert sets["train"]["end_dates"] == ["2020-12-31"]
    assert coverage["train"]["non_weekday"] == 3
    assert coverage["train"]["incomplete_curve"] == 2  # no Dec28->Dec30 bridge
    assert sets["validation"]["start_dates"] == ["2021-01-01"]
    assert np.allclose(sets["validation"]["shocks_bps"], 1.0)  # percent -> bp
    assert coverage["validation"]["cross_split"] == 1
    assert coverage["validation"]["non_adjacent_weekday"] == 1
    for counts in coverage.values():
        assert counts["candidate_pairs"] == sum(v for k, v in counts.items() if k != "candidate_pairs")


def test_pnl_metrics_empirical_tail_and_one_off_cost():
    pnl = np.array([-10.0, 0.0, 10.0, 20.0])
    gross, net = pnl_metrics(pnl), pnl_metrics(pnl - 2.0)
    assert gross["rms"] == pytest.approx(np.sqrt(150))
    assert gross["mean"] == 5
    assert gross["std"] == pytest.approx(np.std(pnl, ddof=1))
    assert gross["loss_quantile_95"] == pytest.approx(8.5)
    assert gross["tail_mean_loss_95"] == 10  # ceil(0.05*4) = 1
    assert net["tail_mean_loss_95"] == 12
    assert net["mean"] == gross["mean"] - 2
    assert pnl_metrics(np.array([1.0]))["std"] is None
    with pytest.raises(ValueError):
        pnl_metrics(np.array([np.nan]))


def test_paired_blocks_identical_sign_flipped_paths_give_exact_zero_difference():
    values = np.arange(-15, 15, dtype=float)
    settings = {"block_length": 4, "resamples": 100, "seed": 123}
    pnls = {"parallel": values, "covariance": -values, "key_rate": values.copy()}
    result = paired_rms_comparisons(pnls, settings)
    for comparison in result.values():
        assert comparison["ci95"] == [0, 0]
        assert comparison["delta_rms"] == 0
        assert not comparison["lower_rms_supported"]
    assert result == paired_rms_comparisons(pnls, settings)
    with pytest.raises(ValueError, match="block_length"):
        paired_rms_comparisons(pnls, {**settings, "block_length": 31})


@pytest.fixture
def small_study(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/demo.json").write_bytes((ROOT / "configs/demo.json").read_bytes())
    (tmp_path / "uv.lock").write_bytes((ROOT / "uv.lock").read_bytes())
    p = json.loads((ROOT / "configs/research.json").read_text())
    p["benchmark"].update(portfolio_sizes=[3], scenario_count=4, repetitions=1)
    p["bootstrap"].update(block_length=3, resamples=30)
    rng = np.random.default_rng(123)
    rows = {}
    for start, end in [("2016-01-01", "2016-02-16"), ("2018-01-01", "2018-02-16"),
                       ("2021-01-01", "2021-02-16")]:
        dates = np.arange(np.datetime64(start), np.datetime64(end))
        rates = 3 + np.cumsum(rng.normal(0, 0.01, (len(dates), 10)), axis=0)
        for day, values in zip(dates, rates):
            if np.is_busday(day):
                rows[str(day)] = {f"SVENY{i+1:02d}": str(v) for i, v in enumerate(values)}
    rows[p["anchor_date"]] = row(3.0)
    rows["2025-01-01"] = row(4.0)
    rows["2025-01-02"] = row(4.5)
    return tmp_path, p, rows


def write_fixture(root, protocol, rows):
    data = root / "gsw.csv"
    columns = [f"SVENY{i:02d}" for i in range(1, 11)]
    data.write_text("Date," + ",".join(columns) + "\n" +
                    "\n".join(day + "," + ",".join(row[c] for c in columns)
                              for day, row in sorted(rows.items())) + "\n")
    protocol["data_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    path = root / "configs/research.json"
    path.write_text(json.dumps(protocol))
    return path, data


def test_study_selection_ignores_test_and_reserved_values_and_report_reconstructs(small_study):
    root, protocol, rows = small_study
    paths = write_fixture(root, protocol, rows)
    study, benchmark = run_research(*paths)
    assert benchmark["all_tolerances_passed"]
    assert len(study["sensitivity"]) == 9
    assert any("每块为3条" in item for item in study["limitations"])
    components = np.array([r[2:] for r in study["scenario_components"]["rows"]])
    for method, hedge in study["hedges"]["methods"].items():
        pnl = components[:, 0] + components[:, 1:] @ hedge["weights"]
        assert pnl_metrics(pnl) == study["main_results"][method]["gross"]
        assert pnl_metrics(pnl - hedge["cost"]) == study["main_results"][method]["net"]
    for day, values in rows.items():
        if day >= "2021-01-01":
            rows[day] = {k: str(float(v) * 2) for k, v in values.items()}
    paths = write_fixture(root, protocol, rows)
    changed, _ = run_research(*paths)
    assert changed["selection"] == study["selection"]
    assert changed["training"] == study["training"]
    assert changed["hedges"] == study["hedges"]
    assert changed["main_results"] != study["main_results"]
    assert all(r[1] < protocol["reserved_from"] for r in changed["scenario_components"]["rows"])


def test_source_hash_mismatch_stops_before_study(small_study):
    root, protocol, rows = small_study
    path, data = write_fixture(root, protocol, rows)
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError, match="GSW SHA-256"):
        run_research(path, data)


def test_invalid_protocol_splits_and_numeric_types():
    protocol = json.loads((ROOT / "configs/research.json").read_text())
    bad = copy.deepcopy(protocol)
    bad["splits"]["validation"][0] = "2017-12-31"
    with pytest.raises(ValueError, match="non-overlapping"):
        validate_protocol(bad)
    bad = copy.deepcopy(protocol)
    bad["bootstrap"]["block_length"] = True
    with pytest.raises(ValueError, match="integer"):
        validate_protocol(bad)
    bad = copy.deepcopy(protocol)
    bad["shrinkage_alphas"] = [0.1, float("nan")]
    with pytest.raises(ValueError, match="finite"):
        validate_protocol(bad)


def test_cli_research_persists_canonical_sections_and_blocks_protocol_reselection(small_study):
    root, protocol, rows = small_study
    path, data = write_fixture(root, protocol, rows)
    output = root / "report.json"
    command = [sys.executable, "-m", "bank_risk.cli", "research", "--protocol", str(path),
               "--data-path", str(data), "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert {"historical_study", "benchmark", "portfolio"} <= set(report)
    before = output.read_bytes()
    protocol["shrinkage_alphas"] = [0.2]
    path.write_text(json.dumps(protocol))
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert "used test protocol changed" in result.stderr
    assert output.read_bytes() == before


@pytest.mark.parametrize("old", [{}, {"study_id": "partial"}, [], 1])
def test_cli_malformed_previous_study_fails_cleanly_before_reading_data(tmp_path, old):
    output = tmp_path / "analysis.json"
    output.write_text(json.dumps({"historical_study": old}))
    before = output.read_bytes()
    result = subprocess.run([
        sys.executable, "-m", "bank_risk.cli", "research", "--protocol",
        str(ROOT / "configs/research.json"), "--data-path", str(tmp_path / "absent.csv"),
        "--output", str(output),
    ], capture_output=True, text=True)
    assert result.returncode == 2
    assert "existing historical_study requires" in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_bytes() == before
