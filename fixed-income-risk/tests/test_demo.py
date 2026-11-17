"""Offline showcase entry, input isolation and checks that fail on broken results."""

import copy
import json
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

from bank_risk import __version__
from bank_risk.demo import run_demo

ROOT = Path(__file__).resolve().parents[1]


def test_extended_demo_default_cwd_uses_adjacent_alm_and_writes_nothing(tmp_path, monkeypatch):
    from bank_risk.demo import extended_demo

    project = tmp_path / "fixed-income-risk"
    (project / "configs").mkdir(parents=True)
    (tmp_path / "asset-liability/configs").mkdir(parents=True)
    (project / "configs/lifecycle.json").write_bytes((ROOT / "configs/lifecycle.json").read_bytes())
    (tmp_path / "asset-liability/configs/book.json").write_bytes(
        (ROOT.parent / "asset-liability/configs/book.json").read_bytes())
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    monkeypatch.chdir(project)
    result = extended_demo(Path("."))
    assert len(result["checks"]) == 5 and all(result["checks"].values())
    assert result["ledger_days"] == 12 and result["trade_count"] == 2
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    assert not (project / "reports").exists()


def test_extended_demo_cli_returns_all_checks():
    result = subprocess.run([sys.executable, "-m", "bank_risk.cli", "demo", "--extended"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    value = json.loads(result.stdout)
    assert len(value["checks"]) == 12
    assert len(value["extensions"]["checks"]) == 5


@pytest.fixture
def demo_project(tmp_path):
    """A clean project fixture containing only the two necessary input configs."""
    project = tmp_path / "showcase"
    (project / "configs").mkdir(parents=True)
    for name in ("demo.json", "dated_bonds.json"):
        (project / "configs" / name).write_bytes((ROOT / "configs" / name).read_bytes())
    return project


def test_demo_needs_only_configs_and_preserves_all_files(demo_project, monkeypatch):
    allowed = {path.resolve() for path in (demo_project / "configs").iterdir()}
    before = {path: path.read_bytes() for path in allowed}
    original_open = Path.open

    def open_config(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), "Demo must not write files"
        assert path.resolve() in allowed, f"Unexpected demo read: {path}"
        return original_open(path, mode, *args, **kwargs)

    def forbidden_network(*args, **kwargs):
        raise AssertionError("Demo must not access the network")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", open_config)
        guard.setattr("urllib.request.urlopen", forbidden_network)
        guard.setattr("socket.create_connection", forbidden_network)
        summary = run_demo(demo_project)
    assert before == {path: path.read_bytes() for path in allowed}
    assert not (demo_project / "reports").exists()
    assert not (demo_project / "data").exists()
    assert summary["version"] == __version__
    assert summary["status"] == "checks_passed"
    assert "artificial flat 4% par" in summary["input_label"]
    assert summary["currency"] == "USD" and summary["risk_unit"] == "USD/bp"
    assert summary["annual"]["value"] > 0
    assert summary["dated"]["dirty_value"] > 0
    assert summary["quotes"]["quote_parallel_dv01"] > 0
    assert summary["quotes"]["chain_and_step_checks_passed"]
    assert summary["checks"] and all(summary["checks"].values())
    assert list(summary["quotes"]["hedge_summary"]) == ["none", "parallel", "key_rate"]
    low, high = summary["short_anchor_model_cases"]
    assert low["asset_value_difference_usd"] < 0 < high["asset_value_difference_usd"]
    serialized = json.dumps(summary, allow_nan=False)
    assert len(serialized) < 6_000  # a summary, not another copy of the numerical report
    assert "zero_jacobian" not in serialized and "cashflows" not in serialized


def test_demo_cli_from_unrelated_directory_matches_api(demo_project, tmp_path):
    expected = run_demo(demo_project)
    result = subprocess.run([
        sys.executable, "-m", "bank_risk.cli", "demo", "--project-dir", str(demo_project),
    ], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected
    assert sorted(path.relative_to(demo_project).as_posix() for path in demo_project.rglob("*")) == [
        "configs", "configs/dated_bonds.json", "configs/demo.json",
    ]


def test_demo_cli_defaults_to_current_project(demo_project):
    result = subprocess.run([sys.executable, "-m", "bank_risk.cli", "demo"],
                            cwd=demo_project, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "checks_passed"


def test_cli_version_matches_installed_and_project_metadata():
    configured = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert __version__ == version("bank-fixed-income-risk") == configured
    result = subprocess.run([sys.executable, "-m", "bank_risk.cli", "--version"],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.strip() == f"bank-risk {configured}"


def test_demo_missing_config_has_controlled_cli_error(tmp_path):
    result = subprocess.run([sys.executable, "-m", "bank_risk.cli", "demo", "--project-dir",
                             str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "分析失败" in result.stderr and "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_demo_does_not_mislabel_provided_curve_as_synthetic(demo_project):
    path = demo_project / "configs/dated_bonds.json"
    config = json.loads(path.read_text())
    config["curve"]["source"] = "provided"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="explicitly synthetic"):
        run_demo(demo_project)


@pytest.mark.parametrize("defect", ["chain", "calibration", "cash", "double_cost"])
def test_demo_checks_reject_broken_quote_results(demo_project, monkeypatch, defect):
    from bank_risk import demo

    original = demo.analyze_quotes

    def corrupted(*args, **kwargs):
        report = copy.deepcopy(original(*args, **kwargs))
        if defect == "chain":
            report["step_diagnostics"][0]["chain_check"]["passed"] = False
        elif defect == "calibration":
            report["step_diagnostics"][0]["max_calibration_quote_error_bps"] = .01
        elif defect == "cash":
            report["hedging"]["methods"]["parallel"]["cash_position"] += 1
        else:
            report["scenarios"][0]["methods"]["parallel"]["net_pnl"] -= 1
        return report

    monkeypatch.setattr(demo, "analyze_quotes", corrupted)
    with pytest.raises(RuntimeError, match="checks failed"):
        run_demo(demo_project)
