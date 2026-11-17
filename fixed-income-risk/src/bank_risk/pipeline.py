"""One analysis path for command-line and interactive use."""

from __future__ import annotations

import copy
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import __version__
from .config import validate_config
from .core import Bond, ZeroCurve, portfolio_risk, portfolio_value, price, scenarios
from .hedging import optimize_hedges


def analyze(config: dict, curve: ZeroCurve | None = None, provenance: dict | None = None) -> dict:
    config = copy.deepcopy(validate_config(config))
    provenance = copy.deepcopy(provenance)
    if curve is None:
        if provenance is not None:
            raise ValueError("External provenance requires an explicit curve")
        curve = ZeroCurve(**config["synthetic_curve"])
        provenance = {"source": "synthetic", "observation_date": None,
                      "description": "人工构造零息曲线；全部持仓与对冲工具为模拟"}
    elif provenance is None:
        raise ValueError("An external curve requires source provenance")
    bonds = [Bond(**item) for item in config["bonds"]]
    risk = portfolio_risk(bonds, curve)
    hedge_bonds = [Bond(**item) for item in config["hedge_bonds"]]
    hedges = optimize_hedges(bonds, hedge_bonds, curve, config["hedging"])
    hedge_values = np.array([price(bond, curve) for bond in hedge_bonds])
    scenario_rows = []
    for name, shocked in scenarios(curve).items():
        shifts = (np.array(shocked.rates) - np.array(curve.rates)) * 10000
        unhedged_pnl = portfolio_value(bonds, shocked) - risk["value"]
        hedge_changes = np.array([price(bond, shocked) for bond in hedge_bonds]) - hedge_values
        method_pnl = {}
        for method, result in hedges["methods"].items():
            gross_pnl = unhedged_pnl + float(np.dot(result["weights"], hedge_changes))
            method_pnl[method] = {"gross_pnl": gross_pnl, "net_pnl": gross_pnl - result["cost"]}
        parallel = bool(np.allclose(shifts, shifts[0], rtol=0, atol=1e-10))
        first_order = -float(np.dot(risk["key_rate_dv01"], shifts))
        if parallel:
            first_order = -risk["dv01"] * float(shifts[0])
        scenario_rows.append({
            "name": name,
            "shock_bps": shifts.tolist(),
            "unhedged_pnl": unhedged_pnl,
            "first_order_pnl": first_order,
            "second_order_pnl": (
                first_order + 0.5 * risk["value"] * risk["convexity"] * (shifts[0] * 1e-4) ** 2
                if parallel else None
            ),
            "methods": method_pnl,
        })
    return {
        "schema_version": 1,
        "engine_version": __version__,
        "status": "calculated",
        "provenance": provenance,
        "config": config,
        "curve": {"tenors": list(curve.tenors), "zero_rates": list(curve.rates),
                  "rate_unit": "decimal", "compounding": "continuous"},
        "portfolio": {
            "name": config["portfolio_name"], "currency": "USD", "simulated": True,
            "value": risk["value"],
            "positions": [{**item, "value": price(bond, curve)}
                          for item, bond in zip(config["bonds"], bonds, strict=True)],
        },
        "risk": risk,
        "scenarios": scenario_rows,
        "hedges": hedges,
        "limitations": [
            "模拟USD年付息现金流，付息后估值；无实际结算、应计利息及短端外推",
            "瞬时全量重估情景，不是持有期投资收益或真实可执行交易回测",
            "此章节为单日快照；独立冻结的历史研究（若存在）见historical_study，不由快照配置推断",
            "对冲工具为模型现金流；成本为配置假设；融资现金在瞬时冲击中不变",
        ],
    }


def write_report(report: dict, path: Path | str) -> None:
    """Update snapshot while preserving independently sourced study sections."""
    # Validate new content before touching or even interpreting an old report.
    json.dumps(report, allow_nan=False)
    path = Path(path)
    with _report_lock(path):
        output = _read_report(path)
        output.update(copy.deepcopy(report))
        _atomic_report(output, path)


def write_research_report(study: dict, benchmark: dict, path: Path | str, snapshot: dict) -> None:
    """Update only study sections, retaining any existing independently sourced snapshot."""
    path = Path(path)
    with _report_lock(path):
        output = _read_report(path) if path.exists() else copy.deepcopy(snapshot)
        check_study_protocol(output, study["study_id"], study["protocol_sha256"])
        output.update(historical_study=study, benchmark=benchmark)
        _atomic_report(output, path)


def check_study_protocol(report: dict, study_id: str, protocol_sha256: str) -> None:
    """Reject malformed previous study identities and undisclosed protocol reselection."""
    old = report.get("historical_study")
    if old is None:
        return
    if (not isinstance(old, dict)
            or any(not isinstance(old.get(key), str) or not old[key].strip()
                   for key in ("study_id", "protocol_sha256"))):
        raise ValueError("existing historical_study requires string study_id and protocol_sha256")
    if old["study_id"] == study_id and old["protocol_sha256"] != protocol_sha256:
        raise ValueError("used test protocol changed; use a new, explicitly exploratory study_id")


def write_dated_report(section: dict, path: Path | str) -> None:
    """Update the dated bond section without changing independent research or snapshots."""
    write_section("dated_bonds", section, path)


def _read_report(path: Path) -> dict:
    output = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(output, dict):
        raise ValueError("existing canonical report must be a JSON object")
    return output


@contextmanager
def _report_lock(path: Path):
    """Lock the stable directory inode, not the file replaced by os.replace.

    This single-host POSIX lock adds no lock/snapshot artifact. All writers in
    this module participate; unrelated external editors must not write in parallel.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def write_section(name: str, section: dict, path: Path | str) -> None:
    """Update one legacy JSON section under a lock covering read/merge/replace."""
    json.dumps(section, allow_nan=False)
    path = Path(path)
    with _report_lock(path):
        output = _read_report(path) if path.exists() else {"schema_version": 1}
        output[name] = section
        _atomic_report(output, path)


def _atomic_report(report: dict, path: Path) -> None:
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        try:
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError as exc:
            raise RuntimeError(
                "report replacement completed: new content is visible, but directory sync failed; "
                "crash durability is uncertain (旧报告已被替换，持久性尚未确认)"
            ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
