"""One analysis path for command-line and interactive use."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import __version__
from .config import validate_config
from .core import Bond, ZeroCurve, portfolio_risk, portfolio_value, price, scenarios


def analyze(config: dict, curve: ZeroCurve | None = None, provenance: dict | None = None) -> dict:
    validate_config(config)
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
    scenario_rows = []
    for name, shocked in scenarios(curve).items():
        scenario_rows.append({
            "name": name,
            "shock_bps": ((np.array(shocked.rates) - np.array(curve.rates)) * 10000).tolist(),
            "unhedged_pnl": portfolio_value(bonds, shocked) - risk["value"],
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
        "hedges": {},
        "limitations": [
            "模拟USD年付息现金流，付息后估值；无实际结算、应计利息及短端外推",
            "瞬时全量重估情景，不是持有期投资收益或真实可执行交易回测",
            "尚未进行保留历史情景评估，不支持对冲方法跨时期有效性结论",
        ],
    }


def write_report(report: dict, path: Path | str) -> None:
    """Replace the one canonical report; serialize first so errors preserve it."""
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
