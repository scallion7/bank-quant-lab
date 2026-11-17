"""Strict configuration parsing shared by the CLI and local application."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .core import Bond, ZeroCurve


def _keys(value: dict, expected: set[str], location: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{location}: expected exactly {sorted(expected)}")


def _number(value: object, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a finite number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: must be finite and >= {minimum}")
    return float(value)


def validate_config(config: dict) -> dict:
    _keys(config, {"portfolio_name", "currency", "synthetic_curve", "bonds", "hedge_bonds",
                   "hedging"}, "config")
    if not isinstance(config["portfolio_name"], str) or not config["portfolio_name"].strip():
        raise ValueError("portfolio_name must be a nonempty string")
    if config["currency"] != "USD":
        raise ValueError("Only USD is supported in this implementation")
    _keys(config["synthetic_curve"], {"tenors", "rates"}, "synthetic_curve")
    for key, minimum in (("tenors", 0), ("rates", -math.inf)):
        values = config["synthetic_curve"][key]
        if not isinstance(values, list):
            raise ValueError(f"synthetic_curve.{key} must be an array")
        for value in values:
            _number(value, f"synthetic_curve.{key}", minimum)
    ZeroCurve(**config["synthetic_curve"])
    for key in ("bonds", "hedge_bonds"):
        items = config[key]
        if not isinstance(items, list) or not items:
            raise ValueError(f"{key} must be a nonempty list")
        names = set()
        for item in items:
            _keys(item, {"name", "maturity", "coupon_rate", "notional"}, key)
            _number(item["coupon_rate"], "coupon_rate")
            _number(item["notional"], "notional")
            bond = Bond(**item)
            if bond.notional <= 0:
                raise ValueError("Configured assets and hedge unit instruments need positive face")
            if bond.name in names:
                raise ValueError(f"Duplicate instrument name: {bond.name}")
            names.add(bond.name)
            if key == "hedge_bonds" and bond.notional != 1_000_000:
                raise ValueError("Hedge unit instruments must have USD 1,000,000 face")
    _keys(config["hedging"], {"gross_limit", "per_instrument_limit", "cost_bps", "ridge"},
          "hedging")
    for key, value in config["hedging"].items():
        _number(value, f"hedging.{key}")
    return config


def load_config(path: Path | str) -> dict:
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))
