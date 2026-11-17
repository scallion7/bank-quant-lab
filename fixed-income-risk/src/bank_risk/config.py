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


def validate_dated_config(config: dict) -> dict:
    """Independent schema for explicit-date bonds; never reinterpret annual inputs."""
    from .dated import DatedBond, parse_date, settlement_date

    required = {"portfolio_name", "currency", "trade_date", "settlement_days", "curve", "bonds"}
    has_hedges = isinstance(config, dict) and bool({"hedge_bonds", "hedging"} & config.keys())
    _keys(config, required | ({"hedge_bonds", "hedging"} if has_hedges else set()), "dated config")
    if not isinstance(config["portfolio_name"], str) or not config["portfolio_name"].strip():
        raise ValueError("portfolio_name must be a nonempty string")
    if config["currency"] != "USD":
        raise ValueError("Only USD is supported")
    trade = parse_date(config["trade_date"])
    settlement = settlement_date(trade, config["settlement_days"])
    curve = config["curve"]
    _keys(curve, {"reference_date", "source", "description", "tenors", "rates"}, "dated curve")
    if parse_date(curve["reference_date"]) != trade:
        raise ValueError("curve reference_date must equal trade_date; no automatic curve roll")
    if curve["source"] not in ("synthetic", "provided"):
        raise ValueError("dated curve source must be synthetic or provided; GSW short end is absent")
    if not isinstance(curve["description"], str) or not curve["description"].strip():
        raise ValueError("dated curve description must explain its source")
    for key, minimum in (("tenors", 0), ("rates", -math.inf)):
        if not isinstance(curve[key], list):
            raise ValueError(f"curve.{key} must be an array")
        for value in curve[key]:
            _number(value, f"curve.{key}", minimum)
    ZeroCurve(curve["tenors"], curve["rates"])
    names = set()
    for key in (("bonds", "hedge_bonds") if has_hedges else ("bonds",)):
        if not isinstance(config[key], list) or not config[key]:
            raise ValueError(f"dated {key} must be a nonempty list")
        for item in config[key]:
            _keys(item, {"name", "dated_date", "maturity_date", "coupon_rate", "notional", "end_of_month"},
                  "dated bond")
            bond = DatedBond(**{**item, "dated_date": parse_date(item["dated_date"]),
                                 "maturity_date": parse_date(item["maturity_date"])})
            if not bond.dated_date <= trade <= settlement < bond.maturity_date:
                raise ValueError(f"{bond.name}: require dated_date <= trade <= settlement < maturity_date")
            if bond.name in names:
                raise ValueError(f"Duplicate instrument name: {bond.name}")
            names.add(bond.name)
            if key == "hedge_bonds" and bond.notional != 1_000_000:
                raise ValueError("Hedge unit instruments must have USD 1,000,000 face")
    if has_hedges:
        _keys(config["hedging"], {"gross_limit", "per_instrument_limit", "cost_bps", "ridge"},
              "hedging")
        for key, value in config["hedging"].items():
            _number(value, f"hedging.{key}")
    return config


def load_dated_config(path: Path | str) -> dict:
    return validate_dated_config(json.loads(Path(path).read_text(encoding="utf-8")))
