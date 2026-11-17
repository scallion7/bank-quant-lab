"""Offline showcase using the existing calculation APIs without writing artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import __version__
from .config import load_config, load_dated_config
from .dated_pipeline import analyze_dated
from .pipeline import analyze
from .quote_analysis import analyze_quotes
from .treasury import PAR_NODES


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-7)


def _hedge_accounting(hedging: dict, unit_values: list[float], cost_bps: float) -> bool:
    for result in hedging["methods"].values():
        weights = result["weights"]
        face = math.fsum(abs(weight) for weight in weights) * hedging["unit_notional"]
        purchase = math.fsum(value * weight for value, weight in zip(
            unit_values, weights, strict=True))
        if not (_close(face, result["gross_notional"])
                and _close(face * cost_bps * 1e-4, result["cost"])
                and _close(purchase + result["cash_position"] + result["cost"], 0.)):
            return False
    return True


def _scenario_costs(scenarios: list[dict], methods: dict, result_key: str) -> bool:
    return all(_close(row["net_pnl"], row["gross_pnl"] - methods[name]["cost"])
               for scenario in scenarios for name, row in scenario[result_key].items())


def run_demo(project_dir: Path) -> dict:
    """Compute a compact synthetic-input demonstration and reject failed checks.

    Only the two existing configuration files are read. Artificial flat 4% par
    quotes are created in memory; no market cache or saved report is consulted.
    The returned summary is deliberately smaller than a numerical report.
    """
    project_dir = Path(project_dir)
    annual_config = load_config(project_dir / "configs/demo.json")
    dated_config = load_dated_config(project_dir / "configs/dated_bonds.json")
    if dated_config["curve"]["source"] != "synthetic":
        raise ValueError("Offline demo requires an explicitly synthetic dated curve")
    annual = analyze(annual_config)
    dated = analyze_dated(dated_config)
    quotes = analyze_quotes(dated_config, {column: .04 for column, _ in PAR_NODES})
    totals = dated["totals"]
    steps = quotes["step_diagnostics"]
    cases = quotes["model_sensitivity"]["cases"]
    checks = {
        "annual_positions_add_to_portfolio": _close(
            annual["portfolio"]["value"],
            math.fsum(item["value"] for item in annual["portfolio"]["positions"])),
        "dated_clean_plus_accrued_equals_dirty": _close(
            totals["clean_value"] + totals["accrued_interest"], totals["dirty_value"]),
        "dated_reference_pv_matches_settlement_discount": _close(
            totals["valuation_pv"], totals["dirty_value"] * dated["settlement_discount_factor"]),
        "quote_positions_add_to_portfolio": _close(
            quotes["totals"]["dirty_value"],
            math.fsum(item["dirty_value"] for item in quotes["positions"])),
        "quote_calibration": all(
            step["max_calibration_quote_error_bps"] <= 1e-6
            and step["max_calibration_price_error"] <= 1e-10 for step in steps),
        "quote_chain_and_step_stability": bool(quotes["diagnostics_passed"])
        and all(step["chain_check"]["passed"] and step["parallel_chain_check"]["passed"]
                for step in steps) and steps[-1]["difference_from_1bp"]["passed"],
        "model_case_calibration": all(
            case["calibration"]["max_quote_error_bps"] <= 1e-6
            and case["calibration"]["max_model_price_error"] <= 1e-10 for case in cases),
        "annual_cost_deducted_once": _scenario_costs(
            annual["scenarios"], annual["hedges"]["methods"], "methods"),
    }
    if "hedging" in dated:
        checks["dated_cash_and_cost_accounting"] = _hedge_accounting(
            dated["hedging"], [item["dirty_value"] for item in dated["hedging"]["unit_positions"]],
            dated_config["hedging"]["cost_bps"])
        checks["dated_cost_deducted_once"] = _scenario_costs(
            dated["scenarios"], dated["hedging"]["methods"], "hedge_results")
    if "hedging" in quotes:
        checks["quote_cash_and_cost_accounting"] = _hedge_accounting(
            quotes["hedging"], [item["dirty_value"] for item in quotes["unit_hedge_positions"]],
            dated_config["hedging"]["cost_bps"])
        checks["quote_cost_deducted_once"] = _scenario_costs(
            quotes["scenarios"] + quotes["small_shock_validation"],
            quotes["hedging"]["methods"], "methods")
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Offline demonstration checks failed: {', '.join(failed)}")

    result = {
        "version": __version__, "status": "checks_passed",
        "input_label": "synthetic configurations and artificial flat 4% par quotes; not market data",
        "currency": "USD", "risk_unit": "USD/bp",
        "annual": {"value": annual["risk"]["value"], "zero_parallel_dv01": annual["risk"]["dv01"]},
        "dated": {"trade_date": dated["trade_date"], "settlement_date": dated["settlement_date"],
                  "dirty_value": totals["dirty_value"], "zero_parallel_dv01": totals["dv01"]},
        "quotes": {
            "dirty_value": quotes["totals"]["dirty_value"],
            "quote_parallel_dv01": quotes["totals"]["quote_parallel_dv01"],
            "chain_and_step_checks_passed": checks["quote_chain_and_step_stability"],
            "max_quote_calibration_error_bps": max(
                step["max_calibration_quote_error_bps"] for step in steps),
        },
        "short_anchor_model_cases": [{
            "anchor_spread_bps": case["anchor_spread_bps"],
            "asset_value_difference_usd": case["asset_value_difference"],
            "fixed_base_hedge_value_difference_usd": case["fixed_base_hedge_value_difference"],
            **({"reoptimized_quote_parallel_dv01": {
                name: row["residual_dv01"]
                for name, row in case["reoptimized_hedging"]["methods"].items()}}
               if "reoptimized_hedging" in case else {}),
        } for case in cases],
        "checks": checks,
        "interpretation": "Model-case differences are not time P&L; checks do not establish strategy effectiveness.",
    }
    if "hedging" in quotes:
        result["quotes"]["hedge_summary"] = {
            name: {"residual_quote_parallel_dv01": row["residual_dv01"],
                   "gross_notional": row["gross_notional"], "cost": row["cost"]}
            for name, row in quotes["hedging"]["methods"].items()
        }
    json.dumps(result, allow_nan=False)
    return result


def extended_demo(project_dir: Path) -> dict:
    """Additional synthetic banking-book checks; no database, raw data or writes."""
    from .alm import analyze_alm
    from .lifecycle import analyze_lifecycle

    root = Path(project_dir).resolve()
    lifecycle = analyze_lifecycle(json.loads((root / "configs/lifecycle.json").read_text()))
    alm = analyze_alm(json.loads((root.parent / "asset-liability/configs/book.json").read_text()))
    summary, base = lifecycle["summary"], alm["base"]
    checks = {
        "daily_cash_identity": summary["max_cash_identity_residual"] < 1e-7,
        "daily_pnl_identity": summary["max_pnl_identity_residual"] < 1e-7,
        "period_pnl_matches_wealth": _close(
            summary["final_wealth"] - summary["initial_wealth"], summary["total_pnl"]),
        "eve_identity": _close(base["asset_pv"] - base["liability_pv"], base["eve"]),
        "nii_identity": _close(
            base["interest_income_12m"] - base["interest_expense_12m"], base["nii_12m"]),
    }
    if not all(checks.values()):
        raise RuntimeError("extended offline demonstration accounting check failed")
    return {"input_label": "synthetic lifecycle and runoff ALM; not market returns",
            "checks": checks, "ledger_days": len(lifecycle["ledger"]),
            "trade_count": len(lifecycle["trades"]), "max_pnl_residual": summary["max_pnl_identity_residual"],
            "eve": base["eve"], "nii_12m": base["nii_12m"]}
