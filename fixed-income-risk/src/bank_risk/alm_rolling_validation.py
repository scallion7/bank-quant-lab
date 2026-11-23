"""Compare model hedge decisions with reconciled natural-month ALM accruals."""

from __future__ import annotations

import json
import math

import numpy as np

from .alm import _month_date
from .alm_income_limit import LIMIT_TOLERANCE, limit_frontier
from .alm_risk import hedge_report, prepare_hedge_instruments, value_model_hedge
from .alm_rollforward import analyze_rollforward, rollforward_boundaries
from .alm_rolling_market import bind_rolling_market, read_rolling_market
from .cashflows import exact_keys, finite_number
from .dated import parse_date
from .hedging import UNIT_NOTIONAL
from .hedging import _settings as hedge_settings


def prepare_rolling_payload(protocol, path):
    exact_keys(protocol, {"rollforward_path", "market", "hedging"}, set(), "rolling ALM protocol")
    relative = protocol["rollforward_path"]
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("rollforward_path must name the event book")
    book = json.loads((path.parent / relative).read_text(encoding="utf-8"))
    boundaries = rollforward_boundaries(book["start"], book["end"])
    return {"config": {"book": book, "hedging": protocol["hedging"],
                       "market": bind_rolling_market(protocol["market"], boundaries, path.parent)}}


def _book_value(rows, curve):
    opening, horizon = curve.reference_date, _month_date(curve.reference_date, 12)
    assets, liabilities, interest = [], [], []
    for row in rows:
        maturity = parse_date(row["maturity"])
        balance, coupon = row["balance"], row["rate"]
        remaining = balance * (1 + coupon * (maturity - opening).days / 365)
        accrued = balance * coupon * (min(maturity, horizon) - opening).days / 365
        asset = row["side"] == "asset"
        (assets if asset else liabilities).append(remaining * curve.discount_date(maturity))
        interest.append(accrued if asset else -accrued)
    asset_pv, liability_pv = math.fsum(assets), math.fsum(liabilities)
    return {"asset_pv": asset_pv, "liability_pv": liability_pv, "eve": asset_pv - liability_pv,
            "nii_12m": math.fsum(interest)}


def _hedging_inputs(hedging):
    exact_keys(hedging, {"instruments", "settings", "max_nii_loss", "fee_budget_cny"}, set(),
               "rolling ALM hedging")
    settings = hedge_settings(hedging["settings"])
    limit = finite_number(hedging["max_nii_loss"], "max_nii_loss", minimum=0)
    budget = finite_number(hedging["fee_budget_cny"], "fee_budget_cny", minimum=0)
    fee_per_unit = settings["cost_bps"] * 1e-4 * UNIT_NOTIONAL
    if fee_per_unit:
        settings["gross_limit"] = min(settings["gross_limit"], budget / (2 * fee_per_unit))
    settings["cost_bps"] *= 2
    tools = hedging["instruments"]
    if not isinstance(tools, list) or not tools:
        raise ValueError("rolling ALM requires at least one hedge instrument")
    for spec in tools:
        exact_keys(spec, {"name", "type", "tenor_months"}, {"fixed_rate"}, "rolling ALM instrument")
        months = spec["tenor_months"]
        if type(months) is not int or not 6 <= months <= 120 or months % 6:
            raise ValueError("instrument tenor_months must be a multiple of six in 6..120")
    return settings, limit, budget, fee_per_unit


def _compare_month(month, market, hedging, settings, limit, fee_budget, fee_per_unit):
    start, end = parse_date(month["start"]), parse_date(month["end_exclusive"])
    open_curve, open_market = market[start]
    close_curve, _ = market[end]
    opening = month["opening_contracts"]
    specs = [{**{key: value for key, value in spec.items() if key != "tenor_months"},
              "maturity_date": _month_date(start, spec["tenor_months"]).isoformat(),
              "calendar": "CN_IB", "first_fixing": open_market["fr007_fixing"]}
             for spec in hedging["instruments"]]

    def evaluate(discount, _projection, _paths, _mode):
        return {"base": _book_value(opening, discount)}

    report = hedge_report(evaluate, discount_curve=open_curve, projection_curve=open_curve,
                          index_paths={}, currency="CNY", key_tenors=(.25, 1., 3., 5.),
                          instrument_specs=specs, settings=settings, joint_weights=(0., 1.),
                          include_stress_design=True)
    model_tools = prepare_hedge_instruments(specs, open_curve, open_curve, {})
    close_book = _book_value(month["closing_contracts"], close_curve)
    tools = []
    for model, open_tool in zip(model_tools, report["instruments"], strict=True):
        close_tool = value_model_hedge(model, close_curve, close_curve, {})
        # Both opening coupons are fixed for this entire natural-month holding interval.
        interest = (model.fixed_rate - model.floating_multiplier * open_tool["first_fixing"])
        tools.append({"name": model.name, "type": model.kind,
                      "maturity": model.fixed_contract.maturity_date.isoformat(),
                      "fixed_rate": model.fixed_rate, "first_fixing": open_tool["first_fixing"],
                      "floating_notional_per_unit": open_tool["floating_notional"],
                      "opening_pv_per_unit": open_tool["pv"], "closing_pv_per_unit": close_tool["pv"],
                      "opening_nii_12m_per_unit": open_tool["nii_12m"],
                      "accrued_nii_per_unit": interest * UNIT_NOTIONAL * (end - start).days / 365})

    design = report["stress_design"]
    feasible, minimum, frontier = limit_frontier(design, settings, limit)
    positions = {"no_additional_hedge": report["methods"]["none"]["weights"],
                 "parallel_dv01": report["methods"]["parallel"]["weights"],
                 "income_limited": frontier["income_limited" if feasible else "minimum_nii_loss"]}
    strategies = []
    base_eve = report["base"]["eve"]
    for name, weights in positions.items():
        gross = math.fsum(abs(value) for value in weights)
        one_way_fee = gross * fee_per_unit
        if (gross > settings["gross_limit"] + 1e-6
                or any(abs(value) > settings["per_instrument_limit"] + 1e-6 for value in weights)):
            raise ValueError("rolling ALM hedge exceeds the shared notional budget")
        if 2 * one_way_fee > fee_budget + 1e-6:
            raise ValueError("rolling ALM hedge exceeds the shared fee budget")
        accrued = math.fsum(tool["accrued_nii_per_unit"] * weight
                            for tool, weight in zip(tools, weights, strict=True))
        open_eve = base_eve + math.fsum(tool["opening_pv_per_unit"] * weight
                                       for tool, weight in zip(tools, weights, strict=True))
        close_eve = close_book["eve"] + math.fsum(tool["closing_pv_per_unit"] * weight
                                                 for tool, weight in zip(tools, weights, strict=True))
        opening_nii_12m = report["base"]["nii_12m"] + math.fsum(
            tool["opening_nii_12m_per_unit"] * weight for tool, weight in zip(tools, weights, strict=True))
        changes = [{"scenario": stress["name"],
                    "delta_eve": float(stress["book_eve"] + np.dot(stress["tool_eve"], weights)),
                    "delta_nii": float(stress["book_nii"] + np.dot(stress["tool_nii"], weights))}
                   for stress in design]
        worst_nii = max(0., -min(row["delta_nii"] for row in changes))
        shortfall = max(0., worst_nii - limit)
        if name == "income_limited" and feasible and shortfall > LIMIT_TOLERANCE:
            raise ValueError("rolling ALM hedge breaches its feasible NII limit")
        strategies.append({
            "strategy": name, "decision": ("minimum_nii_loss" if name == "income_limited" and not feasible
                                          else name),
            "positions_cny": {tool["name"]: float(weight * UNIT_NOTIONAL)
                              for tool, weight in zip(tools, weights, strict=True)},
            "gross_notional_cny": gross * UNIT_NOTIONAL,
            "opening_fee_cny": one_way_fee, "closing_fee_cny": one_way_fee,
            "total_fee_cny": 2 * one_way_fee,
            "opening_eve": open_eve, "closing_eve": close_eve, "delta_eve": close_eve - open_eve,
            "opening_nii_12m": opening_nii_12m,
            "hedge_nii": accrued, "forecast_nii": month["forecast_interest"] + accrued,
            "close_nii": month["actual_interest"] + accrued,
            "worst_eve_loss": max(0., -min(row["delta_eve"] for row in changes)),
            "worst_nii_loss": worst_nii, "nii_limit_shortfall": shortfall,
            "satisfies_nii_limit": shortfall <= LIMIT_TOLERANCE, "scenarios": changes,
        })
    return {"opening_book": report["base"], "closing_book": close_book, "instruments": tools,
            "income_limit_feasible": feasible, "minimum_worst_nii_loss": minimum, "strategies": strategies}


def analyze_rolling_validation(config):
    exact_keys(config, {"book", "hedging", "market"}, set(), "bound rolling ALM protocol")
    book, hedging = config["book"], config["hedging"]
    boundaries = rollforward_boundaries(book["start"], book["end"])
    market = read_rolling_market(config["market"], boundaries)
    ledger = analyze_rollforward(book, include_boundaries=True)
    settings, limit, fee_budget, fee_per_unit = _hedging_inputs(hedging)
    months = []
    for month in ledger["months"]:
        risk = _compare_month(month, market, hedging, settings, limit, fee_budget, fee_per_unit)
        accounts = {key: value for key, value in month.items() if key not in (
            "start", "end_exclusive", "opening_contracts", "closing_contracts")}
        months.append({"start": month["start"], "end_exclusive": month["end_exclusive"],
                       "reconciliation": accounts, **risk})
    return {"schema_version": 1, "task": "alm_rolling_validation", "currency": "CNY",
            "book_source_kind": ledger["evidence"], "book_description": ledger["description"],
            "market_source_kind": config["market"]["kind"], "controls_passed": True,
            "markets": {day.isoformat(): {**observation, "zero_tenors": list(curve.zero_curve.tenors),
                                          "zero_rates": list(curve.zero_curve.rates)}
                        for day, (curve, observation) in market.items()},
            "limits": {"max_nii_loss": limit, "fee_budget_cny": fee_budget,
                       "effective_gross_cny": settings["gross_limit"] * UNIT_NOTIONAL,
                       "per_instrument_cny": settings["per_instrument_limit"] * UNIT_NOTIONAL,
                       "one_way_fee_bps": settings["cost_bps"] / 2},
            "months": months,
            "conventions": {
                "book": "daily ACT/365F ledger; stock EVE with remaining contractual bullet cashflows",
                "risk": "fixed-coupon runoff 12m, six joint shocks and two basis shocks; LPR recorded for provenance",
                "hedges": "fresh model instruments each month; opening fixing locked; close at closing model PV",
                "accounts": "month-end stock EVE before model liquidation; monthly accrual and fees shown separately",
            }}
