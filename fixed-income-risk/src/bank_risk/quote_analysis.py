"""Quote-space risk and disclosed short-anchor model comparisons, in memory."""

from __future__ import annotations

import copy
import math

import numpy as np

from .config import validate_dated_config
from .core import BP
from .dated import DateCurve, DatedBond, parse_date, settlement_date
from .dated_risk import dirty_values
from .hedging import solve_hedges
from .quote_risk import quote_risk
from .treasury import PAR_NODES, build_par_curve

ABS_TOL = 1e-4
REL_TOL = 1e-5


def _comparison(actual, reference) -> dict:
    actual, reference = np.asarray(actual), np.asarray(reference)
    difference = np.abs(actual - reference)
    tolerance = ABS_TOL + REL_TOL * np.abs(reference)
    return {"max_absolute_error": float(np.max(difference)),
            "max_tolerance_ratio": float(np.max(difference / tolerance)),
            "passed": bool(np.all(difference <= tolerance))}


def analyze_quotes(config: dict, par_rates: dict) -> dict:
    """Analyze exactly these par inputs; no source discovery, writes or downloads.

    The caller owns provenance. The model always derives its own base curve from
    the supplied quotes, and uses the config trade date as the curve reference.
    """
    zero, _ = build_par_curve(par_rates)
    par_rates = {column: float(par_rates[column]) for column, _ in PAR_NODES}
    effective = copy.deepcopy(config)
    effective["curve"] = {
        "reference_date": effective["trade_date"], "source": "provided",
        "description": "项目par重标定模型；原始输入来源由调用方显式记录",
        "tenors": list(zero.tenors), "rates": list(zero.rates),
    }
    validate_dated_config(effective)
    reference = parse_date(effective["trade_date"])
    settlement = settlement_date(reference, effective["settlement_days"])
    items = effective["bonds"] + effective.get("hedge_bonds", [])
    bonds = [DatedBond(**{**item, "dated_date": parse_date(item["dated_date"]),
                         "maturity_date": parse_date(item["maturity_date"])}) for item in items]
    count = len(effective["bonds"])

    def totals(risk):
        return {"dirty_value": math.fsum(risk["dirty_values"][:count]),
                "quote_dv01": np.sum(risk["quote_dv01"][:count], axis=0).tolist(),
                "quote_parallel_dv01": math.fsum(risk["quote_parallel_dv01"][:count])}

    def hedge(risk):
        if len(bonds) == count:
            return None
        assets = totals(risk)
        return solve_hedges(
            asset_value=assets["dirty_value"], asset_key_rate_dv01=np.array(assets["quote_dv01"]),
            hedge_key_rate_dv01=risk["quote_dv01"][count:].T,
            hedge_values=risk["dirty_values"][count:],
            asset_parallel_dv01=assets["quote_parallel_dv01"],
            hedge_parallel_dv01=risk["quote_parallel_dv01"][count:],
            instrument_names=[bond.name for bond in bonds[count:]], settings=effective["hedging"],
        )

    base = quote_risk(bonds, reference, settlement, par_rates)
    hedging = hedge(base)
    methods = hedging["methods"] if hedging is not None else {"none": {"weights": [], "cost": 0.}}
    steps = []
    for step in (1., .5, .1):
        risk = base if step == 1. else quote_risk(
            bonds, reference, settlement, par_rates, bump_bps=step)
        steps.append({
            "bump_bps": step, "templates": risk["templates"],
            "parallel_template": risk["parallel_template"],
            "chain_check": _comparison(risk["quote_dv01"], risk["chain_quote_dv01"]),
            "difference_from_1bp": _comparison(risk["quote_dv01"], base["quote_dv01"]),
            "parallel_chain_check": _comparison(
                risk["quote_parallel_dv01"], np.sum(risk["chain_quote_dv01"], axis=1)),
            "max_calibration_quote_error_bps": risk["calibration_max_quote_error_bps"],
            "max_calibration_price_error": risk["calibration_max_price_error"],
        })

    columns, tenors = zip(*PAR_NODES, strict=True)
    tenors = np.asarray(tenors)
    twist = -1 + 2 * (tenors - tenors[0]) / (tenors[-1] - tenors[0])

    def scenario(name, shocks):
        shocks = np.asarray(shocks, dtype=float)
        moved = {column: par_rates[column] + change * BP
                 for column, change in zip(columns, shocks, strict=True)}
        result = {"name": name, "shock_bps": shocks.tolist()}
        if min(moved.values()) < 0:
            return {**result, "status": "unavailable", "reason": "情景产生负par，超出输入支持范围；未截断冲击"}
        curve, calibration = build_par_curve(moved)
        delta = dirty_values(bonds, DateCurve(reference, curve), settlement) - base["dirty_values"]
        result.update(status="calculated", methods={},
                      max_calibration_quote_error_bps=calibration["max_quote_error_bps"])
        for method, values in methods.items():
            weights = np.asarray(values["weights"])
            gross = math.fsum(delta[:count]) + float(delta[count:] @ weights)
            exposure = np.sum(base["quote_dv01"][:count], axis=0) + base["quote_dv01"][count:].T @ weights
            linear = float(-exposure @ shocks)
            result["methods"][method] = {
                "gross_pnl": gross, "net_pnl": gross - values["cost"],
                "first_order_gross_pnl": linear, "first_order_error": gross - linear,
            }
        return result

    small = [scenario("parallel_up_1bp", np.ones(11)), scenario("twist_2bp", twist)]
    scenarios = [scenario(name, shocks) for name, shocks in (
        ("parallel_up_25bp", np.full(11, 25.)), ("parallel_down_25bp", np.full(11, -25.)),
        ("steepener_50bp", twist * 25), ("flattener_50bp", -twist * 25))]
    model_cases = []
    for spread in (-25., 25.):
        risk = quote_risk(bonds, reference, settlement, par_rates, anchor_spread_bps=spread)
        delta = risk["dirty_values"] - base["dirty_values"]
        case = {"anchor_spread_bps": spread, "totals": totals(risk),
                "asset_value_difference": math.fsum(delta[:count]),
                "calibration": {"max_quote_error_bps": risk["base_calibration"]["max_quote_error_bps"],
                                "max_model_price_error": risk["base_calibration"]["max_model_price_error"]},
                "fixed_base_hedge_value_difference": {
                    method: math.fsum(delta[:count]) + float(delta[count:] @ values["weights"])
                    for method, values in methods.items()}}
        reoptimized = hedge(risk)
        if reoptimized is not None:
            case["reoptimized_hedging"] = reoptimized
        model_cases.append(case)

    def positions(start, stop):
        return [{"name": bonds[index].name, "dirty_value": float(base["dirty_values"][index]),
                 "quote_dv01": base["quote_dv01"][index].tolist(),
                 "quote_parallel_dv01": float(base["quote_parallel_dv01"][index]),
                 "chain_quote_dv01": base["chain_quote_dv01"][index].tolist()}
                for index in range(start, stop)]

    report = {
        "status": "calculated", "risk_basis": "par_quote_rebootstrap", "bump_bps": 1.,
        "quote_columns": list(columns), "quote_tenors": tenors.tolist(),
        "zero_tenors": list(base["base_curve"].tenors),
        "zero_jacobian": base["zero_jacobian"].tolist(),
        "positions": positions(0, count), "unit_hedge_positions": positions(count, len(bonds)),
        "totals": totals(base), "step_diagnostics": steps,
        "diagnostics_passed": all(step["chain_check"]["passed"] and step["parallel_chain_check"]["passed"]
                                  for step in steps) and steps[-1]["difference_from_1bp"]["passed"],
        "small_shock_validation": small, "scenarios": scenarios,
        "model_sensitivity": {"baseline_anchor_spread_bps": 0.,
                              "baseline_reference": "quote_analysis.totals / hedging",
                              "cases": model_cases},
        "conventions": {
            "risk_unit": "settlement dirty USD/bp of original par quotes",
            "jacobian": "d zero_decimal / d par_decimal; rows zero nodes, columns par quotes",
            "templates": "central if q >= h; otherwise forward_second_order; evaluated per step",
            "chain_check": f"absolute tolerance {ABS_TOL} USD/bp + {REL_TOL} * abs(chain)",
            "scenario_positions": "fixed base quote-hedge weights; no reoptimization; net=gross-cost once",
            "model_cases": "unobserved 1-day zero anchor spread +/-25bp, 1-month and later nodes unchanged",
        },
        "limitations": [
            "报价风险属于项目par重标定模型，不是实际券或官方零息曲线风险",
            "步长/链式诊断只检查数值一致性，不证明模型正确或策略有效",
            "短端假设价值差不是时间损益；固定原头寸与重新优化结果分列",
            "缺少实际融资、保证金、滑点和历史时点数据；未重新评估历史策略",
        ],
    }
    if hedging is not None:
        report["hedging"] = {**hedging, "risk_basis": "par_quote_rebootstrap"}
    # Fail before publication if an extreme otherwise-finite input overflows a summary.
    import json

    json.dumps(report, allow_nan=False)
    return report
