"""Research IRRBB shocks, curve risk and funded model-hedge comparisons.

The 2026 Basel shock *functions* are applied to continuous zero curves. This is
not the Basel standardised cashflow-bucketing framework or a national return.
Explicit index projection paths remain separate from zero-curve factors.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .cashflows import exact_keys, finite_number, interest_accrual, value_cashflows
from .core import ZeroCurve
from .dated import DateCurve, parse_date
from .hedging import UNIT_NOTIONAL, solve_hedges

BASEL_SOURCE = (
    "https://www.bis.org/committees/bcbs/basel-framework/standard/srp/31/"
    "inforce/2026-01-01/published/2024-07-16"
)
BASEL_VERSION = "basel_srp31_2026"
BASEL_PARAMETERS = {"USD": (200., 300., 225.), "CNY": (225., 300., 150.)}
BASEL_KINDS = ("parallel_up", "parallel_down", "steepener", "flattener", "short_up", "short_down")
BEHAVIOR_MODES = ("fixed", "dynamic")


def _currency(currency: str) -> str:
    if not isinstance(currency, str) or currency not in BASEL_PARAMETERS:
        raise ValueError("risk currency must be USD or CNY")
    return currency


def _floor(value):
    if value is None:
        return None
    value = finite_number(value, "floor_rate")
    if value > 0:
        raise ValueError("post-shock research floor must be nonpositive")
    return value


def basel_scenarios(currency: str, *, floor_rate=None) -> list[dict]:
    """SRP31.90-93, published 2024-07-16, effective 2026-01-01.

    No floor is the explicit research default. SRP31.93 leaves nonpositive
    floors to national discretion; choosing a floor here is a model setting.
    """
    parallel, short, long = BASEL_PARAMETERS[_currency(currency)]
    floor_rate = _floor(floor_rate)
    return [{
        "name": f"basel_{kind}", "kind": kind, "currency": currency,
        "family": BASEL_VERSION, "rule_version": BASEL_VERSION,
        "parallel_bps": parallel, "short_bps": short, "long_bps": long,
        "decay_years": 4., "floor_rate": floor_rate,
        "source": BASEL_SOURCE, "effective_date": "2026-01-01",
        "nii_prescribed": kind in ("parallel_up", "parallel_down"),
    } for kind in BASEL_KINDS]


def _axis(values, label: str) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"{label} must be a sequence")
    axis = np.array([finite_number(x, label, minimum=0) for x in values])
    if axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{label} needs at least two strictly increasing nonnegative values")
    return axis


def scenario_shocks(scenario: dict, tenors) -> np.ndarray:
    """Return raw bp shocks at model-year tenors, independent of curve endpoints."""
    if not isinstance(scenario, dict):
        raise ValueError("scenario must be an object")
    times = np.asarray([finite_number(t, "scenario tenor", minimum=0) for t in tenors])
    kind = scenario.get("kind")
    if scenario.get("family") == BASEL_VERSION:
        canonical = next((s for s in basel_scenarios(scenario.get("currency"))
                          if s["kind"] == kind), None)
        if canonical is None or scenario.get("rule_version") != BASEL_VERSION:
            raise ValueError("unknown Basel scenario or rule version")
        for key in ("parallel_bps", "short_bps", "long_bps", "decay_years"):
            if finite_number(scenario.get(key), key) != canonical[key]:
                raise ValueError("Basel parameters must match the declared 2026 currency table")
        short = canonical["short_bps"] * np.exp(-times / 4.)
        long = canonical["long_bps"] * (-np.expm1(-times / 4.))
        if kind.startswith("parallel"):
            shock = np.full(times.shape, canonical["parallel_bps"])
            return shock if kind.endswith("up") else -shock
        if kind.startswith("short"):
            return short if kind.endswith("up") else -short
        return -.65 * short + .9 * long if kind == "steepener" else .8 * short - .6 * long
    if kind == "parallel" and scenario.get("family", "model") == "model":
        return np.full(times.shape, finite_number(scenario.get("shock_bps"), "shock_bps"))
    if kind == "custom" and scenario.get("family", "model") == "model":
        anchors = _axis(scenario.get("tenors"), "scenario tenors")
        values = scenario.get("shocks_bps")
        if not isinstance(values, (list, tuple)) or len(values) != len(anchors):
            raise ValueError("custom shocks must align with scenario tenors")
        values = [finite_number(v, "custom shock") for v in values]
        return np.interp(times, anchors, values)
    raise ValueError("unknown scenario family or kind")


def _curves(discount_curve: DateCurve, projection_curve: DateCurve) -> None:
    if not isinstance(discount_curve, DateCurve) or not isinstance(projection_curve, DateCurve):
        raise ValueError("discount_curve and projection_curve must be DateCurve")
    if discount_curve.reference_date != projection_curve.reference_date:
        raise ValueError("discount and projection dates must agree")


def _paths(index_paths: dict, as_of) -> dict:
    if not isinstance(index_paths, dict):
        raise ValueError("index_paths must be an object")
    for name, rows in index_paths.items():
        if not isinstance(name, str) or not name.strip() or name == "curve" or not isinstance(rows, list) or not rows:
            raise ValueError("index paths need named nonempty lists")
        previous = None
        for row in rows:
            exact_keys(row, {"date", "rate"}, set(), "index path point")
            day = parse_date(row["date"])
            finite_number(row["rate"], "index projection rate")
            if day < as_of or (previous is not None and day <= previous):
                raise ValueError("projection path dates must increase and be on or after as_of")
            previous = day
    return copy.deepcopy(index_paths)


def apply_scenario(
    discount_curve: DateCurve, projection_curve: DateCurve, index_paths: dict,
    scenario: dict, *, index_policy: str = "fixed",
) -> dict:
    """Shock zero curves; keep explicit future-index paths fixed by declaration."""
    _curves(discount_curve, projection_curve)
    paths = _paths(index_paths, discount_curve.reference_date)
    if not isinstance(scenario, dict) or not isinstance(scenario.get("name"), str) or not scenario["name"].strip():
        raise ValueError("scenario requires a nonempty name")
    if index_policy != "fixed":
        raise ValueError("only explicit index_policy='fixed' is supported for curve stresses")
    target = scenario.get("target", "joint")
    if target not in ("discount", "projection", "joint"):
        raise ValueError("scenario target must be discount, projection or joint")
    floor_rate = _floor(scenario.get("floor_rate"))
    custom = scenario.get("kind") == "custom"
    metadata = {"name": scenario.get("name"), "definition": copy.deepcopy(scenario),
                "target": target, "index_policy": index_policy, "curves": {},
                "shock_application": ("custom knots inserted within curve coverage; shocked zero rates linearly interpolated"
                                      if custom else
                                      "shape sampled at native curve nodes; shocked zero rates linearly interpolated")}
    shifted = []
    for name, curve in (("discount", discount_curve), ("projection", projection_curve)):
        active = target in (name, "joint")
        if custom and active:
            curve = _key_rate_curve(curve, _axis(scenario.get("tenors"), "scenario tenors"))
        raw = scenario_shocks(scenario, curve.zero_curve.tenors)
        raw = raw if active else np.zeros_like(raw)
        rates = np.array(curve.zero_curve.rates)
        candidate = rates + raw * 1e-4
        floored = np.maximum(candidate, floor_rate) if active and floor_rate is not None else candidate
        effective = (floored - rates) * 1e4
        shifted.append(DateCurve(curve.reference_date, ZeroCurve(curve.zero_curve.tenors, tuple(floored))))
        metadata["curves"][name] = {
            "tenors": list(curve.zero_curve.tenors), "raw_shocks_bps": raw.tolist(),
            "effective_shocks_bps": effective.tolist(),
            "floor_applied": (floored != candidate).tolist(),
        }
    return {"discount_curve": shifted[0], "projection_curve": shifted[1],
            "index_paths": paths, "metadata": metadata}


def key_rate_weights(key_tenors, curve_tenors) -> np.ndarray:
    """Native-node by key-factor hat weights; flat end extension, row sums one."""
    keys = _axis(key_tenors, "key_tenors")
    native = np.asarray([finite_number(t, "curve tenor", minimum=0) for t in curve_tenors])
    return np.column_stack([np.interp(native, keys, np.eye(len(keys))[j]) for j in range(len(keys))])


def _key_rate_curve(curve: DateCurve, keys: np.ndarray) -> DateCurve:
    """Insert in-support hat breakpoints without changing the base zero curve.

    Both the base and the hat are piecewise linear. Their sum is represented
    exactly only on the union of their knots; sampling hats solely at native
    curve knots can remove a key factor entirely. Out-of-support keys do not
    extend the curve's valuation coverage.
    """
    native = np.asarray(curve.zero_curve.tenors)
    inside = keys[(keys >= native[0]) & (keys <= native[-1])]
    union = np.union1d(native, inside)
    rates = np.interp(union, native, curve.zero_curve.rates)
    return DateCurve(curve.reference_date, ZeroCurve(tuple(union), tuple(rates)))


def _call(evaluate: Callable, dc, pc, paths, mode) -> dict:
    result = evaluate(dc, pc, copy.deepcopy(paths), mode)
    if not isinstance(result, dict) or not isinstance(result.get("base"), dict):
        raise ValueError("evaluate must return an object containing base")
    base = result["base"]
    if not {"eve", "nii_12m", "asset_pv", "liability_pv"} <= base.keys():
        raise ValueError("evaluate base must include eve, nii_12m, asset_pv and liability_pv")
    return {key: finite_number(base[key], key) for key in ("eve", "nii_12m", "asset_pv", "liability_pv")}


def _measure_vector(evaluate, dc, pc, paths, mode) -> np.ndarray:
    base = _call(evaluate, dc, pc, paths, mode)
    return np.array([base["eve"], base["nii_12m"]])


def _bump(dc, pc, paths, scope, discount_shocks, projection_shocks):
    return (
        DateCurve(dc.reference_date, dc.zero_curve.shifted(discount_shocks))
        if scope in ("discount", "joint") else dc,
        DateCurve(pc.reference_date, pc.zero_curve.shifted(projection_shocks))
        if scope in ("projection", "joint") else pc,
        paths,
    )


def _local_risk(evaluate, dc, pc, paths, mode, keys, bump, scope) -> dict:
    dc, pc = _key_rate_curve(dc, keys), _key_rate_curve(pc, keys)
    discount_weights = key_rate_weights(keys, dc.zero_curve.tenors)
    projection_weights = key_rate_weights(keys, pc.zero_curve.tenors)
    sensitivities = []
    for j in range(len(keys)):
        plus = _bump(dc, pc, paths, scope, bump * discount_weights[:, j], bump * projection_weights[:, j])
        minus = _bump(dc, pc, paths, scope, -bump * discount_weights[:, j], -bump * projection_weights[:, j])
        sensitivities.append((_measure_vector(evaluate, *minus, mode)
                              - _measure_vector(evaluate, *plus, mode)) / (2 * bump))
    risk = np.asarray(sensitivities)
    plus = _bump(dc, pc, paths, scope, bump, bump)
    minus = _bump(dc, pc, paths, scope, -bump, -bump)
    parallel = (_measure_vector(evaluate, *minus, mode)
                - _measure_vector(evaluate, *plus, mode)) / (2 * bump)
    residual = risk.sum(axis=0) - parallel
    return {"eve_dv01": risk[:, 0].tolist(), "nii_dv01": risk[:, 1].tolist(),
            "parallel_eve_dv01": float(parallel[0]), "parallel_nii_dv01": float(parallel[1]),
            "eve_sum_residual": float(residual[0]), "nii_sum_residual": float(residual[1])}


def _risk_inputs(dc, pc, index_paths, key_tenors, bump_bps):
    _curves(dc, pc)
    paths = _paths(index_paths, dc.reference_date)
    keys = _axis(key_tenors, "key_tenors")
    bump = finite_number(bump_bps, "bump_bps", minimum=0)
    if bump == 0:
        raise ValueError("bump_bps must be strictly positive")
    return paths, keys, bump


def risk_report(
    evaluate: Callable, *, discount_curve: DateCurve, projection_curve: DateCurve,
    index_paths: dict, currency: str, key_tenors, bump_bps: float = 1.,
    behavior_modes=("fixed", "dynamic"), floor_rate=None, index_policy="fixed",
) -> dict:
    """EVE and 12m NII losses per +1bp, with separate independent path risk."""
    currency = _currency(currency)
    floor_rate = _floor(floor_rate)
    dc, pc = discount_curve, projection_curve
    paths, keys, bump = _risk_inputs(dc, pc, index_paths, key_tenors, bump_bps)
    if (not isinstance(behavior_modes, (tuple, list)) or not behavior_modes
            or any(mode not in BEHAVIOR_MODES for mode in behavior_modes)
            or len(set(behavior_modes)) != len(behavior_modes)):
        raise ValueError("behavior_modes must contain unique fixed/dynamic choices")
    scenarios = basel_scenarios(currency, floor_rate=floor_rate)
    modes = {}
    for mode in behavior_modes:
        base = _call(evaluate, dc, pc, paths, mode)
        risks = {scope: _local_risk(evaluate, dc, pc, paths, mode, keys, bump, scope)
                 for scope in ("discount", "projection", "joint")}
        path_risks = []
        for index in paths:
            shifted = []
            for sign in (-1, 1):
                current = copy.deepcopy(paths)
                for row in current[index]:
                    row["rate"] += sign * bump * 1e-4
                shifted.append(_measure_vector(evaluate, dc, pc, current, mode))
            exposure = (shifted[0] - shifted[1]) / (2 * bump)
            path_risks.append({"index": index, "eve_dv01": float(exposure[0]),
                               "nii_dv01": float(exposure[1]),
                               "scope": "all future projection path points including as_of anchor; historical fixings unchanged"})
        stressed = []
        for scenario in scenarios:
            inputs = apply_scenario(dc, pc, paths, scenario, index_policy=index_policy)
            measures = _call(evaluate, inputs["discount_curve"], inputs["projection_curve"],
                             inputs["index_paths"], mode)
            stressed.append({**inputs["metadata"], **measures,
                             "delta_eve": measures["eve"] - base["eve"],
                             "delta_nii": measures["nii_12m"] - base["nii_12m"],
                             "nii_prescribed": scenario["nii_prescribed"]})
        modes[mode] = {"base": base, **risks, "index_path": path_risks, "scenarios": stressed}
    return {
        "currency": currency, "key_tenors": keys.tolist(), "bump_bps": bump,
        "risk_unit": f"{currency}/bp", "sign": "positive means loss under an upward rate move",
        "coordinate": "continuous zero hats on native/key-knot union, original support preserved; not quote sensitivities",
        "behavior_definition": "fixed keeps runoff rates fixed but still transmits customer rates; dynamic additionally changes runoff",
        "index_policy": index_policy, "floor_rate": _floor(floor_rate),
        "method": "central difference; no floor for local risk; full revaluation for scenarios",
        "scope": "research application of SRP31 shock functions, not standardised regulatory measurement",
        "behavior_modes": modes,
    }


@dataclass(frozen=True)
class ModelHedge:
    name: str
    kind: str
    fixed_contract: object
    floating_contract: object
    floating_multiplier: float
    fixed_rate: float


def _leg_flows(contract, dc, pc, paths, *, interest_only=False):
    # Local import keeps the business engine free to call this module.
    from .alm import project_contract

    flows, _ = project_contract(contract, dc, dc.reference_date,
                               projection_curve=pc, index_paths=paths)
    return tuple(replace(flow, principal_amount=0.) for flow in flows) if interest_only else flows


def prepare_hedge_instruments(
    instrument_specs: list[dict], discount_curve: DateCurve, projection_curve: DateCurve,
    index_paths: dict,
) -> tuple[ModelHedge, ...]:
    """Lock model coupons, first fixings and funded-bond financing face at inception."""
    from .alm import ALMContract

    _curves(discount_curve, projection_curve)
    paths = _paths(index_paths, discount_curve.reference_date)
    if not isinstance(instrument_specs, list) or not instrument_specs:
        raise ValueError("instruments must be a nonempty list")
    names, result = set(), []
    for spec in instrument_specs:
        exact_keys(spec, {"name", "type", "maturity_date", "first_fixing"},
                   {"payment_months", "floating_payment_months", "reset_months", "calendar",
                    "day_count", "fixed_rate", "spread", "end_of_month"}, "hedge instrument")
        name, kind = spec["name"], spec["type"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("hedge names must be nonempty and unique")
        if kind not in ("bond", "swap"):
            raise ValueError("hedge type must be bond or swap")
        names.add(name)
        first_fixing = finite_number(spec["first_fixing"], "first_fixing")
        common = {"side": "asset", "notional": UNIT_NOTIONAL,
                  "start_date": discount_curve.reference_date,
                  "maturity_date": parse_date(spec["maturity_date"]),
                  "principal_profile": "bullet", "calendar": spec.get("calendar", "US_FED"),
                  "day_count": spec.get("day_count", "ACT/365F"),
                  "end_of_month": spec.get("end_of_month", False)}
        fixed = ALMContract(name=name + ":fixed", rate_type="fixed", fixed_rate=1.,
                            payment_months=spec.get("payment_months", 6), **common)
        floating_months = spec.get("floating_payment_months", 3)
        floating = ALMContract(
            name=name + ":floating", rate_type="floating", payment_months=floating_months,
            reset_months=spec.get("reset_months", floating_months), index="curve",
            historical_fixings={discount_curve.reference_date: first_fixing},
            spread=spec.get("spread", 0.), **common,
        )
        dc, pc = discount_curve, projection_curve
        fixed_unit = _leg_flows(fixed, dc, pc, paths)
        annuity = value_cashflows(tuple(replace(f, principal_amount=0.) for f in fixed_unit), dc, dc.reference_date)
        principal_pv = value_cashflows(tuple(replace(f, interest_amount=0.) for f in fixed_unit), dc, dc.reference_date)
        float_flows = _leg_flows(floating, dc, pc, paths, interest_only=kind == "swap")
        float_pv = value_cashflows(float_flows, dc, dc.reference_date)
        if annuity <= 0 or (kind == "bond" and float_pv <= 0):
            raise ValueError("hedge requires positive fixed annuity and funding PV")
        rate = spec.get("fixed_rate")
        if rate is None:
            rate = ((UNIT_NOTIONAL - principal_pv) if kind == "bond" else float_pv) / annuity
        rate = finite_number(rate, "hedge fixed_rate")
        fixed = replace(fixed, fixed_rate=rate)
        fixed_pv = value_cashflows(_leg_flows(fixed, dc, pc, paths, interest_only=kind == "swap"), dc, dc.reference_date)
        multiplier = 1. if kind == "swap" else fixed_pv / float_pv
        if multiplier <= 0:
            raise ValueError("bond funding face must be positive")
        result.append(ModelHedge(name, kind, fixed, floating, multiplier, rate))
    return tuple(result)


def value_model_hedge(instrument: ModelHedge, discount_curve, projection_curve, index_paths) -> dict:
    """A bond plus its funding leg, or receive-fixed/pay-floating interest-only IRS."""
    from .alm import _month_date

    dc, pc = discount_curve, projection_curve
    _curves(dc, pc)
    paths = _paths(index_paths, dc.reference_date)
    horizon = _month_date(dc.reference_date, 12)
    fixed = _leg_flows(instrument.fixed_contract, dc, pc, paths, interest_only=instrument.kind == "swap")
    floating = _leg_flows(instrument.floating_contract, dc, pc, paths, interest_only=instrument.kind == "swap")
    fixed_pv = value_cashflows(fixed, dc, dc.reference_date)
    floating_pv = instrument.floating_multiplier * value_cashflows(floating, dc, dc.reference_date)
    fixed_interest = interest_accrual(fixed, dc.reference_date, horizon)
    floating_interest = instrument.floating_multiplier * interest_accrual(floating, dc.reference_date, horizon)
    return {"name": instrument.name, "type": instrument.kind,
            "pv": finite_number(fixed_pv - floating_pv, "hedge PV"),
            "nii_12m": finite_number(fixed_interest - floating_interest, "hedge NII"),
            "fixed_leg_pv": fixed_pv, "floating_leg_pv": floating_pv,
            "fixed_interest_12m": fixed_interest, "floating_interest_12m": floating_interest,
            "unit_notional": UNIT_NOTIONAL, "floating_notional": UNIT_NOTIONAL * instrument.floating_multiplier,
            "fixed_rate": instrument.fixed_rate, "calendar": instrument.fixed_contract.calendar,
            "day_count": instrument.fixed_contract.day_count,
            "payment_months": instrument.fixed_contract.payment_months,
            "floating_payment_months": instrument.floating_contract.payment_months,
            "reset_months": instrument.floating_contract.reset_months,
            "first_fixing": instrument.floating_contract.historical_fixings[instrument.floating_contract.start_date]}


def _instrument_callback(instrument):
    def evaluate(dc, pc, paths, mode):
        value = value_model_hedge(instrument, dc, pc, paths)
        return {"base": {"eve": value["pv"], "nii_12m": value["nii_12m"],
                         "asset_pv": value["fixed_leg_pv"], "liability_pv": value["floating_leg_pv"]}}
    return evaluate


def _validation_scenarios(currency, floor_rate):
    return basel_scenarios(currency, floor_rate=floor_rate) + [
        {"name": f"model_basis_{target}_up_75bp", "kind": "parallel", "family": "model",
         "rule_version": "model_basis_v1", "shock_bps": 75., "target": target,
         "floor_rate": None, "nii_prescribed": False}
        for target in ("discount", "projection")
    ]


def hedge_report(
    evaluate: Callable, *, discount_curve: DateCurve, projection_curve: DateCurve,
    index_paths: dict, currency: str, key_tenors, instrument_specs: list[dict],
    settings: dict, bump_bps: float = 1., behavior_mode: str = "dynamic",
    joint_weights=(0., .25, .5, .75, 1.), validation_scenarios=None,
    floor_rate=None, index_policy="fixed", include_stress_design=False,
) -> dict:
    """Constrained EVE hedges and a normalized EVE/NII risk-weight grid.

    EVE/NII risk rows have separate unhedged L2 normalizers (at least 1 currency
    unit/bp). The joint grid optimizes sensitivities, not expected profit. Large
    validation shocks never enter the optimization. Bond columns include an
    explicit floating funding leg, whose inception face remains fixed in stress.
    """
    currency = _currency(currency)
    floor_rate = _floor(floor_rate)
    dc, pc = discount_curve, projection_curve
    paths, keys, bump = _risk_inputs(dc, pc, index_paths, key_tenors, bump_bps)
    if behavior_mode not in BEHAVIOR_MODES:
        raise ValueError("behavior_mode must be fixed or dynamic")
    if not isinstance(joint_weights, (list, tuple)) or len(joint_weights) < 2:
        raise ValueError("joint_weights must contain at least two weights")
    grid = [finite_number(w, "joint weight", minimum=0) for w in joint_weights]
    if any(w > 1 for w in grid) or len(set(grid)) != len(grid):
        raise ValueError("joint weights must be unique in [0,1]")
    grid.sort()
    if not isinstance(instrument_specs, list) or not all(isinstance(s, dict) for s in instrument_specs):
        raise ValueError("instrument_specs must be a list of instrument objects")
    calendar_name = "CN_IB" if currency == "CNY" else "US_FED"
    instrument_specs = [{"calendar": calendar_name, **s} for s in instrument_specs]
    instruments = prepare_hedge_instruments(instrument_specs, dc, pc, paths)
    base = _call(evaluate, dc, pc, paths, behavior_mode)
    if base["asset_pv"] <= 0:
        raise ValueError("hedging requires positive asset PV for cost normalization")
    book_risk = _local_risk(evaluate, dc, pc, paths, behavior_mode, keys, bump, "joint")
    instrument_risks = [_local_risk(_instrument_callback(h), dc, pc, paths, behavior_mode, keys, bump, "joint")
                        for h in instruments]
    base_tools = [value_model_hedge(h, dc, pc, paths) for h in instruments]
    if any(h.kind == "swap" and abs(value["pv"]) > 1e-6
           for h, value in zip(instruments, base_tools, strict=True)):
        raise ValueError("hedge comparison requires inception-par swaps; omit fixed_rate for par calibration")
    e = np.asarray(book_risk["eve_dv01"])
    n = np.asarray(book_risk["nii_dv01"])
    he = np.column_stack([r["eve_dv01"] for r in instrument_risks])
    hn = np.column_stack([r["nii_dv01"] for r in instrument_risks])
    tool_values = np.array([row["pv"] for row in base_tools])
    tool_nii = np.array([row["nii_12m"] for row in base_tools])
    parallel = np.array([r["parallel_eve_dv01"] for r in instrument_risks])
    common = {"asset_value": base["asset_pv"], "hedge_values": tool_values,
              "asset_parallel_dv01": book_risk["parallel_eve_dv01"],
              "hedge_parallel_dv01": parallel,
              "instrument_names": [h.name for h in instruments], "settings": settings}
    solutions = solve_hedges(asset_key_rate_dv01=e, hedge_key_rate_dv01=he, **common)
    eve_scale, nii_scale = max(float(np.linalg.norm(e)), 1.), max(float(np.linalg.norm(n)), 1.)
    joint = []
    for weight in grid:
        exposure = np.concatenate((np.sqrt(weight) * e / eve_scale, np.sqrt(1 - weight) * n / nii_scale))
        matrix = np.vstack((np.sqrt(weight) * he / eve_scale, np.sqrt(1 - weight) * hn / nii_scale))
        solution = solve_hedges(asset_key_rate_dv01=exposure, hedge_key_rate_dv01=matrix, **common)["methods"]["key_rate"]
        solution["normalized_joint_residual"] = solution.pop("residual_key_rate_dv01")
        solution.update(eve_weight=weight, nii_weight=1 - weight,
                        objective_risk_metric="normalized_eve_nii", risk_scale_unit="dimensionless")
        joint.append(solution)
    scenarios = _validation_scenarios(currency, floor_rate) if validation_scenarios is None else validation_scenarios
    if not isinstance(scenarios, (list, tuple)) or not scenarios:
        raise ValueError("validation_scenarios must be nonempty")
    stress_cache = []
    for scenario in scenarios:
        inputs = apply_scenario(dc, pc, paths, scenario, index_policy=index_policy)
        measures = _call(evaluate, inputs["discount_curve"], inputs["projection_curve"],
                         inputs["index_paths"], behavior_mode)
        tools = [value_model_hedge(h, inputs["discount_curve"], inputs["projection_curve"], inputs["index_paths"])
                 for h in instruments]
        stress_cache.append((inputs["metadata"], measures,
                             np.array([r["pv"] for r in tools]), np.array([r["nii_12m"] for r in tools])))

    def enrich(solution, joint_method=False):
        weights = np.array(solution["weights"])
        residual_eve, residual_nii = e + he @ weights, n + hn @ weights
        hedged_eve = base["eve"] + tool_values @ weights + solution["cash_position"]
        hedged_nii = base["nii_12m"] + tool_nii @ weights
        validation = []
        for metadata, measures, values, interest in stress_cache:
            eve = measures["eve"] + values @ weights + solution["cash_position"]
            nii = measures["nii_12m"] + interest @ weights
            validation.append({"name": metadata["name"], "eve": float(eve), "nii_12m": float(nii),
                               "delta_eve": float(eve - hedged_eve), "delta_nii": float(nii - hedged_nii),
                               "pnl_vs_unhedged_base_after_cost": float(eve - base["eve"])})
        solution.update(
            residual_key_rate_dv01=residual_eve.tolist(), residual_nii_dv01=residual_nii.tolist(),
            residual_nii_parallel_dv01=float(book_risk["parallel_nii_dv01"] + np.array(
                [r["parallel_nii_dv01"] for r in instrument_risks]) @ weights),
            eve_risk_l2=float(np.linalg.norm(residual_eve)), nii_risk_l2=float(np.linalg.norm(residual_nii)),
            base_eve_after_cost=float(hedged_eve), base_nii_12m=float(hedged_nii),
            incremental_base_nii=float(hedged_nii - base["nii_12m"]),
            validation=validation,
            validation_eve_rms=float(np.sqrt(np.mean([r["delta_eve"] ** 2 for r in validation]))),
            validation_nii_rms=float(np.sqrt(np.mean([r["delta_nii"] ** 2 for r in validation]))),
        )
        if not joint_method:
            solution["risk_scale_unit"] = f"{currency}/bp"
        return solution

    methods = {name: enrich(solution) for name, solution in solutions["methods"].items()}
    joint = [enrich(solution, True) for solution in joint]
    for candidate in joint:
        candidate["nondominated_in_grid"] = not any(
            other["eve_risk_l2"] <= candidate["eve_risk_l2"] + 1e-8
            and other["nii_risk_l2"] <= candidate["nii_risk_l2"] + 1e-8
            and (other["eve_risk_l2"] < candidate["eve_risk_l2"] - 1e-8
                 or other["nii_risk_l2"] < candidate["nii_risk_l2"] - 1e-8)
            for other in joint
        )
    design = {}
    if include_stress_design:
        design["stress_design"] = [
            {"name": metadata["name"], "book_eve": measures["eve"] - base["eve"],
             "book_nii": measures["nii_12m"] - base["nii_12m"],
             "tool_eve": (values - tool_values).tolist(), "tool_nii": (interest - tool_nii).tolist()}
            for metadata, measures, values, interest in stress_cache]
    return {
        **design,
        "currency": currency, "unit_notional": UNIT_NOTIONAL, "key_tenors": keys.tolist(),
        "bump_bps": bump, "behavior_mode": behavior_mode, "base": base,
        "risk_unit": f"{currency}/bp", "coordinate": "joint zero hats on native/key-knot union; index paths fixed",
        "instruments": base_tools, "book_risk": book_risk, "instrument_risks": instrument_risks,
        "risk_matrix_rank": solutions["risk_matrix_rank"], "condition_number": solutions["condition_number"],
        "methods": methods, "joint_grid": joint,
        "joint_normalizers": {"eve": eve_scale, "nii": nii_scale, "unit": f"{currency}/bp"},
        "validation_scenarios": [entry[0] for entry in stress_cache],
        "conventions": {
            "tools": "model proxies, not executable FR007 or other market instruments",
            "bond": "fixed bond plus floating funding; funding face set by base PV and frozen in stress",
            "swap": "inception-par only; positive unit receives fixed and pays floating; interest only; coupon and first fixing frozen",
            "cost": "one-off noninterest cost; cash offset fixed in instantaneous stress; funding-leg interest enters NII",
            "limits": "signed million-local-currency primary-leg notional; funding face disclosed separately",
            "joint": "grid minimizes normalized EVE/NII rate sensitivities, not expected income; validation shocks excluded from fitting",
            "behavior": "fixed means fixed runoff parameters with beta transmission; dynamic also adjusts runoff",
        },
    }
