"""Chronologically held-out ALM mechanism study on synthetic cross sections.

Every observation date starts a fresh declared book. Historical model-zero
changes are fixed-book stresses, never realized trading returns. Full ALM
reports are transient: the canonical caller stores this compact study once.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict

from .alm import _month_date, analyze_alm
from .alm_market import build_fr007_curve
from .cashflows import exact_keys, finite_number
from .dated import parse_date

PROTOCOL = "alm-tradeoff-v1"
_BOOK_KEYS = {
    "asset_balance", "term_liability_balance", "nmd_balance", "term_liability_months",
    "fixed_asset_rate", "floating_asset_spread", "term_liability_rate", "initial_nmd_rate",
    "lag_months", "core_fraction", "core_runoff_annual", "noncore_runoff_annual",
    "terminal_months", "annual_prepayment", "annual_withdrawal", "withdrawal_interest_rate",
    "runoff_sensitivity_per_100bp", "borrowing_rate", "lending_rate",
    "fixed_renewal_spread", "liability_renewal_spread",
}


def _integer(value, label, minimum=0, maximum=1200):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer in {minimum}..{maximum}")
    return value


def _settings(config):
    exact_keys(config, {"study_id", "protocol_version", "development_dates", "evaluation_dates",
                        "history_changes", "structures", "betas", "book", "key_tenors",
                        "joint_weights", "hedge_settings", "bump_bps", "tradeoff_fraction"},
               {"market_data"}, "ALM study config")
    if config["protocol_version"] != PROTOCOL:
        raise ValueError("unknown ALM study protocol_version")
    if not isinstance(config["study_id"], str) or not config["study_id"].strip():
        raise ValueError("study_id must be nonempty text")
    for field in ("development_dates", "evaluation_dates"):
        dates = config[field]
        if not isinstance(dates, list) or not dates:
            raise ValueError(f"{field} must be a nonempty chronological list")
        parsed = [parse_date(value) for value in dates]
        if parsed != sorted(set(parsed)):
            raise ValueError(f"{field} must be unique and chronological")
    if config["development_dates"][-1] >= config["evaluation_dates"][0]:
        raise ValueError("development dates must end strictly before evaluation dates")
    _integer(config["history_changes"], "history_changes", 1, 60)
    structures = config["structures"]
    if not isinstance(structures, list) or not structures:
        raise ValueError("structures must be a nonempty list")
    names = set()
    for row in structures:
        exact_keys(row, {"name", "fixed_asset_fraction", "asset_months"}, set(), "study structure")
        if not isinstance(row["name"], str) or not row["name"] or row["name"] in names:
            raise ValueError("structure names must be unique nonempty text")
        names.add(row["name"])
        fraction = finite_number(row["fixed_asset_fraction"], "fixed_asset_fraction", minimum=0)
        if not 0 < fraction < 1:
            raise ValueError("fixed_asset_fraction must be strictly between zero and one")
        months = _integer(row["asset_months"], "asset_months", 12, 108)
        if months % 12:
            raise ValueError("asset_months must be divisible by twelve")
    for field in ("betas", "joint_weights"):
        values = config[field]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"{field} must contain unique numbers")
        if any(not 0 <= finite_number(value, field) <= 1 for value in values):
            raise ValueError(f"{field} values must be in [0,1]")
    if len(config["joint_weights"]) < 2:
        raise ValueError("joint_weights requires at least two candidates")
    finite_number(config["bump_bps"], "bump_bps", minimum=0)
    if config["bump_bps"] <= 0:
        raise ValueError("bump_bps must be positive")
    threshold = finite_number(config["tradeoff_fraction"], "tradeoff_fraction", minimum=0)
    if threshold >= 1:
        raise ValueError("tradeoff_fraction must be below one")
    exact_keys(config["book"], _BOOK_KEYS, set(), "study book")
    for name, value in config["book"].items():
        finite_number(value, name)
    for name in ("asset_balance", "term_liability_balance", "nmd_balance"):
        if config["book"][name] <= 0:
            raise ValueError(f"{name} must be positive")
    months = _integer(config["book"]["term_liability_months"], "term_liability_months", 12, 108)
    if months % 12:
        raise ValueError("term_liability_months must be divisible by twelve")
    return copy.deepcopy(config)


def _past_market(market, as_of, changes):
    if not isinstance(market, dict) or not {"fr007", "lpr", "sha256", "source_metadata"} <= market.keys():
        raise ValueError("study requires parsed and verified CFETS market input")
    if as_of not in market["fr007"]:
        raise ValueError(f"study exact observation date is absent: {as_of}")
    dates = [day for day in sorted(market["fr007"]) if day <= as_of][-(changes + 1):]
    if len(dates) < 2:
        raise ValueError(f"study requires at least two observed dates through {as_of}")
    lpr = {day: rates for day, rates in market["lpr"].items() if day <= as_of}
    if not lpr:
        raise ValueError(f"no available LPR publication through {as_of}")
    return {**market, "fr007": {day: market["fr007"][day] for day in dates}, "lpr": lpr}


def _book(config, as_of, structure, beta, market):
    """Fresh model contracts avoid inventing historical customer balances/fixings."""
    day, assumptions = parse_date(as_of), config["book"]
    curve, _ = build_fr007_curve(as_of, market["fr007"][as_of])
    end = _month_date(day, 3)
    first_forward = (1 / curve.discount_date(end) - 1) / ((end - day).days / 365)
    publication = max(market["lpr"])
    lpr = market["lpr"][publication]["LPR1Y"]
    fraction = structure["fixed_asset_fraction"]

    def contract(name, side, notional, months, rate_type, **extra):
        return {"name": name, "side": side, "notional": notional, "start_date": as_of,
                "maturity_date": _month_date(day, months).isoformat(), "payment_months": 3,
                "principal_profile": "bullet", "rate_type": rate_type,
                "calendar": "CN_IB", "day_count": "ACT/365F", **extra}

    contracts = [
        contract("fixed_assets", "asset", assumptions["asset_balance"] * fraction,
                 structure["asset_months"], "fixed", fixed_rate=assumptions["fixed_asset_rate"],
                 annual_prepayment=assumptions["annual_prepayment"]),
        contract("LPR_assets", "asset", assumptions["asset_balance"] * (1 - fraction),
                 structure["asset_months"], "floating", index="LPR1Y", reset_months=12,
                 spread=assumptions["floating_asset_spread"], historical_fixings={as_of: lpr},
                 principal_profile="equal_principal"),
        contract("term_funding", "liability", assumptions["term_liability_balance"],
                 assumptions["term_liability_months"], "fixed", fixed_rate=assumptions["term_liability_rate"],
                 annual_withdrawal=assumptions["annual_withdrawal"],
                 withdrawal_interest_rate=assumptions["withdrawal_interest_rate"]),
    ]
    nmd = {"name": "retail_NMD", "balance": assumptions["nmd_balance"], "beta": beta,
           "initial_rate": assumptions["initial_nmd_rate"], "initial_reference_rate": first_forward,
           "calendar": "CN_IB", "day_count": "ACT/365F", "rate_floor": 0., "rate_cap": .04,
           **{key: assumptions[key] for key in ("lag_months", "core_fraction", "core_runoff_annual",
                                                "noncore_runoff_annual", "terminal_months",
                                                "runoff_sensitivity_per_100bp")}}
    instruments = [{"name": f"model_{kind}_{years}y", "type": kind,
                    "maturity_date": _month_date(day, years * 12).isoformat(),
                    "first_fixing": first_forward, "calendar": "CN_IB", "day_count": "ACT/365F",
                    **({"fixed_rate": .025} if kind == "bond" else {})}
                   for kind, years in (("bond", 2), ("swap", 3), ("swap", 5))]
    return {
        "book_name": f"study {structure['name']} beta={beta}", "currency": "CNY", "as_of": as_of,
        "scenario_set": "model_v2", "behavior_mode": "dynamic", "contracts": contracts,
        "curve": {"source": "synthetic", "description": "Required schema field; official binding replaces it",
                  "tenors": [1 / 365, 10.], "rates": [.02, .02]},
        "market_data": {"observation_date": as_of, "include_history": True},
        "index_paths": {"LPR1Y": [{"date": as_of, "rate": lpr}]},
        "non_maturity_deposits": [nmd],
        "balance_sheet": {"mode": "constant", "borrowing_rate": assumptions["borrowing_rate"],
                          "lending_rate": assumptions["lending_rate"],
                          "renewal_spreads": {"fixed_assets": assumptions["fixed_renewal_spread"],
                                              "term_funding": assumptions["liability_renewal_spread"]}},
        "risk": {"key_tenors": config["key_tenors"], "bump_bps": config["bump_bps"],
                 "nii_basis": "constant", "behavior_modes": ["dynamic"], "floor_rate": None},
        "hedging": {"instruments": instruments, "settings": config["hedge_settings"],
                    "joint_weights": config["joint_weights"]},
    }, publication


def _stress_group(name):
    if name.startswith("basel_"):
        return "standard"
    if name.startswith("historical_"):
        return "historical"
    if "basis" in name:
        return "basis"
    raise ValueError(f"unclassified study validation scenario: {name}")


def _stress_metrics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[_stress_group(row["name"])].append(row)
    metrics = {}
    for group in ("standard", "basis", "historical"):
        samples = grouped[group]
        if not samples:
            raise ValueError(f"study requires {group} validation stresses")
        record = {"count": len(samples)}
        for metric in ("eve", "nii"):
            values = [finite_number(row[f"delta_{metric}"], metric) for row in samples]
            record[f"{metric}_rms"] = math.sqrt(math.fsum(value * value for value in values) / len(values))
            record[f"{metric}_mean_absolute"] = math.fsum(abs(value) for value in values) / len(values)
            record[f"{metric}_maximum_loss"] = max(0., -min(values))
        metrics[group] = record
    return metrics


def _summarize(result, config):
    hedge = result["hedging"]
    solutions = [(name, None, row) for name, row in hedge["methods"].items()]
    solutions += [(f"joint:{row['eve_weight']}", row["eve_weight"], row) for row in hedge["joint_grid"]]
    summaries = []
    for name, weight, row in solutions:
        summaries.append({"method": name, "eve_weight": weight,
                          "cost": row["cost"], "gross_notional": row["gross_notional"],
                          "weights": row["weights"], "base_eve_after_cost": row["base_eve_after_cost"],
                          "base_nii_12m": row["base_nii_12m"], "eve_risk_l2": row["eve_risk_l2"],
                          "nii_risk_l2": row["nii_risk_l2"], "groups": _stress_metrics(row["validation"])})
    none = next(row for row in summaries if row["method"] == "none")
    for row in summaries:
        for group, metrics in row["groups"].items():
            baseline = none["groups"][group]
            for metric in ("eve", "nii"):
                metrics[f"{metric}_rms_change_fraction"] = (
                    metrics[f"{metric}_rms"] - baseline[f"{metric}_rms"]
                ) / max(baseline[f"{metric}_rms"], 1.)
            threshold = config["tradeoff_fraction"]
            metrics["eve_improves_nii_worsens"] = (
                metrics["eve_rms_change_fraction"] <= -threshold
                and metrics["nii_rms_change_fraction"] >= threshold
            )
        standard, baseline = row["groups"]["standard"], none["groups"]["standard"]
        row["development_score"] = .5 * (
            standard["eve_rms"] / max(baseline["eve_rms"], 1.)
            + standard["nii_rms"] / max(baseline["nii_rms"], 1.)
        ) + row["cost"] / result["base"]["asset_pv"]
    return summaries


def _choose_weight(cases, weights):
    development = [row for row in cases if row["split"] == "development"]
    if not development:
        raise ValueError("joint-weight selection requires development cases")
    scores = []
    for weight in sorted(weights):
        values = [method["development_score"] for row in development for method in row["methods"]
                  if method["eve_weight"] == weight]
        if len(values) != len(development):
            raise ValueError("development joint grid is incomplete")
        scores.append({"eve_weight": weight, "mean_development_score": math.fsum(values) / len(values),
                       "development_case_count": len(values)})
    selected = min(scores, key=lambda row: (row["mean_development_score"], row["eve_weight"]))
    return selected["eve_weight"], scores


def _aggregate(cases, chosen):
    groups = defaultdict(list)
    for case in cases:
        for row in case["methods"]:
            if row["eve_weight"] is not None and row["eve_weight"] != chosen:
                continue
            label = "selected_joint" if row["eve_weight"] is not None else row["method"]
            for group, metrics in row["groups"].items():
                groups[(case["split"], label, group)].append((row, metrics))
    result = []
    for (split, method, group), rows in sorted(groups.items()):
        result.append({"split": split, "method": method, "scenario_group": group,
                       "case_count": len(rows), "scenario_count": sum(metrics["count"] for _, metrics in rows),
                       "mean_cost": math.fsum(row["cost"] for row, _ in rows) / len(rows),
                       "mean_gross_notional": math.fsum(row["gross_notional"] for row, _ in rows) / len(rows),
                       "mean_case_eve_rms": math.fsum(metrics["eve_rms"] for _, metrics in rows) / len(rows),
                       "mean_case_nii_rms": math.fsum(metrics["nii_rms"] for _, metrics in rows) / len(rows),
                       "tradeoff_case_count": sum(metrics["eve_improves_nii_worsens"] for _, metrics in rows)})
    return result


def run_alm_study(config: dict, market: dict) -> dict:
    """Execute a frozen grid and choose a single joint weight on earlier dates."""
    settings = _settings(config)
    # Validate every requested date before any potentially expensive calculation.
    snapshots = {day: _past_market(market, day, settings["history_changes"])
                 for day in settings["development_dates"] + settings["evaluation_dates"]}
    cases = []
    for split in ("development", "evaluation"):
        for day in settings[f"{split}_dates"]:
            snapshot = snapshots[day]
            for structure in settings["structures"]:
                for beta in settings["betas"]:
                    book, publication = _book(settings, day, structure, beta, snapshot)
                    result = analyze_alm(book, market=snapshot)
                    cases.append({"split": split, "as_of": day, "structure": structure["name"],
                                  "fixed_asset_fraction": structure["fixed_asset_fraction"],
                                  "asset_months": structure["asset_months"], "beta": beta,
                                  "historical_observation_dates": sorted(snapshot["fr007"]),
                                  "lpr_publication_date": publication,
                                  "base_eve": result["base"]["eve"], "runoff_nii": result["base"]["nii_12m"],
                                  "operating_nii": result["operating"]["nii_12m"],
                                  "asset_pv": result["base"]["asset_pv"],
                                  "methods": _summarize(result, settings)})
    chosen, scores = _choose_weight(cases, settings["joint_weights"])
    failures = [{"as_of": row["as_of"], "structure": row["structure"], "beta": row["beta"],
                 "method": method["method"], "scenario_group": group,
                 "eve_rms_change_fraction": metrics["eve_rms_change_fraction"],
                 "nii_rms_change_fraction": metrics["nii_rms_change_fraction"]}
                for row in cases if row["split"] == "evaluation" for method in row["methods"]
                if method["eve_weight"] is None or method["eve_weight"] == chosen
                for group, metrics in method["groups"].items() if metrics["eve_improves_nii_worsens"]]
    return {
        "schema_version": 1, "study_id": settings["study_id"], "protocol_version": PROTOCOL,
        "currency": "CNY", "market_sha256": market["sha256"],
        "development_dates": settings["development_dates"], "evaluation_dates": settings["evaluation_dates"],
        "case_count": len(cases), "selected_joint_eve_weight": chosen, "selection": scores,
        "aggregate": _aggregate(cases, chosen), "cases": cases, "evaluation_tradeoff_cases": failures,
        "conventions": {
            "nii_basis": "constant-balance operating NII for all method risks, stress metrics and selection; runoff base reported separately",
            "contracts": "fixed assets quarterly bullet; LPR1Y assets annual reset, quarterly equal principal; term funding quarterly bullet",
            "structure_interpretation": "structures jointly vary rate type, index, reset and amortization; no isolated duration/type causal effect",
            "shared_defaults": "NMD floor/cap 0%/4%; 2Y 2.5%-coupon funded bond and 3Y/5Y par swaps across all cases",
            "population": "fresh synthetic cross-sectional books at each exact observation; not actual bank positions",
            "market": "CFETS model zero curves and published LPR; snapshot never consumes observations after as_of",
            "fixings": "LPR latest publication at/before as_of; future LPR flat at that value by assumption; tool first fixing is synthetic as_of 3m forward",
            "history": "at most history_changes adjacent observed changes through as_of; fixed-book stresses, not returns",
            "selection": "one global joint weight chosen using only development standard-stress score; ties use ascending weight",
            "score": "0.5*(EVE RMS/max(none EVE RMS,1 CNY)+NII RMS/max(none NII RMS,1 CNY))+cost/asset PV",
            "evaluation": "later dates never select weights; standard, basis and historical groups reported separately",
            "aggregation": "equal mean across date/structure/beta cases of each case RMS; not pooled RMS or probability-weighted risk",
            "tradeoff": f"EVE RMS decreases and NII RMS increases each by at least {settings['tradeoff_fraction']:.6g}; baseline denominator floor 1 CNY",
            "behavior": "dynamic synthetic NMD; beta grid, other behavior parameters fixed; no customer calibration",
            "limits": "model proxy tools, fixed cost/budget assumptions, no significance or realized-profit claim",
        },
    }
