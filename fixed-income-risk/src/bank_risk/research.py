"""Frozen, fixed-anchor historical shock study; never a trading backtest."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import load_config
from .core import Bond, ZeroCurve, batch_portfolio_values, portfolio_value
from .data import GSW_URL, _rates, _rows
from .hedging import optimize_hedges


def _keys(value: dict, expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} must contain exactly {sorted(expected)}")


def _integer(value, label: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _numbers(values, label: str, low: float, high: float = float("inf")) -> None:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    for v in values:
        if (isinstance(v, bool) or not isinstance(v, (int, float))
                or not np.isfinite(v) or not low <= v <= high):
            raise ValueError(f"{label} values must be finite in [{low}, {high}]")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicates")


def _iso(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("protocol dates must use YYYY-MM-DD")
    date.fromisoformat(value)
    return value


def validate_protocol(p: dict) -> dict:
    _keys(p, {"study_id", "portfolio_config", "portfolio_sha256", "data_sha256",
              "anchor_date", "splits", "reserved_from", "shrinkage_alphas", "bootstrap",
              "sensitivity", "benchmark"}, "research protocol")
    for key in ("study_id", "portfolio_config"):
        if not isinstance(p[key], str) or not p[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    for key in ("portfolio_sha256", "data_sha256"):
        if not isinstance(p[key], str) or not re.fullmatch("[0-9a-f]{64}", p[key]):
            raise ValueError(f"{key} must be a lowercase SHA-256")
    _keys(p["splits"], {"train", "validation", "test"}, "splits")
    previous_end = None
    for name in ("train", "validation", "test"):
        bounds = p["splits"][name]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError("split bounds must contain start and end")
        start, end = map(_iso, bounds)
        if start > end or (previous_end is not None and start <= previous_end):
            raise ValueError("splits must be ordered, non-overlapping date intervals")
        previous_end = end
    if not p["splits"]["train"][0] <= _iso(p["anchor_date"]) <= p["splits"]["train"][1]:
        raise ValueError("anchor must lie within train")
    if _iso(p["reserved_from"]) <= previous_end:
        raise ValueError("reserved interval must follow test")
    _numbers(p["shrinkage_alphas"], "shrinkage_alphas", 0, 1)
    _keys(p["bootstrap"], {"block_length", "resamples", "seed"}, "bootstrap")
    for key in ("block_length", "resamples"):
        _integer(p["bootstrap"][key], key)
    _integer(p["bootstrap"]["seed"], "bootstrap seed", 0)
    _keys(p["sensitivity"], {"gross_limits", "cost_bps"}, "sensitivity")
    for key in ("gross_limits", "cost_bps"):
        _numbers(p["sensitivity"][key], key, 0)
    b = p["benchmark"]
    _keys(b, {"portfolio_sizes", "scenario_count", "repetitions", "warmups", "seed",
              "atol", "rtol"}, "benchmark")
    _numbers(b["portfolio_sizes"], "portfolio_sizes", 1)
    for size in b["portfolio_sizes"]:
        _integer(size, "portfolio size")
    for key in ("scenario_count", "repetitions", "warmups"):
        _integer(b[key], key)
    _integer(b["seed"], "benchmark seed", 0)
    for key in ("atol", "rtol"):
        _numbers([b[key]], key, 0)
    return p


def scenario_sets(rows: dict, splits: dict) -> tuple[dict, dict]:
    """Pair raw rows before filtering, with disjoint exclusion counts per end-date split."""
    names = ("train", "validation", "test")
    reasons = ("cross_split", "non_weekday", "non_adjacent_weekday",
               "gap_over_four_days", "incomplete_curve")
    coverage = {name: {"candidate_pairs": 0, "retained_pairs": 0,
                       **dict.fromkeys(reasons, 0)} for name in names}
    result = {name: {"start_dates": [], "end_dates": [], "shocks_bps": []} for name in names}

    def split_for(day):
        return next((name for name in names if splits[name][0] <= day <= splits[name][1]), None)

    dates = sorted(rows)
    for start, end in zip(dates, dates[1:]):
        name = split_for(end)
        if name is None:
            continue
        counts = coverage[name]
        counts["candidate_pairs"] += 1
        reason = None
        if split_for(start) != name:
            reason = "cross_split"
        elif not np.is_busday(start) or not np.is_busday(end):
            reason = "non_weekday"
        elif np.busday_count(start, end) != 1:
            reason = "non_adjacent_weekday"
        elif (date.fromisoformat(end) - date.fromisoformat(start)).days > 4:
            reason = "gap_over_four_days"
        if reason is None:
            try:
                shock = (np.array(_rates(rows[end], end)) - _rates(rows[start], start)) * 10000
                if not np.all(np.isfinite(shock)):
                    raise ValueError("nonfinite shock")
            except ValueError:
                reason = "incomplete_curve"
        if reason is not None:
            counts[reason] += 1
            continue
        counts["retained_pairs"] += 1
        result[name]["start_dates"].append(start)
        result[name]["end_dates"].append(end)
        result[name]["shocks_bps"].append(shock)
    for name in names:
        result[name]["shocks_bps"] = np.asarray(result[name]["shocks_bps"], dtype=float).reshape(-1, 10)
    return result, coverage


def pnl_metrics(values: np.ndarray) -> dict:
    pnl = np.asarray(values, dtype=float)
    if pnl.ndim != 1 or len(pnl) == 0 or not np.all(np.isfinite(pnl)):
        raise ValueError("PnL must be a nonempty finite vector")
    losses = -pnl
    tail_count = math.ceil(0.05 * len(pnl))
    return {
        "count": len(pnl), "mean": float(pnl.mean()),
        "std": float(pnl.std(ddof=1)) if len(pnl) > 1 else None,
        "rms": float(np.sqrt(np.mean(pnl**2))),
        "loss_quantile_95": float(np.quantile(losses, 0.95, method="linear")),
        "tail_mean_loss_95": float(np.sort(losses)[-tail_count:].mean()),
    }


def paired_rms_comparisons(pnls: dict[str, np.ndarray], settings: dict) -> dict:
    """Non-circular moving blocks, common indices across methods, fixed positions."""
    n = len(pnls["parallel"])
    length = settings["block_length"]
    if length > n or length < 1:
        raise ValueError("block_length must lie between one and the scenario count")
    for values in pnls.values():
        if np.asarray(values).shape != (n,) or not np.all(np.isfinite(values)):
            raise ValueError("paired PnLs must be finite equal-length vectors")
    rng = np.random.default_rng(settings["seed"])
    candidates = ("covariance", "key_rate")
    differences = {name: [] for name in candidates}
    for _ in range(settings["resamples"]):
        starts = rng.integers(0, n - length + 1, size=math.ceil(n / length))
        indices = (starts[:, None] + np.arange(length)).ravel()[:n]
        baseline = np.sqrt(np.mean(pnls["parallel"][indices] ** 2))
        for name in candidates:
            differences[name].append(float(np.sqrt(np.mean(pnls[name][indices] ** 2)) - baseline))
    output = {}
    for name in candidates:
        interval = np.quantile(differences[name], [0.025, 0.975], method="linear")
        delta = pnl_metrics(pnls[name])["rms"] - pnl_metrics(pnls["parallel"])["rms"]
        output[f"{name}_vs_parallel"] = {
            "delta_rms": delta, "ci95": interval.tolist(),
            "lower_rms_supported": bool(interval[1] < 0),
            "primary": name == "covariance",
            "bootstrap": {**settings, "scheme": "non-circular moving blocks of retained scenarios",
                          "conditional_on": "fixed fitted covariance, selected alpha and hedge positions"},
        }
    return output


def _components(bonds, instruments, curve, shocks):
    columns = []
    for positions in (bonds, *([instrument] for instrument in instruments)):
        values = batch_portfolio_values(positions, curve, shocks)
        columns.append(values - portfolio_value(positions, curve))
    return np.column_stack(columns)


def _pnl(components: np.ndarray, method: dict) -> np.ndarray:
    return components[:, 0] + components[:, 1:] @ np.array(method["weights"])


def _results(components: np.ndarray, methods: dict) -> tuple[dict, dict]:
    pnls = {name: _pnl(components, item) for name, item in methods.items()}
    baseline_rms = pnl_metrics(pnls["parallel"])["rms"]
    output = {}
    for name, values in pnls.items():
        gross = pnl_metrics(values)
        output[name] = {
            "gross": gross, "net": pnl_metrics(values - methods[name]["cost"]),
            "rms_reduction_vs_parallel_pct": (
                100 * (1 - gross["rms"] / baseline_rms) if baseline_rms else None
            ),
        }
    return output, pnls


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_research(protocol_path: Path | str, data_path: Path | str) -> tuple[dict, dict]:
    """Train -> validation select -> test; return study and benchmark, no file writes."""
    from .benchmark import run_benchmark

    began = perf_counter()
    protocol_path, data_path = Path(protocol_path), Path(data_path)
    protocol_raw = protocol_path.read_bytes()
    protocol = validate_protocol(json.loads(protocol_raw))
    root = protocol_path.resolve().parent.parent
    portfolio_path = root / protocol["portfolio_config"]
    if _hash(portfolio_path) != protocol["portfolio_sha256"]:
        raise ValueError("portfolio SHA-256 differs from frozen protocol; no research was run")
    config = load_config(portfolio_path)
    raw = data_path.read_bytes()
    data_sha = hashlib.sha256(raw).hexdigest()
    if data_sha != protocol["data_sha256"]:
        raise ValueError("GSW SHA-256 differs from frozen protocol; do not silently accept a new vintage")
    rows = _rows(raw)
    anchor = protocol["anchor_date"]
    if anchor not in rows:
        raise ValueError("frozen anchor date is absent from source")
    curve = ZeroCurve(tuple(range(1, 11)), _rates(rows[anchor], anchor))
    datasets, coverage = scenario_sets(rows, protocol["splits"])
    minimums = {"train": max(2, protocol["benchmark"]["scenario_count"]), "validation": 1,
                "test": protocol["bootstrap"]["block_length"]}
    for name, minimum in minimums.items():
        if coverage[name]["retained_pairs"] < minimum:
            raise ValueError(f"{name} has too few retained scenarios (needs {minimum})")
    bonds = [Bond(**item) for item in config["bonds"]]
    instruments = [Bond(**item) for item in config["hedge_bonds"]]
    train = datasets["train"]["shocks_bps"]
    covariance = np.cov(train, rowvar=False, ddof=1)

    def shrunk(alpha):
        return (1 - alpha) * covariance + alpha * np.diag(np.diag(covariance))

    validation_components = _components(bonds, instruments, curve, datasets["validation"]["shocks_bps"])
    candidates, fitted = [], []
    for alpha in protocol["shrinkage_alphas"]:
        hedges = optimize_hedges(bonds, instruments, curve, config["hedging"],
                                 risk_covariance=shrunk(alpha))
        method = hedges["methods"]["covariance"]
        candidates.append({"alpha": alpha,
                           "validation_gross_rms": pnl_metrics(_pnl(validation_components, method))["rms"],
                           "weights": method["weights"]})
        fitted.append(hedges)
    # Python min preserves the first configured candidate on an exact tie.
    selected = min(range(len(candidates)), key=lambda i: candidates[i]["validation_gross_rms"])
    alpha, hedges = candidates[selected]["alpha"], fitted[selected]
    test = datasets["test"]
    components = _components(bonds, instruments, curve, test["shocks_bps"])
    main_results, pnls = _results(components, hedges["methods"])
    comparisons = paired_rms_comparisons(pnls, protocol["bootstrap"])
    years = np.array([day[:4] for day in test["end_dates"]])
    annual_results = {year: _results(components[years == year], hedges["methods"])[0]
                      for year in sorted(set(years))}
    sensitivity = []
    for gross_limit in protocol["sensitivity"]["gross_limits"]:
        for cost in protocol["sensitivity"]["cost_bps"]:
            settings = {**config["hedging"], "gross_limit": gross_limit, "cost_bps": cost}
            methods = optimize_hedges(bonds, instruments, curve, settings,
                                       risk_covariance=shrunk(alpha))["methods"]
            summary, _ = _results(components, methods)
            sensitivity.append({"gross_limit": gross_limit, "cost_bps": cost,
                                "per_instrument_limit": settings["per_instrument_limit"],
                                "methods": {name: {**summary[name], "weights": item["weights"],
                                                   "cost": item["cost"], "solver": item["solver"]}
                                            for name, item in methods.items()}})
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.name.encode())
        code.update(path.read_bytes())
    provenance = {"source": "gsw", "source_url": GSW_URL, "file_sha256": data_sha,
                  "path": str(data_path.resolve()), "vintage": "current revised file pinned by SHA-256",
                  "code_sha256": code.hexdigest(), "uv_lock_sha256": _hash(root / "uv.lock")}
    study = {
        "study_id": protocol["study_id"], "status": "completed",
        "protocol": protocol, "protocol_sha256": hashlib.sha256(protocol_raw).hexdigest(),
        "provenance": provenance,
        "anchor": {"date": anchor, "tenors": list(curve.tenors), "zero_rates": list(curve.rates),
                   "portfolio_value": portfolio_value(bonds, curve)},
        "coverage": coverage,
        "training": {"sample_count": len(train), "mean_shock_bps": train.mean(axis=0).tolist(),
                     "covariance_bps2": covariance.tolist(), "covariance_ddof": 1,
                     "shrink_target": "diagonal of training covariance"},
        "selection": {"criterion": "minimum validation full-revaluation gross PnL RMS; first alpha on exact tie",
                      "candidates": candidates, "selected_alpha": alpha},
        "hedges": hedges, "main_results": main_results, "comparisons": comparisons,
        "annual_results": annual_results, "sensitivity": sensitivity,
        "scenario_components": {
            "unit": "USD change in value at fixed anchor",
            "columns": ["start_date", "end_date", "asset_delta"] +
                       [f"{bond.name}_unit_delta" for bond in instruments],
            "rows": [[start, end, *values] for start, end, values in
                     zip(test["start_dates"], test["end_dates"], components.tolist(), strict=True)],
        },
        "limitations": [
            "当前修订版GSW拟合数据；不代表当时可得报价或实际可交易回测",
            f"固定{anchor}模型现金流，只迁移历史曲线冲击；不含持有期票息、老化或融资收益",
            f"工作日过滤不等于完整债券交易日历；每块为{protocol['bootstrap']['block_length']}条保留情景，可能跨过滤日期",
            "区间条件于已选参数及头寸，不包括训练估计/参数选择不确定性或未来保证",
            "净损益对各互斥情景扣一次建仓成本；不累加成历史总收益或总费用",
            f"{protocol['splits']['test'][0]}至{protocol['splits']['test'][1]}测试已用于本次评估，后续按结果改方法不得再称其未使用",
        ],
        "elapsed_seconds_excluding_benchmark": perf_counter() - began,
    }
    benchmark = run_benchmark(curve, train, protocol["benchmark"])
    if not benchmark["all_tolerances_passed"]:
        raise RuntimeError("batch/scalar benchmark failed frozen numerical tolerance; report not updated")
    benchmark["provenance"] = {"study_id": study["study_id"],
                               "protocol_sha256": study["protocol_sha256"],
                               "data_sha256": data_sha, "code_sha256": code.hexdigest(),
                               "shock_source": "first retained train scenarios only"}
    return study, benchmark
