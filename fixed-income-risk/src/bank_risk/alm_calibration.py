"""Monthly deposit observation validation, training-only fit and frozen forecasts.

Synthetic observations exercise this interface; they are not customer evidence.
Aggregate balances identify only a single-pool constant survival approximation,
not core/noncore composition, individual behaviour or a causal rate response.
"""

from __future__ import annotations

import calendar
import copy
import csv
import io
import math
from datetime import date, timedelta

import numpy as np

from .alm_behavior import _integer, _month_date, _probability
from .cashflows import exact_keys, finite_number
from .dated import parse_date

COLUMNS = (
    "product", "month", "reference_rate", "reference_available_at", "customer_rate",
    "opening_balance", "new_money", "runoff", "closing_balance", "available_at",
)
NUMERIC = ("reference_rate", "customer_rate", "opening_balance", "new_money", "runoff", "closing_balance")


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be nonempty text without surrounding whitespace")
    return value


def _month(value):
    if not isinstance(value, str) or len(value) != 7:
        raise ValueError("month must be YYYY-MM")
    day = parse_date(value + "-01")
    if day.strftime("%Y-%m") != value:
        raise ValueError("month must be YYYY-MM")
    return day


def _month_end(day):
    return date(day.year, day.month, calendar.monthrange(day.year, day.month)[1])


def _list(values, label, convert):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    result = [convert(v, label) for v in values]
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must contain unique values")
    return sorted(result)


def _lag(value, label):
    return _integer(value, label, 0, 12)


def _settings(config):
    exact_keys(config, {"study_name", "currency", "train_end", "as_of", "source", "fit", "sensitivity"},
               set(), "behavior validation")
    _text(config["study_name"], "study_name")
    if config["currency"] not in ("CNY", "USD"):
        raise ValueError("behavior validation currency must be CNY or USD")
    train_end, as_of = parse_date(config["train_end"]), parse_date(config["as_of"])
    if train_end != _month_end(train_end) or as_of <= train_end:
        raise ValueError("train_end must be month-end and precede as_of")
    fit = config["fit"]
    exact_keys(fit, {"lag_months", "beta_bounds", "min_train_months"}, set(), "fit")
    lags = _list(fit["lag_months"], "fit lag_months", _lag)
    bounds = fit["beta_bounds"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("beta_bounds must have two values")
    bounds = [_probability(v, "beta bound") for v in bounds]
    if bounds[0] >= bounds[1]:
        raise ValueError("beta_bounds must increase")
    minimum = _integer(fit["min_train_months"], "min_train_months", 3, 1200)
    sensitivity = config["sensitivity"]
    exact_keys(sensitivity, {"beta", "lag_months", "annual_runoff"}, set(), "sensitivity")
    grid = {"beta": _list(sensitivity["beta"], "sensitivity beta", _probability),
            "lag_months": _list(sensitivity["lag_months"], "sensitivity lag_months", _lag),
            "annual_runoff": _list(sensitivity["annual_runoff"], "sensitivity annual_runoff", _probability)}
    return train_end, as_of, lags, bounds, minimum, grid


def synthetic_observations(source: dict) -> list[dict]:
    """Deterministic, labelled observations; no file or hidden customer input."""
    exact_keys(source, {"kind", "description", "seed", "start_month", "months", "rate_noise_bps", "products"},
               set(), "synthetic source")
    if source["kind"] != "synthetic":
        raise ValueError("synthetic generator requires kind=synthetic")
    _text(source["description"], "source description")
    seed = _integer(source["seed"], "seed", 0, 2**32 - 1)
    start = _month(source["start_month"])
    months = _integer(source["months"], "months", 3, 1200)
    noise = finite_number(source["rate_noise_bps"], "rate_noise_bps", minimum=0) * 1e-4
    products = source["products"]
    if not isinstance(products, list) or not products:
        raise ValueError("synthetic products must be nonempty")
    rng = np.random.default_rng(seed)
    times = np.arange(months)
    references = .02 + .006 * np.sin(2 * np.pi * times / 18) + .003 * np.sin(2 * np.pi * times / 7)
    references += .002 * (times >= 20) - .004 * (times >= 44)
    names, rows = set(), []
    for product in products:
        exact_keys(product, {"name", "opening_balance", "monthly_new_money", "intercept", "beta",
                             "lag_months", "annual_runoff"}, set(), "synthetic product")
        name = _text(product["name"], "product name")
        if name in names:
            raise ValueError("synthetic product names must be unique")
        names.add(name)
        opening = finite_number(product["opening_balance"], "opening_balance", minimum=0)
        new_money = finite_number(product["monthly_new_money"], "monthly_new_money", minimum=0)
        intercept = finite_number(product["intercept"], "intercept")
        beta = _probability(product["beta"], "beta")
        lag = _lag(product["lag_months"], "lag_months")
        annual = _probability(product["annual_runoff"], "annual_runoff")
        if opening <= 0 or annual >= 1:
            raise ValueError("synthetic opening must be positive and annual_runoff < 1")
        for month in range(months):
            begin, end = _month_date(start, month), _month_date(start, month + 1)
            rate = intercept + beta * references[max(0, month - lag)] + rng.normal(0, noise)
            runoff = opening * (-math.expm1(math.log1p(-annual) * (end-begin).days / 365))
            closing = opening - runoff + new_money
            rows.append({"product": name, "month": begin.strftime("%Y-%m"),
                         "reference_rate": float(references[month]), "reference_available_at": begin.isoformat(),
                         "customer_rate": float(rate), "opening_balance": opening,
                         "new_money": new_money, "runoff": runoff, "closing_balance": closing,
                         "available_at": (end-timedelta(days=1)).isoformat()})
            opening = closing
    return rows


def _csv_rows(raw):
    if not isinstance(raw, bytes):
        raise ValueError("provided_csv requires raw bytes")
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        if reader.fieldnames is None or len(reader.fieldnames) != len(COLUMNS) or set(reader.fieldnames) != set(COLUMNS):
            raise ValueError(f"CSV requires exactly the columns {COLUMNS}")
        rows = list(reader)
        for number, row in enumerate(rows, start=2):
            if set(row) != set(COLUMNS) or any(value is None for value in row.values()):
                raise ValueError(f"CSV row {number} has missing or extra fields")
            for key in NUMERIC:
                row[key] = float(row[key])
        return rows
    except (UnicodeError, csv.Error, TypeError, ValueError) as exc:
        raise ValueError(f"invalid behavior observation CSV: {exc}") from exc


def validate_observations(rows: list[dict]) -> dict[str, list[dict]]:
    """Validate complete monthly pools and keep reporting availability explicit."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("observations must be a nonempty list")
    grouped = {}
    for record in rows:
        exact_keys(record, set(COLUMNS), set(), "observation")
        row = copy.deepcopy(record)
        product = _text(row["product"], "product")
        begin = _month(row["month"])
        end = _month_date(begin, 1)
        available, reference_available = parse_date(row["available_at"]), parse_date(row["reference_available_at"])
        if available < end-timedelta(days=1) or reference_available > begin:
            raise ValueError("outcome available_at must be at/after month-end; reference must be available at month-start")
        for key in NUMERIC:
            row[key] = finite_number(row[key], key, minimum=0 if key not in ("reference_rate", "customer_rate") else None)
        if row["opening_balance"] <= 0 or row["runoff"] >= row["opening_balance"]:
            raise ValueError("finite survival fit requires opening_balance > 0 and runoff < opening; separate terminal exits")
        residual = row["opening_balance"] + row["new_money"] - row["runoff"] - row["closing_balance"]
        if abs(residual) > 1e-7 + 1e-10 * row["opening_balance"]:
            raise ValueError("monthly balance conservation failed")
        row.update(_start=begin, _end=end, _available=available, _reference_available=reference_available)
        grouped.setdefault(product, []).append(row)
    for product, records in grouped.items():
        records.sort(key=lambda row: row["_start"])
        for previous, current in zip(records[:-1], records[1:]):
            if previous["_end"] != current["_start"]:
                raise ValueError(f"product {product}: months must be consecutive and unique")
            if not math.isclose(previous["closing_balance"], current["opening_balance"], rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError(f"product {product}: opening balance must equal preceding closing balance")
    return grouped


def _rate_fit(records, indices, lag, bounds, fixed_beta=None):
    x = np.array([records[i-lag]["reference_rate"] for i in indices])
    y = np.array([records[i]["customer_rate"] for i in indices])
    centered = x - x.mean()
    variance = float(centered @ centered)
    identified = variance > 1e-16
    slope = float(centered @ (y-y.mean()) / variance) if identified else 0.
    beta = float(np.clip(slope, *bounds)) if fixed_beta is None else fixed_beta
    intercept = float(y.mean() - beta*x.mean())
    return {"lag_months": lag, "beta": beta, "intercept": intercept,
            "beta_identified": identified, "train_rate_mse": float(np.mean((intercept+beta*x-y)**2))}


def _annual_runoff(records, indices):
    opening = np.array([records[i]["opening_balance"] for i in indices])
    fraction = np.array([records[i]["runoff"] for i in indices]) / opening
    years = np.array([(records[i]["_end"]-records[i]["_start"]).days / 365 for i in indices])
    hazard = -float(opening @ np.log1p(-fraction)) / float(opening @ years)
    return -math.expm1(-hazard)


def _rate_metrics(actual, forecast):
    error = (np.array(forecast)-np.array(actual)) * 1e4
    return {"rmse_bps": float(np.sqrt(np.mean(error**2))), "mae_bps": float(np.mean(np.abs(error)))}


def _runoff_metrics(actual, forecast, opening):
    error = np.array(forecast)-np.array(actual)
    return {"rmse_amount": float(np.sqrt(np.mean(error**2))), "mae_amount": float(np.mean(np.abs(error))),
            "opening_weighted_absolute_error": float(np.sum(np.abs(error)) / np.sum(opening))}


def _predicted_runoff(row, annual):
    years = (row["_end"]-row["_start"]).days / 365
    return row["opening_balance"] * (1-(1-annual)**years)


def analyze_behavior_validation(config: dict, raw: bytes | None = None) -> dict:
    """Fit each product using available training rows; never refit on validation."""
    train_end, as_of, lags, bounds, minimum, grid = _settings(config)
    source = config["source"]
    if not isinstance(source, dict):
        raise ValueError("source must be an object")
    if source.get("kind") == "synthetic":
        if raw is not None:
            raise ValueError("synthetic source does not accept external raw input")
        rows = synthetic_observations(source)
    elif source.get("kind") == "provided_csv":
        exact_keys(source, {"kind", "description"}, set(), "provided source")
        _text(source["description"], "source description")
        rows = _csv_rows(raw)
    else:
        raise ValueError("source kind must be synthetic or provided_csv")
    grouped = validate_observations(rows)
    result = {"schema_version": 1, "study_name": config["study_name"], "currency": config["currency"],
              "source": copy.deepcopy(source), "train_end": train_end.isoformat(), "as_of": as_of.isoformat(),
              "synthetic": source["kind"] == "synthetic", "observations": len(rows), "products": [],
              "conventions": {
                  "rates": "uncapped intercept + beta * lagged reference; decimal annual rates; references known at monthly origin",
                  "training": "common warmup=max(fit/sensitivity lags); only outcomes available by fixed training cutoff; bounded slope then refit intercept",
                  "selection": "minimum training MSE; numerical ties within 1e-18 use smallest lag; validation never selects parameters",
                  "validation": "frozen parameters, monthly one-step conditional forecasts; opening balance known at origin; no future reference prediction",
                  "availability": "monthly outcomes available no earlier than calendar month-end; date-only model allows same-day use, without intraday timing",
                  "survival": "single-pool constant annual survival from opening-weighted log retention over ACT/365F; new money enters at month-end",
                  "sensitivity": "predeclared alternatives evaluated separately; fitted model is never reselected from these scores",
              }, "limitations": [
                  "Synthetic observations demonstrate estimation and temporal mechanics, not real customer calibration or predictive validity.",
                  "Aggregate pools do not identify core/noncore mix, customer heterogeneity, causal beta or a dynamic spread-runoff response.",
                  "No clipping/floors/caps are estimated; flat reference rates do not identify beta or lag.",
                  "Zero opening balances and full terminal exits require a separate observation model and are rejected here.",
              ]}
    warmup = max(lags + grid["lag_months"])
    for product, records in sorted(grouped.items()):
        training = [i for i, row in enumerate(records) if i >= warmup
                    and row["_end"]-timedelta(days=1) <= train_end and row["_available"] <= train_end]
        validation = [i for i, row in enumerate(records) if row["_start"] > train_end
                      and row["_end"]-timedelta(days=1) <= as_of and row["_available"] <= as_of]
        if len(training) < minimum or not validation:
            raise ValueError(f"{product}: insufficient available training or validation months")
        candidates = [_rate_fit(records, training, lag, bounds) for lag in lags]
        best_error = min(candidate["train_rate_mse"] for candidate in candidates)
        selected = next(candidate for candidate in candidates if candidate["train_rate_mse"] <= best_error+1e-18)
        annual = _annual_runoff(records, training)
        fixed_rate = float(np.mean([records[i]["customer_rate"] for i in training]))
        forecasts = []
        for i in validation:
            row = records[i]
            history = [old for old in records[:i] if old["_available"] <= row["_start"]]
            if not history:
                raise ValueError(f"{product}: persistence baseline has no available history")
            prior = history[-1]
            prior_years = (prior["_end"]-prior["_start"]).days/365
            prior_annual = -math.expm1(math.log1p(-prior["runoff"]/prior["opening_balance"])/prior_years)
            forecasts.append({"month": row["month"], "forecast_origin": row["_start"].isoformat(),
                              "outcome_available_at": row["available_at"], "actual_rate": row["customer_rate"],
                              "fitted_rate": selected["intercept"] + selected["beta"]*records[i-selected["lag_months"]]["reference_rate"],
                              "train_mean_rate": fixed_rate, "persistence_rate": prior["customer_rate"],
                              "persistence_source_month": prior["month"], "opening_balance": row["opening_balance"],
                              "actual_runoff": row["runoff"], "fitted_runoff": _predicted_runoff(row, annual),
                              "persistence_runoff": _predicted_runoff(row, prior_annual)})
        actual_rate = [row["actual_rate"] for row in forecasts]
        actual_runoff = [row["actual_runoff"] for row in forecasts]
        opening = [row["opening_balance"] for row in forecasts]
        rate_scores = {method: _rate_metrics(actual_rate, [row[method+"_rate"] for row in forecasts])
                       for method in ("fitted", "train_mean", "persistence")}
        runoff_scores = {method: _runoff_metrics(actual_runoff, [row[method+"_runoff"] for row in forecasts], opening)
                         for method in ("fitted", "persistence")}
        rate_grid = []
        for lag in grid["lag_months"]:
            for beta in grid["beta"]:
                alternative = _rate_fit(records, training, lag, bounds, fixed_beta=beta)
                predictions = [alternative["intercept"]+beta*records[i-lag]["reference_rate"] for i in validation]
                rate_grid.append({"beta": beta, "lag_months": lag, "intercept": alternative["intercept"],
                                  **_rate_metrics(actual_rate, predictions)})
        runoff_grid = [{"annual_runoff": value,
                        **_runoff_metrics(actual_runoff, [_predicted_runoff(records[i], value) for i in validation], opening)}
                       for value in grid["annual_runoff"]]
        result["products"].append({"product": product, "train_months": len(training),
                                   "validation_months": len(validation),
                                   "train_first": records[training[0]]["month"], "train_last": records[training[-1]]["month"],
                                   "validation_first": records[validation[0]]["month"], "validation_last": records[validation[-1]]["month"],
                                   "training_unavailable_months": sum(row["_start"] <= train_end < row["_available"] for row in records),
                                   "fit": {**selected, "annual_runoff": annual}, "candidates": candidates,
                                   "rate_metrics": rate_scores, "runoff_metrics": runoff_scores,
                                   "predictions": forecasts, "rate_sensitivity": rate_grid,
                                   "runoff_sensitivity": runoff_grid})
    return result
