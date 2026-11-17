"""Training-reference diagnostics, without inferring performance from drift."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = tuple(f"X{i}" for i in range(1, 24))
CATEGORICAL = ("X2", "X3", "X4", "X6", "X7", "X8", "X9", "X10", "X11")
MISSING = "__missing__"
EPSILON = 1e-6
THRESHOLDS = {"psi": 0.2, "total_variation": 0.1, "missing_rate_increase": 0.05}


def _inputs(frame: pd.DataFrame, probabilities) -> tuple[pd.DataFrame, np.ndarray]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("monitoring requires a nonempty DataFrame")
    if frame.columns.duplicated().any() or not set(FEATURES).issubset(frame.columns):
        raise ValueError("monitoring requires unique X1..X23 feature columns")
    try:
        values = frame.loc[:, FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
        prediction = np.asarray(probabilities, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("monitoring values must be numeric or missing") from exc
    if np.isinf(values.to_numpy()).any():
        raise ValueError("monitoring does not accept infinite feature values")
    if (prediction.shape != (len(frame),) or not np.isfinite(prediction).all()
            or (prediction < 0).any() or (prediction > 1).any()):
        raise ValueError("probabilities must match rows and be finite in [0, 1]")
    return values, prediction


def _categories(values: np.ndarray) -> list[str]:
    return [MISSING if np.isnan(value) else format(value, ".17g") for value in values]


def _counts(values: np.ndarray, edges: list[float]) -> list[int]:
    """Bins are (-inf, e0), [e0, e1), ..., [elast, inf), then missing."""
    observed = values[~np.isnan(values)]
    indices = np.searchsorted(edges, observed, side="right")
    counts = np.bincount(indices, minlength=len(edges) + 1).tolist()
    return [int(value) for value in counts] + [int(np.isnan(values).sum())]


def _psi(expected: list[int], observed: list[int]) -> float:
    a, b = np.asarray(expected, dtype=float), np.asarray(observed, dtype=float)
    if a.shape != b.shape or a.sum() <= 0 or b.sum() <= 0:
        raise ValueError("PSI requires compatible nonempty counts")
    a, b = np.maximum(a / a.sum(), EPSILON), np.maximum(b / b.sum(), EPSILON)
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def build_reference(frame: pd.DataFrame, probabilities) -> dict:
    """Build once from the training partition, never from a scored batch."""
    values, prediction = _inputs(frame, probabilities)
    features = {}
    for name in FEATURES:
        column = values[name].to_numpy()
        missing_rate = float(np.isnan(column).mean())
        if name in CATEGORICAL:
            counts = pd.Series(_categories(column)).value_counts().sort_index()
            features[name] = {
                "kind": "categorical", "missing_rate": missing_rate,
                "categories": {key: int(value) for key, value in counts.items()},
            }
        else:
            observed = column[~np.isnan(column)]
            if not len(observed):
                raise ValueError(f"training reference has no observed values for {name}")
            lower, upper = float(observed.min()), float(observed.max())
            quantiles = np.unique(np.quantile(observed, np.arange(1, 10) / 10))
            edges = [float(edge) for edge in quantiles if lower < edge < upper]
            features[name] = {
                "kind": "numeric", "missing_rate": missing_rate,
                "min": lower, "max": upper, "edges": edges,
                "counts": _counts(column, edges),
            }
    probability_edges = [i / 10 for i in range(1, 10)]
    return {
        "schema_version": 1, "source_partition": "train", "rows": len(frame),
        "features": features,
        "prediction": {"edges": probability_edges,
                       "counts": _counts(prediction, probability_edges),
                       "mean": float(prediction.mean())},
        "thresholds": dict(THRESHOLDS), "psi_probability_floor": EPSILON,
        "bin_convention": "left closed, right open; outer tails unbounded; missing is last",
    }


def monitor_batch(frame: pd.DataFrame, probabilities, reference: dict) -> dict:
    """Compare batch inputs/predictions; Y is deliberately never inspected."""
    values, prediction = _inputs(frame, probabilities)
    if (not isinstance(reference, dict) or reference.get("schema_version") != 1
            or reference.get("source_partition") != "train"
            or set(reference.get("features", {})) != set(FEATURES)):
        raise ValueError("unsupported training reference")
    diagnostics = []
    thresholds = reference["thresholds"]
    for name in FEATURES:
        ref, column = reference["features"][name], values[name].to_numpy()
        missing_rate = float(np.isnan(column).mean())
        row = {
            "feature": name, "kind": ref["kind"], "missing_rate": missing_rate,
            "reference_missing_rate": ref["missing_rate"],
            "missing_rate_increase": missing_rate - ref["missing_rate"],
            "psi": None, "total_variation": None, "unknown_count": 0,
            "out_of_range_count": 0, "alerts": [],
        }
        if row["missing_rate_increase"] >= thresholds["missing_rate_increase"]:
            row["alerts"].append("missing_rate_increase")
        if ref["kind"] == "categorical":
            counts = pd.Series(_categories(column)).value_counts().to_dict()
            categories = sorted(set(counts) | set(ref["categories"]))
            row["total_variation"] = float(sum(
                abs(counts.get(key, 0) / len(frame)
                    - ref["categories"].get(key, 0) / reference["rows"])
                for key in categories) / 2)
            row["unknown_count"] = int(sum(
                count for key, count in counts.items()
                if key != MISSING and key not in ref["categories"]))
            if row["total_variation"] >= thresholds["total_variation"]:
                row["alerts"].append("categorical_distribution_change")
            if row["unknown_count"]:
                row["alerts"].append("unknown_category")
        else:
            row["psi"] = _psi(ref["counts"], _counts(column, ref["edges"]))
            row["out_of_range_count"] = int(
                ((column < ref["min"]) | (column > ref["max"])).sum())
            if row["psi"] >= thresholds["psi"]:
                row["alerts"].append("numeric_distribution_change")
            if row["out_of_range_count"]:
                row["alerts"].append("outside_training_range")
        diagnostics.append(row)
    ref_prediction = reference["prediction"]
    prediction_counts = _counts(prediction, ref_prediction["edges"])
    prediction_psi = _psi(ref_prediction["counts"], prediction_counts)
    prediction_alerts = ["prediction_distribution_change"] if (
        prediction_psi >= thresholds["psi"]) else []
    return {
        "schema_version": 1, "task": "credit_monitor",
        "evidence_kind": frame.attrs.get("evidence_kind", "observed_batch"),
        "scenario": frame.attrs.get("scenario", "none"),
        "reference_rows": reference["rows"], "batch_rows": len(frame),
        "diagnostics": diagnostics,
        "prediction": {
            "mean": float(prediction.mean()), "reference_mean": ref_prediction["mean"],
            "mean_change": float(prediction.mean() - ref_prediction["mean"]),
            "psi": prediction_psi, "counts": prediction_counts,
            "reference_counts": ref_prediction["counts"], "edges": ref_prediction["edges"],
            "alerts": prediction_alerts,
        },
        "summary": {
            "feature_alert_count": sum(bool(row["alerts"]) for row in diagnostics),
            "unknown_category_count": sum(row["unknown_count"] for row in diagnostics),
            "out_of_range_count": sum(row["out_of_range_count"] for row in diagnostics),
            "missing_cell_count": int(values.isna().sum().sum()),
            "prediction_alert": bool(prediction_alerts),
        },
        "thresholds": dict(thresholds),
        "limitations": [
            "Thresholds are declared diagnostic settings, not validated bank alarm limits.",
            "Distribution changes do not establish performance deterioration or causality.",
            "Labels are not inspected; no online or out-of-time performance claim is made.",
            "Synthetic perturbations validate diagnostics only, not real drift detection.",
        ],
    }


def simulate_batch(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Deterministic perturbations; metadata stays attached to the returned copy."""
    if scenario not in ("none", "missing", "category", "shift", "combined"):
        raise ValueError("unknown credit monitoring scenario")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("simulation requires a nonempty DataFrame")
    result = frame.copy(deep=True)
    if scenario == "none":
        return result
    if not set(FEATURES).issubset(result.columns):
        raise ValueError("simulation requires X1..X23")
    affected = max(1, int(np.ceil(len(result) * 0.2)))
    if scenario in ("missing", "combined"):
        result["X1"] = result["X1"].astype(float)
        result.iloc[:affected, result.columns.get_loc("X1")] = np.nan
    if scenario in ("category", "combined"):
        result.iloc[:affected, result.columns.get_loc("X3")] = 999
    if scenario in ("shift", "combined"):
        result["X12"] = result["X12"].astype(float) + 1_000_000.0
    result.attrs.update(evidence_kind="synthetic_stress", scenario=scenario)
    return result
