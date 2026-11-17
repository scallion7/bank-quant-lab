"""Frozen static credit evaluation and complete, calibrated batch scoring.

The four disjoint partitions have separate roles. Nothing fitted or selected
here uses test labels, and test predictions are made only after selection.
"""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .artifacts import load_bundle, save_bundle
from .config import CATEGORICAL, FEATURES, validate_config

NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]


def _inputs(frame: pd.DataFrame, *, labels: bool = False) -> pd.DataFrame:
    required = {"ID", *FEATURES, *(["Y"] if labels else [])}
    if not required.issubset(frame.columns) or frame.columns.duplicated().any():
        raise ValueError("credit input must contain unique ID and X1..X23 columns")
    if frame.empty or frame["ID"].isna().any() or frame["ID"].duplicated().any():
        raise ValueError("credit batch must have nonempty, unique, nonmissing IDs")
    identifiers = pd.to_numeric(frame["ID"], errors="raise").to_numpy(dtype=float)
    if (not np.isfinite(identifiers).all() or (identifiers <= 0).any()
            or not np.equal(identifiers, np.floor(identifiers)).all()):
        raise ValueError("credit IDs must be positive finite integers")
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if np.isinf(x.to_numpy(dtype=float)).any():
        raise ValueError("credit features must not contain infinite values")
    if x[CATEGORICAL].isna().any().any():
        raise ValueError("categorical credit features must not be missing")
    categories = x[CATEGORICAL].to_numpy(dtype=float)
    if not np.equal(categories, np.floor(categories)).all():
        raise ValueError("categorical credit features must be integer codes")
    if labels:
        if x.isna().any().any() or not frame["Y"].isin([0, 1]).all():
            raise ValueError("training requires complete features and binary labels")
    return x


def _pipeline(family: str, parameter: float | int, config: dict) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], remainder="drop")
    if family == "logistic":
        model = LogisticRegression(C=parameter, max_iter=2000, solver="lbfgs",
                                   random_state=config["seed"])
    else:
        settings = config["models"]
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=parameter, max_iter=settings["hgb_max_iter"],
            learning_rate=settings["hgb_learning_rate"],
            min_samples_leaf=settings["hgb_min_samples_leaf"],
            early_stopping=False, random_state=config["seed"],
        )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def probability_metrics(y, probabilities, *, bins: int = 10, cost_ratios=(1, 5, 10)) -> dict:
    """Metrics with explicit undefined ranking behavior and fixed-width bins."""
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or len(y) == 0 or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError("metrics require equally sized binary labels and finite probabilities")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("calibration bins must be a positive integer")
    if any(not np.isfinite(ratio) or ratio <= 0 for ratio in cost_ratios):
        raise ValueError("cost ratios must be positive and finite")
    y = y.astype(int)
    event_count = int(y.sum())
    result = {"count": len(y), "event_count": event_count,
              "event_rate": float(y.mean()), "brier": float(brier_score_loss(y, p)),
              "log_loss": float(log_loss(y, p, labels=[0, 1])), "undefined_reasons": {}}
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        result.update(roc_auc=float(roc_auc_score(y, p)),
                      average_precision=float(average_precision_score(y, p)),
                      ks=float(np.max(tpr - fpr)))
    else:
        for name in ("roc_auc", "average_precision", "ks"):
            result[name] = None
            result["undefined_reasons"][name] = "both label classes are required"
    bin_indices = np.minimum((p * bins).astype(int), bins - 1)
    result["calibration_bins"] = []
    for index in range(bins):
        mask = bin_indices == index
        result["calibration_bins"].append({
            "lower": index / bins, "upper": (index + 1) / bins,
            "count": int(mask.sum()),
            "mean_probability": float(p[mask].mean()) if mask.any() else None,
            "event_rate": float(y[mask].mean()) if mask.any() else None,
        })
    result["cost_scenarios"] = []
    for ratio in cost_ratios:
        threshold = 1 / (1 + ratio)
        positive = p >= threshold
        tp = int(np.sum(positive & (y == 1)))
        fp = int(np.sum(positive & (y == 0)))
        tn = int(np.sum(~positive & (y == 0)))
        fn = int(np.sum(~positive & (y == 1)))
        result["cost_scenarios"].append({
            "false_negative_cost_ratio": ratio, "threshold": threshold,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "cost_per_record": float((fp + ratio * fn) / len(y)),
        })
    return result


def paired_brier_bootstrap(y, candidate, baseline, groups, *, resamples: int, seed: int) -> dict:
    """Resample complete feature groups, pairing predictions on identical rows."""
    y = np.asarray(y)
    delta = np.square(np.asarray(candidate) - y) - np.square(np.asarray(baseline) - y)
    names, inverse = np.unique(groups, return_inverse=True)
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for index in range(resamples):
        selected = rng.integers(0, len(names), len(names))
        draws[index] = totals[selected].sum() / counts[selected].sum()
    return {"metric": "candidate_minus_baseline_brier", "delta": float(delta.mean()),
            "ci95": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
            "resamples": resamples, "seed": seed, "group_count": len(names),
            "unit": "identical raw-feature group",
            "scope": "conditional on fitted models and this static held-out sample"}


def _subgroups(frame: pd.DataFrame, p, settings: dict) -> list:
    rows = []
    # Descriptive checks only, never used to select a feature, model or threshold.
    for feature in ("X2", "X3", "X4"):
        for value in sorted(frame[feature].unique()):
            mask = (frame[feature] == value).to_numpy()
            metrics = probability_metrics(frame.loc[mask, "Y"], np.asarray(p)[mask],
                                          bins=settings["bins"], cost_ratios=[])
            rows.append({"group": feature, "value": float(value),
                         **{key: metrics[key] for key in
                            ("count", "event_count", "event_rate", "brier", "roc_auc",
                             "average_precision")},
                         "undefined_reasons": {
                             key: value for key, value in metrics["undefined_reasons"].items()
                             if key in {"roc_auc", "average_precision"}}})
    return rows


def _fit_candidate(family, values, x_train, y_train, x_tune, y_tune, config):
    best, trials = None, []
    for parameter in values:
        pipeline = _pipeline(family, parameter, config)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(x_train, y_train)
        brier = float(brier_score_loss(y_tune, pipeline.predict_proba(x_tune)[:, 1]))
        trials.append({"parameter": parameter, "tune_brier": brier})
        if best is None or brier < best[0]:
            best = (brier, parameter, pipeline)
    return best, trials


def train_model(frame: pd.DataFrame, config: dict, artifact_dir: str | Path) -> dict:
    """Fit development partitions, freeze selection/calibration, evaluate once."""
    with threadpool_limits(limits=1):
        return _train_model(frame, config, artifact_dir)


def _train_model(frame, config, artifact_dir):
    from .data import feature_groups, make_splits
    from .monitoring import build_reference

    config = validate_config(config)
    if len(frame) != config["source"]["expected_rows"]:
        raise ValueError("training row count differs from the frozen source protocol")
    x = _inputs(frame, labels=True)
    splits = make_splits(frame, config)
    if set(splits) != {"train", "tune", "calibration", "test"}:
        raise ValueError("credit training requires four explicit partitions")
    seen = set()
    for name, index in splits.items():
        index = np.asarray(index, dtype=int)
        if len(index) == 0 or seen.intersection(index) or len(np.unique(index)) != len(index):
            raise ValueError("credit partitions must be nonempty, disjoint, unique row indices")
        if (index < 0).any() or (index >= len(frame)).any():
            raise ValueError("credit partition index out of range")
        seen.update(index)
        if name != "test" and frame.iloc[index]["Y"].nunique() != 2:
            raise ValueError(f"{name} requires both classes")
    if len(seen) != len(frame):
        raise ValueError("credit partitions must account for every row")
    train, tune, calibration, test = (splits[key] for key in
                                     ("train", "tune", "calibration", "test"))
    settings = config["evaluation"]
    constant = float(frame.iloc[train]["Y"].mean())
    pipelines, calibrators, scores, report_models = {}, {}, {}, {}
    for family, values in (("logistic", config["models"]["logistic_c"]),
                           ("hist_gradient", config["models"]["hgb_leaf_nodes"])):
        best, trials = _fit_candidate(family, values, x.iloc[train], frame.iloc[train]["Y"],
                                     x.iloc[tune], frame.iloc[tune]["Y"], config)
        scores[family], parameter, pipelines[family] = best
        calibrator = CalibratedClassifierCV(FrozenEstimator(pipelines[family]), method="sigmoid")
        calibrator.fit(x.iloc[calibration], frame.iloc[calibration]["Y"])
        calibrators[family] = calibrator
        report_models[family] = {"parameters": {
            "C" if family == "logistic" else "max_leaf_nodes": parameter},
            "tune_brier": scores[family], "trials": trials}
    # Insertion order resolves exact ties; held-out test labels are not consulted.
    selected_family = min(scores, key=scores.get)
    selected_pipeline = pipelines[selected_family]
    selected_calibrator = calibrators[selected_family]
    reference = build_reference(frame.iloc[train],
                                selected_calibrator.predict_proba(x.iloc[train])[:, 1])
    config_identity = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False,
                                               separators=(",", ":")).encode()).hexdigest()
    bundle = {
        "schema_version": 1, "study_id": config["study_id"], "config": config,
        "config_sha256": config_identity, "feature_names": FEATURES,
        "categorical_features": CATEGORICAL, "numeric_features": NUMERIC,
        "selected_family": selected_family, "pipeline": selected_pipeline,
        "calibrator": selected_calibrator, "train_event_rate": constant,
        "reference_profile": reference,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__},
    }
    evaluation = {"bins": settings["bins"], "cost_ratios": settings["cost_ratios"]}
    y_test = frame.iloc[test]["Y"].to_numpy()
    raw_predictions, calibrated_predictions = {}, {}
    constant_metrics = probability_metrics(y_test, np.full(len(test), constant), **evaluation)
    report_models["constant"] = {
        "parameters": {"train_event_rate": constant},
        "tune_brier": float(brier_score_loss(frame.iloc[tune]["Y"], np.full(len(tune), constant))),
        "test_raw": constant_metrics, "calibration": "not_applied",
    }
    for family in pipelines:
        raw_predictions[family] = pipelines[family].predict_proba(x.iloc[test])[:, 1]
        calibrated_predictions[family] = calibrators[family].predict_proba(x.iloc[test])[:, 1]
        report_models[family].update(
            test_raw=probability_metrics(y_test, raw_predictions[family], **evaluation),
            test_calibrated=probability_metrics(y_test, calibrated_predictions[family], **evaluation),
            subgroups=_subgroups(frame.iloc[test], calibrated_predictions[family], settings))
    comparisons = []
    for candidate, baseline, a, b in (
        ("hist_gradient_calibrated", "logistic_calibrated", calibrated_predictions["hist_gradient"],
         calibrated_predictions["logistic"]),
        (f"{selected_family}_calibrated", f"{selected_family}_raw",
         calibrated_predictions[selected_family], raw_predictions[selected_family]),
    ):
        comparisons.append({"candidate": candidate, "baseline": baseline,
                            **paired_brier_bootstrap(
                                y_test, a, b, feature_groups(frame.iloc[test]),
                                resamples=settings["bootstrap_resamples"],
                                seed=settings["bootstrap_seed"])})
    names = pipelines["logistic"].named_steps["preprocess"].get_feature_names_out()
    coefficients = pipelines["logistic"].named_steps["model"].coef_[0]
    selected = np.random.default_rng(config["seed"]).choice(
        tune, size=min(settings["importance_sample_size"], len(tune)), replace=False)
    importance = permutation_importance(
        selected_pipeline, x.iloc[selected], frame.iloc[selected]["Y"],
        scoring="neg_brier_score", n_repeats=settings["importance_repeats"],
        random_state=config["seed"], n_jobs=1)
    artifact = save_bundle(bundle, artifact_dir)
    restored = load_bundle(artifact["path"], artifact["sha256"])
    restored_p = restored["calibrator"].predict_proba(x.iloc[test])[:, 1]
    if not np.array_equal(restored_p, calibrated_predictions[selected_family]):
        raise ValueError("persisted model changed batch probabilities")
    evidence = "real_static" if config["source"]["name"] == "uci_credit_card" else "synthetic_fixture"
    return {
        "schema_version": 1, "kind": "credit_train", "study_id": config["study_id"],
        "evidence_kind": evidence, "config_sha256": config_identity,
        "split_summary": {name: {"count": len(index),
                                 "event_count": int(frame.iloc[index]["Y"].sum()),
                                 "event_rate": float(frame.iloc[index]["Y"].mean())}
                          for name, index in splits.items()},
        "selection": {"family": selected_family, "metric": "tune_brier",
                      "selection_scores": scores, "calibration": "sigmoid", "test_used": False},
        "models": report_models, "comparison": comparisons, "artifact": artifact,
        "interpretation": {
            "scope": "model associations, not causal effects; importance uses tune data only",
            "permutation_estimator": "selected_uncalibrated_base_pipeline",
            "permutation_model_family": selected_family,
            "logistic_coefficients": [{"feature": str(name), "coefficient": float(value)}
                                      for name, value in zip(names, coefficients, strict=True)],
            "permutation_sample_count": len(selected),
            "permutation_repeats": settings["importance_repeats"],
            "permutation_importance": [{"feature": name, "brier_increase": float(value),
                                        "std": float(std)}
                                       for name, value, std in
                                       zip(FEATURES, importance.importances_mean,
                                           importance.importances_std, strict=True)],
        },
        "serialization_verified": True,
        "limitations": ["Static held-out sample, not out-of-time evaluation",
                        "Group bootstrap conditions on the already fitted models",
                        "Cost ratios are scenarios, not measured bank costs"],
    }


def score_batch(frame: pd.DataFrame, bundle: dict) -> dict:
    """Score supplied features without reading outcomes or refitting anything."""
    x = _inputs(frame)
    if bundle.get("schema_version") != 1 or bundle.get("feature_names") != FEATURES:
        raise ValueError("unsupported scoring feature contract")
    with threadpool_limits(limits=1):
        p = bundle["calibrator"].predict_proba(x)[:, 1]
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("model produced invalid probabilities")
    return {
        "schema_version": 1, "kind": "credit_score", "study_id": bundle["study_id"],
        "model_family": bundle["selected_family"], "row_count": len(frame),
        "predictions": [{"ID": int(identifier), "probability": float(value),
                         "groups": {key: int(groups[key]) for key in ("X2", "X3", "X4")}}
                        for identifier, value, groups in zip(
                            frame["ID"], p, frame[["X2", "X3", "X4"]].to_dict("records"),
                            strict=True)],
        "summary": {"mean_probability": float(p.mean()), "min_probability": float(p.min()),
                    "max_probability": float(p.max())},
    }
