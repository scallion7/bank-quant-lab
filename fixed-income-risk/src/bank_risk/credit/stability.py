"""Paired development-only stability studies; the original test stays excluded."""

from __future__ import annotations

import copy
import hashlib
import json
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits

from .config import FEATURES, validate_config
from .data import feature_groups, make_splits
from .model import _inputs, _pipeline, probability_metrics

STABILITY_PROTOCOL = {
    "schema_version": 1,
    "default_seeds": [1731, 1732, 1733],
    "feature_sets": {"all": list(FEATURES),
                     "without_demographics": [x for x in FEATURES if x not in {"X2", "X3", "X4"}]},
    "outer_test": "exclude all original frozen-protocol test groups",
    "inner_partitions": "reuse source split fractions; inner test is development validation",
    "grouping": "same original 23-feature groups and partitions for both feature sets",
    "selection": "within each family tune Brier only; exact ties follow grid order",
    "calibration": "sigmoid fitted on independent calibration partition",
    "aggregation": "descriptive mean, sample standard deviation, minimum, maximum",
    "automatic_model_changes": False,
}
METRICS = ("roc_auc", "average_precision", "ks", "brier", "log_loss")


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _ids_identity(frame):
    return hashlib.sha256(",".join(map(str, sorted(frame.ID))).encode()).hexdigest()


def _check_partitions(frame, splits, *, classes):
    if set(splits) != {"train", "tune", "calibration", "test"}:
        raise ValueError("stability requires four explicit partitions")
    groups, seen_rows, seen_groups = feature_groups(frame), set(), set()
    for role, values in splits.items():
        indices = np.asarray(values)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or len(set(indices)) != len(indices) or (indices < 0).any()
                or (indices >= len(frame)).any() or seen_rows.intersection(indices)):
            raise ValueError("stability partitions must be nonempty disjoint valid row indices")
        current_groups = set(groups[indices])
        if seen_groups.intersection(current_groups):
            raise ValueError("feature groups must not cross stability partitions")
        if classes and role != "test" and frame.iloc[indices].Y.nunique() != 2:
            raise ValueError(f"development {role} requires both classes")
        seen_rows.update(indices)
        seen_groups.update(current_groups)
    if len(seen_rows) != len(frame):
        raise ValueError("stability partitions must cover every row")


def _partition_summary(frame, splits):
    groups = feature_groups(frame)
    return {
        "validation" if name == "test" else name: {
            "rows": len(indices), "events": int(frame.iloc[indices].Y.sum()),
            "groups": len(set(groups[indices])), "id_sha256": _ids_identity(frame.iloc[indices]),
        } for name, indices in splits.items()
    }


def _variant_pipeline(family, parameter, config, features):
    pipeline = _pipeline(family, parameter, config)
    # Reuse the primary estimators and transformations, changing only selected columns.
    transformers = [(name, transformer, [column for column in columns if column in features])
                    for name, transformer, columns in pipeline.named_steps["preprocess"].transformers]
    pipeline.set_params(preprocess__transformers=transformers)
    return pipeline


def _fit(family, values, x_train, y_train, x_tune, y_tune, config, features):
    best, trials = None, []
    for parameter in values:
        pipeline = _variant_pipeline(family, parameter, config, features)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(x_train, y_train)
        brier = float(brier_score_loss(y_tune, pipeline.predict_proba(x_tune)[:, 1]))
        trials.append({"parameter": parameter, "tune_brier": brier})
        if best is None or brier < best[0]:
            best = brier, parameter, pipeline
    return best, trials


def _describe(values):
    observed = [value for value in values if value is not None]
    return {"defined_count": len(observed),
            "mean": float(np.mean(observed)) if observed else None,
            "sample_std": float(np.std(observed, ddof=1)) if len(observed) > 1 else None,
            "min": float(min(observed)) if observed else None,
            "max": float(max(observed)) if observed else None}


def _aggregate(runs, field, keys, metrics):
    grouped = {}
    for run in runs:
        for row in run[field]:
            key = tuple(row[name] for name in keys)
            grouped.setdefault(key, []).append(row)
    return [{**dict(zip(keys, key, strict=True)), "runs": len(rows),
             "metrics": {name: _describe([row["metrics"][name] for row in rows])
                         for name in metrics}}
            for key, rows in grouped.items()]


def run_stability(frame, config, *, seeds=(1731, 1732, 1733)):
    """Refit only development partitions; never save or activate a model.

    The original protocol reconstructs the original holdout once. Its labels are
    used only by that original stratified split, never in this study's learning,
    tuning, calibration, validation metrics, or feature comparisons.
    """
    config = validate_config(config)
    if (not isinstance(seeds, (tuple, list)) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("stability seeds must be distinct integers in [0, 2**32)")
    if len(frame) != config["source"]["expected_rows"]:
        raise ValueError("stability row count differs from frozen source protocol")
    _inputs(frame, labels=True)
    outer = make_splits(frame, config)
    _check_partitions(frame, outer, classes=False)
    heldout = frame.iloc[outer["test"]]
    development = frame.iloc[sorted(set(range(len(frame))) - set(outer["test"]))].copy()
    # Keep input row indices as traceable identities during fitting and evaluation.
    protocol = copy.deepcopy(STABILITY_PROTOCOL)
    protocol["seeds"] = list(seeds)
    protocol["split_fractions"] = copy.deepcopy(config["split_fractions"])
    runs = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            inner_config = copy.deepcopy(config)
            inner_config["seed"] = seed
            splits = make_splits(development, inner_config)
            _check_partitions(development, splits, classes=True)
            run = {"seed": seed, "partitions": _partition_summary(development, splits),
                   "fits": [], "comparisons": [], "calibration_deltas": [], "feature_deltas": []}
            x = _inputs(development, labels=True)
            train, tune, calibration, validation = (splits[name] for name in
                                                   ("train", "tune", "calibration", "test"))
            evaluation = {"bins": config["evaluation"]["bins"],
                          "cost_ratios": config["evaluation"]["cost_ratios"]}
            y_validation = development.Y.iloc[validation]
            constant = float(development.Y.iloc[train].mean())
            run["comparisons"].append({
                "feature_set": "reference", "family": "constant", "probability": "raw",
                "metrics": probability_metrics(y_validation, np.full(len(validation), constant),
                                               **evaluation),
            })
            results = {}
            for variant, features in protocol["feature_sets"].items():
                for family, values in (("logistic", config["models"]["logistic_c"]),
                                       ("hist_gradient", config["models"]["hgb_leaf_nodes"])):
                    (tune_brier, parameter, pipeline), trials = _fit(
                        family, values, x.iloc[train], development.Y.iloc[train],
                        x.iloc[tune], development.Y.iloc[tune], inner_config, features)
                    calibrator = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
                    calibrator.fit(x.iloc[calibration], development.Y.iloc[calibration])
                    run["fits"].append({"feature_set": variant, "family": family,
                                        "parameter": parameter, "tune_brier": tune_brier,
                                        "trials": trials})
                    for probability, estimator in (("raw", pipeline), ("sigmoid", calibrator)):
                        metrics = probability_metrics(
                            y_validation, estimator.predict_proba(x.iloc[validation])[:, 1],
                            **evaluation)
                        results[variant, family, probability] = metrics
                        run["comparisons"].append({"feature_set": variant, "family": family,
                                                   "probability": probability, "metrics": metrics})
                    run["calibration_deltas"].append({
                        "feature_set": variant, "family": family,
                        "metrics": {name: results[variant, family, "sigmoid"][name]
                                    - results[variant, family, "raw"][name]
                                    for name in ("brier", "log_loss")},
                    })
            for family in ("logistic", "hist_gradient"):
                for probability in ("raw", "sigmoid"):
                    run["feature_deltas"].append({
                        "family": family, "probability": probability,
                        "metrics": {name: results["without_demographics", family, probability][name]
                                    - results["all", family, probability][name]
                                    for name in ("brier", "log_loss")},
                    })
            runs.append(run)
    return {
        "schema_version": 1, "kind": "credit_stability", "study_id": config["study_id"],
        "evidence_kind": "development_stability", "supports_oot": False,
        "source": config["source"], "config_sha256": _identity(config),
        "protocol": protocol, "protocol_sha256": _identity(protocol),
        "outer_holdout": {"rows": len(heldout), "groups": len(set(feature_groups(heldout))),
                          "id_sha256": _ids_identity(heldout), "evaluated": False},
        "development_rows": len(development), "runs": runs,
        "summary": _aggregate(runs, "comparisons", ("feature_set", "family", "probability"), METRICS),
        "calibration_deltas": _aggregate(runs, "calibration_deltas", ("feature_set", "family"),
                                         ("brier", "log_loss")),
        "feature_deltas": _aggregate(runs, "feature_deltas", ("family", "probability"),
                                     ("brier", "log_loss")),
        "delta_conventions": {"calibration": "sigmoid minus raw; negative loss delta is better",
                              "features": "without demographics minus all; negative is better"},
        "limitations": [
            "Original held-out test groups are excluded from every fit and validation metric.",
            "Repeated development splits overlap; seed variation is descriptive, not an independent-trial CI.",
            "Feature variants share original 23-feature groups; reduced vectors may coincide across splits.",
            "Feature exclusion does not establish fairness, causal effects, or business intervention gains.",
            "This static development study neither changes the active model nor selects a new calibration policy.",
            "No real time generalization or out-of-time performance is measured.",
        ],
    }
