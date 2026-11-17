"""Frozen, deliberately small credit study protocol."""

from __future__ import annotations

import copy
import math
import re

SOURCE_URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
SOURCE_SHA256 = "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"
FEATURES = [f"X{i}" for i in range(1, 24)]
CATEGORICAL = ["X2", "X3", "X4", *[f"X{i}" for i in range(6, 12)]]
SPLITS = ("train", "tune", "calibration", "test")


def _keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{label} requires exactly {sorted(names)}")


def _integer(value, label, low=1, high=1_000_000):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")


def _number(value, label, low=0, high=1_000_000):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low < value <= high):
        raise ValueError(f"{label} must be finite in ({low}, {high}]")


def validate_config(config):
    _keys(config, {"schema_version", "study_id", "seed", "source", "split_fractions",
                   "models", "evaluation"}, "credit config")
    _integer(config["schema_version"], "schema_version", 1, 1)
    if not isinstance(config["study_id"], str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", config["study_id"]):
        raise ValueError("study_id must be a nonempty identifier")
    _integer(config["seed"], "seed", 0, 2**32 - 1)
    source = config["source"]
    _keys(source, {"name", "url", "sha256", "expected_rows"}, "source")
    if source["name"] not in {"uci_credit_card", "synthetic_fixture"}:
        raise ValueError("unsupported source name")
    if not isinstance(source["url"], str) or not source["url"]:
        raise ValueError("source URL is required")
    if not isinstance(source["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", source["sha256"]):
        raise ValueError("source requires a lowercase SHA256")
    _integer(source["expected_rows"], "expected_rows", 8)
    if source["name"] == "uci_credit_card" and (
        source["url"] != SOURCE_URL or source["sha256"] != SOURCE_SHA256
        or source["expected_rows"] != 30000
    ):
        raise ValueError("UCI source identity differs from the reviewed official release")
    _keys(config["split_fractions"], SPLITS, "split_fractions")
    for value in config["split_fractions"].values():
        _number(value, "split fraction", high=1)
    if not math.isclose(sum(config["split_fractions"].values()), 1, abs_tol=1e-12):
        raise ValueError("split fractions must sum to one")
    model = config["models"]
    _keys(model, {"logistic_c", "hgb_leaf_nodes", "hgb_max_iter", "hgb_learning_rate",
                  "hgb_min_samples_leaf"}, "models")
    for field in ("logistic_c", "hgb_leaf_nodes"):
        if not isinstance(model[field], list) or not 1 <= len(model[field]) <= 10:
            raise ValueError("model grids must contain 1 to 10 candidates")
        for value in model[field]:
            if field == "logistic_c":
                _number(value, field, high=1000)
            else:
                _integer(value, field, 2, 255)
        if len(set(model[field])) != len(model[field]):
            raise ValueError("model grid contains duplicate candidates")
    _integer(model["hgb_max_iter"], "hgb_max_iter", 1, 1000)
    _integer(model["hgb_min_samples_leaf"], "hgb_min_samples_leaf")
    _number(model["hgb_learning_rate"], "hgb_learning_rate", high=1)
    evaluation = config["evaluation"]
    _keys(evaluation, {"bins", "bootstrap_resamples", "bootstrap_seed", "cost_ratios",
                       "importance_sample_size", "importance_repeats"}, "evaluation")
    for field, high in (("bins", 100), ("bootstrap_resamples", 10000),
                        ("importance_sample_size", 100000), ("importance_repeats", 50)):
        _integer(evaluation[field], field, 1, high)
    _integer(evaluation["bootstrap_seed"], "bootstrap_seed", 0, 2**32 - 1)
    if not isinstance(evaluation["cost_ratios"], list) or not evaluation["cost_ratios"]:
        raise ValueError("cost_ratios must be a nonempty list")
    for value in evaluation["cost_ratios"]:
        _number(value, "cost ratio")
    return copy.deepcopy(config)
