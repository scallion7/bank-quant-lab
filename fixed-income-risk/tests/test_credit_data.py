"""Credit input integrity and fixed group partitions, independent of estimator quality."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bank_risk.credit.config import FEATURES, validate_config
from bank_risk.credit.data import (
    audit_data,
    feature_groups,
    fetch_credit,
    make_splits,
    parse_csv,
)

ROOT = Path(__file__).resolve().parents[2]


def fixture_data(rows=160):
    rng = np.random.default_rng(12)
    frame = pd.DataFrame({name: rng.integers(0, 1000, rows) for name in FEATURES})
    frame["ID"] = np.arange(1, rows + 1)
    frame["X1"] += 10000
    frame["X2"] = rng.integers(1, 3, rows)
    frame["X3"] = rng.integers(0, 7, rows)
    frame["X4"] = rng.integers(0, 4, rows)
    frame["X5"] = rng.integers(21, 70, rows)
    for i in range(6, 12):
        frame[f"X{i}"] = rng.integers(-2, 4, rows)
    frame["Y"] = np.arange(rows) % 2
    frame.loc[1, FEATURES] = frame.loc[0, FEATURES]
    frame.loc[2, "X12"] = -100
    raw = frame[["ID", *FEATURES, "Y"]].to_csv(index=False).encode()
    config = json.loads((ROOT / "credit-risk/configs/uci.json").read_text())
    config["study_id"] = "synthetic_test"
    config["source"] = {"name": "synthetic_fixture", "url": "synthetic://fixture",
                        "sha256": hashlib.sha256(raw).hexdigest(), "expected_rows": rows}
    config["models"].update(logistic_c=[0.1], hgb_leaf_nodes=[5], hgb_max_iter=5,
                            hgb_min_samples_leaf=5)
    config["evaluation"].update(bootstrap_resamples=10, importance_sample_size=20,
                                importance_repeats=1)
    return raw, config


def test_audit_retains_conflicting_groups_unknown_meanings_and_negative_bills():
    raw, config = fixture_data()
    result = audit_data(raw, config)
    assert result["evidence_kind"] == "synthetic_fixture"
    assert result["quality"]["conflicting_target_feature_groups"] == 1
    assert result["quality"]["duplicate_features_extra_rows"] == 1
    assert result["quality"]["negative_bill_counts"]["X12"] == 1
    assert sum(s["rows"] for s in result["splits"].values()) == 160
    assert result["quality"]["retained_rows"] == 160
    assert result["field_mapping"]["X6"] == "PAY_0"
    assert not result["supports_oot"]
    changed = copy.deepcopy(config)
    changed["seed"] += 1
    assert audit_data(raw, changed)["config_sha256"] != result["config_sha256"]


def test_partitions_are_reproducible_group_disjoint_and_order_independent():
    raw, config = fixture_data()
    frame = parse_csv(raw)
    partitions = make_splits(frame, config)
    groups = feature_groups(frame)
    seen = set()
    for positions in partitions.values():
        current = set(groups[positions])
        assert not seen.intersection(current)
        seen.update(current)
    assert sum(len(indices) for indices in partitions.values()) == len(frame)
    shuffled = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    other = make_splits(shuffled, config)
    for name in partitions:
        assert set(frame.ID.iloc[partitions[name]]) == set(shuffled.ID.iloc[other[name]])


@pytest.mark.parametrize("mutation", ["id", "label", "column", "nan", "inf", "category", "decimal"])
def test_invalid_training_input_fails_explicitly(mutation):
    raw, _ = fixture_data()
    frame = pd.read_csv(__import__("io").BytesIO(raw))
    if mutation == "id":
        frame.loc[1, "ID"] = frame.loc[0, "ID"]
    elif mutation == "label":
        frame.loc[0, "Y"] = 2
    elif mutation == "column":
        frame = frame.rename(columns={"X6": "PAY_0"})
    elif mutation == "category":
        frame.loc[0, "X2"] = 999
    elif mutation == "decimal":
        frame["X3"] = frame.X3.astype(float)
        frame.loc[0, "X3"] = 1.5
    else:
        frame["X1"] = frame.X1.astype(float)
        frame.loc[0, "X1"] = np.nan if mutation == "nan" else np.inf
    with pytest.raises(ValueError):
        parse_csv(frame.to_csv(index=False).encode())


def test_scoring_accepts_missing_numeric_and_unknown_category_but_never_a_label_feature():
    raw, _ = fixture_data()
    frame = parse_csv(raw).drop(columns="Y")
    frame["X1"] = frame.X1.astype(float)
    frame.loc[0, "X1"] = np.nan
    frame.loc[1, "X2"] = 999
    restored = parse_csv(frame.to_csv(index=False).encode(), scoring=True)
    assert restored.X1.isna().sum() == 1
    assert restored.loc[1, "X2"] == 999
    assert "Y" not in restored


def test_protocol_checks_content_identity_and_schema():
    raw, config = fixture_data()
    assert validate_config(config) == config
    with pytest.raises(ValueError, match="SHA256"):
        audit_data(raw + b"\n", config)
    for key, value in (("seed", True), ("schema_version", 2)):
        changed = copy.deepcopy(config)
        changed[key] = value
        with pytest.raises(ValueError):
            validate_config(changed)


def test_failed_fetch_does_not_replace_existing_canonical_file(tmp_path, monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return b"incorrect upstream bytes"

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())
    target = tmp_path / "uci_credit.csv"
    target.write_bytes(b"previous content")
    with pytest.raises(ValueError, match="source changed"):
        fetch_credit(target)
    assert target.read_bytes() == b"previous content"
    assert list(tmp_path.iterdir()) == [target]
