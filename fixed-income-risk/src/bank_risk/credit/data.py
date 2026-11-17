"""One official CSV, strict schema, and deterministic feature-group partitions."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES, SOURCE_SHA256, SOURCE_URL, SPLITS, validate_config

FIELD_NAMES = dict(zip(FEATURES, [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6", *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)],
], strict=True))
KNOWN_CODES = {"X2": {1, 2}, "X3": set(range(7)), "X4": set(range(4)),
               **{f"X{i}": set(range(-2, 10)) for i in range(6, 12)}}


def parse_csv(raw: bytes, *, scoring=False) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text), strict=True)
        header = next(reader)
        expected = {"ID", *FEATURES}
        if not scoring or "Y" in header:
            expected.add("Y")
        if len(header) != len(set(header)) or set(header) != expected:
            raise ValueError("credit CSV schema must be ID, X1..X23, and training Y")
        rows = list(reader)
        if not rows or any(len(row) != len(header) for row in rows):
            raise ValueError("credit CSV must have nonempty, rectangular rows")
        frame = pd.DataFrame(rows, columns=header).replace("", np.nan)
        for name in frame:
            frame[name] = pd.to_numeric(frame[name], errors="raise")
    except (UnicodeError, csv.Error, StopIteration, TypeError) as exc:
        raise ValueError(f"invalid credit CSV: {exc}") from exc
    return validate_frame(frame, scoring=scoring)


def validate_frame(frame, *, scoring=False):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("credit frame must be a DataFrame")
    expected = {"ID", *FEATURES}
    if not scoring or "Y" in frame:
        expected.add("Y")
    if not isinstance(frame, pd.DataFrame) or frame.empty or set(frame.columns) != expected:
        raise ValueError("credit frame has invalid columns or no rows")
    result = frame[["ID", *FEATURES, *(["Y"] if "Y" in frame else [])]].copy()
    for name in result:
        values = result[name].to_numpy(dtype=float)
        if np.isinf(values).any() or (not scoring and np.isnan(values).any()):
            raise ValueError(f"{name} must be finite; training cannot contain missing values")
        if name == "ID" or name == "Y" or name in KNOWN_CODES:
            if np.any(values[~np.isnan(values)] % 1 != 0):
                raise ValueError(f"{name} must use integral codes")
        if name in KNOWN_CODES and not scoring and not set(values) <= KNOWN_CODES[name]:
            raise ValueError(f"{name} has an unrecognized training category")
        if name in {"X1", "X5"} and np.any(values <= 0):
            raise ValueError(f"{name} must be positive when present")
        if name in {f"X{i}" for i in range(18, 24)} and np.any(values < 0):
            raise ValueError(f"{name} payments must be nonnegative")
    if result.ID.isna().any() or (result.ID <= 0).any() or result.ID.duplicated().any():
        raise ValueError("ID must be positive, present and unique")
    result["ID"] = result.ID.astype("int64")
    if "Y" in result:
        if result.Y.isna().any() or not set(result.Y) <= {0, 1}:
            raise ValueError("Y must contain only binary 0/1 labels")
        result["Y"] = result.Y.astype("int64")
    return result


def feature_groups(frame):
    """Identity deliberately excludes ID and target; float hex avoids text formatting drift."""
    return np.asarray([hashlib.sha256("|".join(float(x).hex() for x in row).encode()).hexdigest()
                       for row in frame[FEATURES].itertuples(index=False, name=None)])


def make_splits(frame, config):
    groups = feature_groups(frame)
    positions = defaultdict(list)
    for position, group in enumerate(groups):
        positions[group].append(position)
    strata = defaultdict(list)
    target = frame.Y.to_numpy()
    for group, indices in positions.items():
        strata[tuple(sorted(set(target[indices])))].append(group)
    rng = np.random.default_rng(config["seed"])
    fractions = np.array([config["split_fractions"][name] for name in SPLITS])
    splits = {name: [] for name in SPLITS}
    for stratum in sorted(strata):
        keys = sorted(strata[stratum])
        rng.shuffle(keys)
        expected = sum(len(positions[key]) for key in keys) * fractions
        assigned = np.zeros(len(SPLITS))
        for key in keys:
            destination = int(np.argmax(expected - assigned))
            splits[SPLITS[destination]].extend(positions[key])
            assigned[destination] += len(positions[key])
    result = {name: np.asarray(sorted(indices), dtype=int) for name, indices in splits.items()}
    if any(len(indices) == 0 for indices in result.values()):
        raise ValueError("not enough distinct feature groups for four nonempty partitions")
    return result


def partition_summary(frame, config, splits=None):
    splits = make_splits(frame, config) if splits is None else splits
    groups = feature_groups(frame)
    return {name: {"rows": len(indices), "events": int(frame.Y.iloc[indices].sum()),
                   "event_rate": float(frame.Y.iloc[indices].mean()),
                   "fraction": len(indices) / len(frame),
                   "target_fraction": config["split_fractions"][name],
                   "groups": len(set(groups[indices])),
                   "id_sha256": hashlib.sha256(
                       ",".join(map(str, sorted(frame.ID.iloc[indices]))).encode()).hexdigest()}
            for name, indices in splits.items()}


def audit_data(raw, config, *, source_path=None):
    config = validate_config(config)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != config["source"]["sha256"]:
        raise ValueError("credit data SHA256 differs from frozen protocol")
    frame = parse_csv(raw)
    if len(frame) != config["source"]["expected_rows"]:
        raise ValueError("credit row count differs from protocol")
    groups = feature_groups(frame)
    counts = pd.Series(groups).value_counts()
    conflicts = pd.DataFrame({"group": groups, "Y": frame.Y}).groupby("group").Y.nunique()
    undocumented = {"X3": {0, 5, 6}, "X4": {0},
                    **{f"X{i}": {-2, 0} for i in range(6, 12)}}
    source = {**config["source"], "path": str(source_path) if source_path else None,
              "bytes": len(raw), "license": "CC BY 4.0" if config["source"]["name"] == "uci_credit_card" else "synthetic fixture",
              "doi": "10.24432/C55S3H" if config["source"]["name"] == "uci_credit_card" else None}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False,
                                           separators=(",", ":")).encode()).hexdigest()
    return {"schema_version": 1, "kind": "credit_audit", "study_id": config["study_id"],
            "config_sha256": config_hash,
            "evidence_kind": "real_static" if source["name"] == "uci_credit_card" else "synthetic_fixture",
            "source": source, "rows": len(frame), "event_count": int(frame.Y.sum()),
            "event_rate": float(frame.Y.mean()), "columns": list(frame),
            "field_mapping": FIELD_NAMES, "currency": "NTD", "supports_oot": False,
            "quality": {"retained_rows": len(frame), "excluded_rows": 0,
                        "unique_ids": int(frame.ID.nunique()),
                        "duplicate_feature_groups": int((counts > 1).sum()),
                        "duplicate_features_extra_rows": int((counts - 1).sum()),
                        "conflicting_target_feature_groups": int((conflicts > 1).sum()),
                        "undocumented_code_counts": {name: int(frame[name].isin(values).sum())
                                                     for name, values in undocumented.items()},
                        "negative_bill_counts": {f"X{i}": int((frame[f"X{i}"] < 0).sum())
                                                 for i in range(12, 18)}},
            "splits": partition_summary(frame, config),
            "limits": ["One static 2005 cohort; no real out-of-time validation.",
                       "Identical features do not identify identical customers.",
                       "Undocumented categories and conflicting labels are retained."]}


def fetch_credit(path):
    """Explicit network action; validate first and replace one canonical file."""
    path = Path(path)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256:
        return {"path": str(path.resolve()), "sha256": SOURCE_SHA256, "reused": True}
    with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
        raw = response.read(10_000_001)
    if len(raw) > 10_000_000 or hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("official credit source changed; inspect before accepting a new release")
    if len(parse_csv(raw)) != 30000:
        raise ValueError("unexpected official credit row count")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(path.resolve()), "sha256": SOURCE_SHA256, "reused": False}
