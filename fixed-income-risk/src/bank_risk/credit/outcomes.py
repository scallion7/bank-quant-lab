"""Evaluate a frozen score batch against explicitly dated, delayed labels.

Label files can contain future arrivals. Only labels available by the evaluation
date enter metrics; absent labels never become non-events. The review queue is
chosen from scores before labels are joined.
"""

from __future__ import annotations

import calendar
import csv
import io
import math
import re
from datetime import date

import numpy as np
import pandas as pd

from .model import probability_metrics

LABEL_COLUMNS = ("ID", "observation_date", "horizon_months", "Y", "label_available_at")
GROUPS = ("X2", "X3", "X4")


def _date(value, name: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{name} must use YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid {name}") from exc


def _integer(value, name: str, *, minimum: int | None = 0) -> int:
    requirement = "a signed integer" if minimum is None else f"an integer >= {minimum}"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be {requirement}")
    if isinstance(value, str):
        if not re.fullmatch(r"[+-]?\d+" if minimum is None else r"\d+", value):
            raise ValueError(f"{name} must be {requirement}")
        number = int(value)
    elif isinstance(value, (int, np.integer)):
        number = int(value)
    elif isinstance(value, (float, np.floating)) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        raise ValueError(f"{name} must be {requirement}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be {requirement}")
    return number


def horizon_end(as_of: str, horizon_months: int = 1) -> str:
    """One calendar month later, clipping the day to the target month's end."""
    observed = _date(as_of, "observation_date")
    if _integer(horizon_months, "horizon_months", minimum=1) != 1:
        raise ValueError("credit outcomes support a one-month horizon")
    year, month = observed.year + (observed.month == 12), observed.month % 12 + 1
    if year > 9999:
        raise ValueError("prediction horizon exceeds supported dates")
    day = min(observed.day, calendar.monthrange(year, month)[1])
    return date(year, month, day).isoformat()


def _validate_labels(frame: pd.DataFrame) -> pd.DataFrame:
    if (not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any()
            or set(frame.columns) != set(LABEL_COLUMNS)):
        raise ValueError(f"labels require exactly {', '.join(LABEL_COLUMNS)}")
    rows, keys = [], set()
    for row in frame.to_dict("records"):
        identifier = _integer(row["ID"], "ID", minimum=1)
        months = _integer(row["horizon_months"], "horizon_months", minimum=1)
        observation = _date(row["observation_date"], "observation_date")
        end = _date(horizon_end(observation.isoformat(), months), "horizon_end")
        available = _date(row["label_available_at"], "label_available_at")
        outcome = _integer(row["Y"], "Y")
        if outcome not in (0, 1):
            raise ValueError("Y must be a complete binary label")
        if available < end:
            raise ValueError("label_available_at cannot precede the full prediction horizon")
        key = (identifier, observation.isoformat(), months)
        if key in keys:
            raise ValueError("duplicate label ID/observation_date/horizon_months key")
        keys.add(key)
        rows.append({"ID": identifier, "observation_date": observation.isoformat(),
                     "horizon_months": months, "Y": outcome,
                     "label_available_at": available.isoformat()})
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def parse_labels(raw: bytes) -> pd.DataFrame:
    """Read the strict label CSV, including a valid header-only empty batch."""
    if not isinstance(raw, bytes):
        raise ValueError("label CSV must be bytes")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        header = next(reader)
        if len(header) != len(LABEL_COLUMNS) or set(header) != set(LABEL_COLUMNS):
            raise ValueError(f"labels require exactly {', '.join(LABEL_COLUMNS)}")
        rows = []
        for values in reader:
            if len(values) != len(header):
                raise ValueError("label CSV row has the wrong field count")
            rows.append(dict(zip(header, values, strict=True)))
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError("invalid label CSV") from exc
    return _validate_labels(pd.DataFrame(rows, columns=header))


def _scores(scored: dict) -> tuple[pd.DataFrame, dict]:
    if (not isinstance(scored, dict) or scored.get("schema_version") != 1
            or scored.get("kind") != "credit_score"):
        raise ValueError("outcomes require a credit_score result with schema_version 1")
    context = scored.get("prediction_context")
    if not isinstance(context, dict) or context.get("as_of") is None:
        raise ValueError("score batch requires an explicit prediction_context.as_of")
    observed = _date(context["as_of"], "prediction_context.as_of").isoformat()
    end = horizon_end(observed, context.get("horizon_months"))
    predictions = scored.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("score batch requires nonempty predictions")
    rows, identifiers = [], set()
    for prediction in predictions:
        if not isinstance(prediction, dict):
            raise ValueError("each prediction must be an object")
        identifier = _integer(prediction.get("ID"), "prediction ID", minimum=1)
        if identifier in identifiers:
            raise ValueError("score batch contains duplicate IDs")
        identifiers.add(identifier)
        p = prediction.get("probability")
        if (isinstance(p, (bool, np.bool_))
                or not isinstance(p, (int, float, np.integer, np.floating))
                or not np.isfinite(p) or not 0 <= p <= 1):
            raise ValueError("score probabilities must be finite in [0, 1]")
        groups = prediction.get("groups")
        if not isinstance(groups, dict) or set(groups) != set(GROUPS):
            raise ValueError("prediction groups require exactly X2/X3/X4")
        rows.append({"ID": identifier, "probability": float(p),
                     **{key: _integer(groups[key], key, minimum=None) for key in GROUPS}})
    if _integer(scored.get("row_count"), "row_count", minimum=1) != len(rows):
        raise ValueError("score row_count differs from predictions")
    return pd.DataFrame(rows), {"as_of": observed, "horizon_months": 1, "horizon_end": end}


def _metrics(frame: pd.DataFrame) -> dict | None:
    if frame.empty:
        return None
    return probability_metrics(frame["Y"].to_numpy(dtype=int), frame["probability"].to_numpy(),
                               bins=10, cost_ratios=(1, 5, 10))


def evaluate_outcomes(scored: dict, labels: pd.DataFrame, as_of: str) -> dict:
    """Evaluate observed labels without claiming full-cohort or OOT performance."""
    scores, context = _scores(scored)
    cutoff = _date(as_of, "evaluation as_of").isoformat()
    if cutoff < context["as_of"]:
        raise ValueError("evaluation as_of cannot precede the score observation date")
    labels = _validate_labels(labels)

    # Fix the review queue independently of label return or event occurrence.
    capacity = math.ceil(len(scores) * 0.1)
    ranked = scores.sort_values(["probability", "ID"], ascending=[False, True])
    selected = [int(value) for value in ranked.iloc[:capacity]["ID"]]
    scores["selected"] = scores["ID"].isin(selected)
    matching = labels.loc[(labels["observation_date"] == context["as_of"])
                          & (labels["horizon_months"] == 1)
                          & labels["ID"].isin(scores["ID"])].copy()
    joined = scores.merge(matching[["ID", "Y", "label_available_at"]], on="ID", how="left",
                          validate="one_to_one")
    arrived = joined["label_available_at"].notna() & (
        joined["label_available_at"].fillna("9999-12-31") <= cutoff)
    matured = cutoff >= context["horizon_end"]
    eligible = joined.loc[arrived & matured].copy()
    metrics = _metrics(eligible)
    eligible_selected = eligible.loc[eligible["selected"]]
    observed_events = int(eligible["Y"].sum())
    captured = int(eligible_selected["Y"].sum())
    subgroups = []
    for feature in GROUPS:
        for value in sorted(scores[feature].unique()):
            group_scored = scores.loc[scores[feature] == value]
            group_eligible = eligible.loc[eligible[feature] == value]
            evaluation = _metrics(group_eligible)
            subgroups.append({
                "group": feature, "value": int(value), "scored_count": len(group_scored),
                "eligible_count": len(group_eligible),
                "label_coverage": len(group_eligible) / len(group_scored), "metrics": evaluation,
                "undefined_reasons": evaluation["undefined_reasons"] if evaluation else {
                    "metrics": "no mature returned labels in this group"},
            })
    policy_costs = []
    if len(eligible):
        fp = int(((eligible["selected"]) & (eligible["Y"] == 0)).sum())
        fn = int(((~eligible["selected"]) & (eligible["Y"] == 1)).sum())
        for ratio in (1, 5, 10):
            policy_costs.append({"false_negative_cost_ratio": ratio, "fp": fp, "fn": fn,
                                 "evaluated_rows": len(eligible),
                                 "cost_per_observed_record": (fp + ratio * fn) / len(eligible)})
    return {
        "schema_version": 1, "kind": "credit_evaluate", "evidence_kind": "delayed_labels",
        "supports_oot": False, "study_id": scored.get("study_id"),
        "model_job_id": scored.get("model_job_id"), "prediction_context": context,
        "evaluation_as_of": cutoff,
        "score_evidence_kind": scored.get("evidence_kind"),
        "coverage": {
            "scored_rows": len(scores), "label_rows": len(labels),
            "matched_label_rows": len(matching),
            "unmatched_label_rows": len(labels) - len(matching),
            "not_returned_rows": len(scores) - len(matching),
            "not_yet_available_rows": len(matching) - int(arrived.sum()),
            "not_yet_matured_rows": 0 if matured else len(scores),
            "eligible_rows": len(eligible), "eligible_fraction": len(eligible) / len(scores),
            "complete": len(eligible) == len(scores),
        },
        "metrics": metrics, "subgroups": subgroups,
        "undefined_reasons": metrics["undefined_reasons"] if metrics else {
            "metrics": "no mature labels available by the evaluation date"},
        "review_policy": {
            "requested_fraction": 0.1, "selected_rows": capacity,
            "realized_fraction": capacity / len(scores),
            "ranking": "probability descending, ID ascending; ceil(10% of scored rows)",
            "selected_ids": selected, "selected_eligible_rows": len(eligible_selected),
            "selected_unobserved_rows": capacity - len(eligible_selected),
            "selected_label_coverage": len(eligible_selected) / capacity,
            "observed_event_count": observed_events, "captured_observed_events": captured,
            "observed_precision": captured / len(eligible_selected) if len(eligible_selected) else None,
            "observed_event_capture": captured / observed_events if observed_events else None,
            "cost_scenarios": policy_costs,
            "undefined_reasons": {
                **({"observed_precision": "no eligible labels among selected records"}
                   if not len(eligible_selected) else {}),
                **({"observed_event_capture": "no events among eligible labels"}
                   if not observed_events else {}),
            },
        },
        "limitations": [
            "Metrics describe only matched, mature labels available by evaluation_as_of.",
            "Incomplete label return can select a biased subset; absent labels are never zero-filled.",
            "Maturity and label-availability diagnostics overlap; they are not disjoint counts.",
            "The review queue is fixed before labels; costs are hypothetical and do not measure intervention benefit.",
            "A scored batch can overlap training data; its returned-label metrics are not a new holdout result.",
            "Dates are operator-supplied; this evaluation does not establish real OOT or online performance.",
        ],
    }
