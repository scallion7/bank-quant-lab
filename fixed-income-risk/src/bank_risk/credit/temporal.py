"""Small explicit monthly contracts for synthetic time-mechanism verification.

This is not a source adapter, a survival estimator, or evidence of real OOT
performance. Month-end observation states and their availability dates differ.
"""

from __future__ import annotations

import calendar
import copy
import re
from datetime import date


def _month(value: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}", value):
        raise ValueError("observation_month must use YYYY-MM")
    year, month = map(int, value.split("-"))
    date(year, month, 1)
    return year * 12 + month - 1


def _month_text(index: int) -> str:
    year, month = divmod(index, 12)
    return f"{year:04d}-{month + 1:02d}"


def _month_end(index: int) -> date:
    year, month = divmod(index, 12)
    return date(year, month + 1, calendar.monthrange(year, month + 1)[1])


def _day(value: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("availability and cutoff dates must use YYYY-MM-DD")
    return date.fromisoformat(value)


def _records(records: list[dict]) -> tuple[str, dict[int, dict]]:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list")
    rows, identifiers = {}, set()
    required = {"loan_id", "observation_month", "available_at", "event", "exit_reason"}
    for row in records:
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError("monthly record is missing required fields")
        if not isinstance(row["loan_id"], str) or not row["loan_id"]:
            raise ValueError("loan_id must be a nonempty string")
        identifiers.add(row["loan_id"])
        month, availability = _month(row["observation_month"]), _day(row["available_at"])
        if month in rows:
            raise ValueError("duplicate loan-month record")
        if availability < _month_end(month):
            raise ValueError("month-end state cannot be available before month end")
        if row["event"] is not None and not isinstance(row["event"], bool):
            raise ValueError("event must be boolean or None for unknown")
        if row["exit_reason"] is not None and (
                not isinstance(row["exit_reason"], str) or not row["exit_reason"]):
            raise ValueError("exit_reason must be None or a nonempty string")
        if row["event"] and row["exit_reason"] is not None:
            raise ValueError("event and exit in the same month have unknown ordering")
        if "features" in row and not isinstance(row["features"], dict):
            raise ValueError("features must be an object")
        rows[month] = row
    if len(identifiers) != 1:
        raise ValueError("one loan is required per trajectory")
    return next(iter(identifiers)), rows


def features_as_of(records: list[dict], prediction_at: str) -> dict | None:
    """Select the latest month-end state actually available at prediction time."""
    identifier, rows = _records(records)
    cutoff = _day(prediction_at)
    available = [month for month, row in rows.items()
                 if _month_end(month) <= cutoff and _day(row["available_at"]) <= cutoff]
    if not available:
        return None
    row = rows[max(available)]
    return {
        "loan_id": identifier, "observation_month": row["observation_month"],
        "available_at": row["available_at"], "features": copy.deepcopy(row.get("features", {})),
    }


def label_window(records: list[dict], observation_month: str, horizon_months: int) -> dict:
    """Label first event before prepayment in (t,t+h], with explicit censoring.

    Earlier known events/exits exclude the loan. A missing/unknown earlier
    outcome prevents a later event from being treated as fully observed.
    """
    if (isinstance(horizon_months, bool) or not isinstance(horizon_months, int)
            or not 1 <= horizon_months <= 120):
        raise ValueError("horizon_months must be an integer in [1, 120]")
    identifier, rows = _records(records)
    start = _month(observation_month)
    end = start + horizon_months
    result = {
        "loan_id": identifier, "observation_month": observation_month,
        "label_end": _month_end(end).isoformat(), "horizon_months": horizon_months,
        "state": None, "label": None, "label_available_at": None,
        "event_month": None, "exit_reason": None, "censor_reason": None,
        "reason": None, "observed_months": 0,
    }

    def finish(state, reason, *, label=None, available=None, event_month=None, exit_reason=None):
        result.update(state=state, reason=reason, label=label,
                      label_available_at=available, event_month=event_month,
                      exit_reason=exit_reason,
                      censor_reason=reason if state == "censored" else None)
        return result

    if start not in rows:
        return finish("excluded", "missing_baseline")
    if rows[start]["event"] is None:
        return finish("excluded", "unknown_baseline_state")
    if any(row["event"] for month, row in rows.items() if month <= start):
        return finish("excluded", "prior_event")
    if any(row["exit_reason"] is not None for month, row in rows.items() if month <= start):
        return finish("excluded", "prior_exit")
    availability = _day(rows[start]["available_at"])
    for month in range(start + 1, end + 1):
        if month not in rows:
            reason = "missing_month" if any(later > month for later in rows) else "observation_end"
            return finish("censored", reason)
        row = rows[month]
        availability = max(availability, _day(row["available_at"]))
        result["observed_months"] += 1
        if row["event"] is None:
            return finish("censored", "unknown_event_state")
        if row["event"]:
            return finish("event", "event_before_exit", label=1,
                          available=availability.isoformat(), event_month=_month_text(month))
        if row["exit_reason"] == "prepaid":
            return finish("competing_exit", "prepaid_before_event", label=0,
                          available=availability.isoformat(), exit_reason="prepaid")
        if row["exit_reason"] is not None:
            return finish("censored", "unknown_exit", exit_reason=row["exit_reason"])
    return finish("non_event", "complete_window", label=0, available=availability.isoformat())


def eligible_training_labels(labels: list[dict], training_cutoff: str) -> list[dict]:
    """Known terminal outcomes may mature early; complete negatives need the full window."""
    cutoff = _day(training_cutoff)
    return [copy.deepcopy(label) for label in labels
            if label.get("state") in ("event", "competing_exit", "non_event")
            and label.get("label_available_at") is not None
            and _day(label["label_available_at"]) <= cutoff]


def validate_temporal_splits(splits: dict, cutoffs: dict, *, isolate_loans: bool = True) -> dict:
    """Validate calendar ordering, label availability, and optional loan isolation.

    Train/calibration/test are required; tune may be placed between train and
    calibration. Each pre-test cutoff precedes the next split's first month end.
    """
    names = ["train", "tune", "calibration", "test"] if "tune" in splits else [
        "train", "calibration", "test"]
    if set(splits) != set(names) or set(cutoffs) != set(names[:-1]):
        raise ValueError("time splits require train/calibration/test and pre-test cutoffs")
    seen, previous_max, previous_cutoff = set(), None, None
    counts = {}
    for name in names:
        labels = splits[name]
        if not isinstance(labels, list) or not labels:
            raise ValueError("each time split must be nonempty")
        months = [_month(row["observation_month"]) for row in labels]
        identifiers = {row["loan_id"] for row in labels}
        if len({(row["loan_id"], row["observation_month"]) for row in labels}) != len(labels):
            raise ValueError("duplicate loan-month in time split")
        if previous_max is not None and min(months) <= previous_max:
            raise ValueError("calendar-month split intervals overlap or are unordered")
        if previous_cutoff is not None and previous_cutoff >= _month_end(min(months)):
            raise ValueError("prior label cutoff must precede the next scoring month end")
        if isolate_loans and seen & identifiers:
            raise ValueError("loan identity crosses isolated time splits")
        if name != "test":
            cutoff = _day(cutoffs[name])
            if len(eligible_training_labels(labels, cutoffs[name])) != len(labels):
                raise ValueError("unavailable or censored labels in development split")
            if cutoff < _month_end(max(months)):
                raise ValueError("fit cutoff precedes its observation months")
            previous_cutoff = cutoff
        previous_max = max(months)
        seen.update(identifiers)
        counts[name] = len(labels)
    return {"passed": True, "counts": counts, "loan_isolation": isolate_loans,
            "unit": "calendar_month", "cutoffs": dict(cutoffs)}


def _trajectory(loan_id: str, start: str, length: int) -> list[dict]:
    first = _month(start)
    return [{"loan_id": loan_id, "observation_month": _month_text(first + i),
             "available_at": _month_end(first + i).isoformat(), "event": False,
             "exit_reason": None, "features": {"balance": 100 - i}}
            for i in range(length)]


def run_temporal_checks() -> dict:
    """Execute hand-specified boundary examples and return one synthetic report."""
    checks = []

    def check(name, actual, expected):
        checks.append({"name": name, "passed": actual == expected,
                       "expected": expected, "actual": actual})

    rows = _trajectory("L1", "2020-01", 5)
    check("complete_window", label_window(rows, "2020-01", 3)["state"], "non_event")
    check("calendar_end", label_window(rows, "2020-01", 1)["label_end"], "2020-02-29")
    for position, name, expected in ((0, "event_at_origin", "excluded"),
                                     (1, "event_first_month", "event"),
                                     (3, "event_last_month", "event"),
                                     (4, "event_outside_window", "non_event")):
        example = copy.deepcopy(rows)
        example[position]["event"] = True
        check(name, label_window(example, "2020-01", 3)["state"], expected)
    example = copy.deepcopy(rows)
    example[1]["exit_reason"] = "prepaid"
    example[3]["event"] = True
    check("prepayment_competes", label_window(example, "2020-01", 3)["state"],
          "competing_exit")
    check("short_observation", label_window(rows[:2], "2020-01", 3)["censor_reason"],
          "observation_end")
    check("missing_month", label_window([rows[0], *rows[2:]], "2020-01", 3)["censor_reason"],
          "missing_month")
    example = copy.deepcopy(rows)
    example[1]["event"] = None
    check("unknown_state", label_window(example, "2020-01", 3)["state"], "censored")
    example = copy.deepcopy(rows)
    example[1]["exit_reason"] = "sold_unknown"
    check("unknown_exit", label_window(example, "2020-01", 3)["state"], "censored")
    original = features_as_of(rows, "2020-02-29")
    example = copy.deepcopy(rows)
    example[3]["features"]["balance"] = 9999
    check("future_features_do_not_change_past", features_as_of(example, "2020-02-29"), original)
    example[1]["available_at"] = "2020-03-02"
    check("delayed_feature_unavailable", features_as_of(example, "2020-02-29")["observation_month"],
          "2020-01")
    full = label_window(rows, "2020-01", 3)
    check("immature_label_excluded", len(eligible_training_labels([full], "2020-03-31")), 0)
    check("mature_label_allowed", len(eligible_training_labels([full], "2020-04-30")), 1)
    example = copy.deepcopy(rows)
    example[1]["event"] = True
    example[1]["exit_reason"] = "prepaid"
    try:
        label_window(example, "2020-01", 3)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check("same_month_event_exit_rejected", rejected, True)
    splits = {
        name: [label_window(_trajectory(identifier, month, 3), month, 2)]
        for name, identifier, month in (("train", "T", "2018-01"),
                                        ("calibration", "C", "2019-01"),
                                        ("test", "E", "2020-01"))
    }
    cutoffs = {"train": "2018-12-31", "calibration": "2019-12-31"}
    check("calendar_split", validate_temporal_splits(splits, cutoffs)["passed"], True)
    for name, changed in (("unavailable_training_label", copy.deepcopy(splits)),
                          ("loan_crosses_split", copy.deepcopy(splits))):
        if name == "unavailable_training_label":
            changed["train"][0]["label_available_at"] = "2019-02-28"
        else:
            changed["test"][0]["loan_id"] = "T"
        try:
            validate_temporal_splits(changed, cutoffs)
        except ValueError:
            rejected = True
        else:
            rejected = False
        check(name, rejected, True)
    return {
        "schema_version": 1, "task": "credit_temporal",
        "evidence_kind": "synthetic_mechanism", "passed": all(row["passed"] for row in checks),
        "checks": checks,
        "conventions": {
            "target": "event in (observation_month, observation_month+horizon] before prepayment",
            "prepayment": "observed competing terminal outcome, label 0",
            "censoring": "missing month, unknown event/exit, incomplete observation",
            "availability": "maximum reporting date of the necessary observation prefix",
            "simultaneous_event_exit": "rejected because within-month ordering is unknown",
            "evidence": "deterministic synthetic boundary cases, no fitted model",
        },
        "limitations": ["These cases validate mechanisms, not real loan OOT performance.",
                        "No real temporal dataset, survival model, or online labels are connected."],
    }
