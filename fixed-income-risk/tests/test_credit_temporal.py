"""Calendar, censoring and information-time tests, not model-performance tests."""

import copy
import json

import pytest

from bank_risk.credit.temporal import (
    eligible_training_labels,
    features_as_of,
    label_window,
    run_temporal_checks,
    validate_temporal_splits,
)


@pytest.fixture
def records():
    return [
        {"loan_id": "L1", "observation_month": "2020-01", "available_at": "2020-01-31",
         "event": False, "exit_reason": None, "features": {"balance": 100}},
        {"loan_id": "L1", "observation_month": "2020-02", "available_at": "2020-03-02",
         "event": False, "exit_reason": None, "features": {"balance": 90}},
        {"loan_id": "L1", "observation_month": "2020-03", "available_at": "2020-03-31",
         "event": False, "exit_reason": None, "features": {"balance": 80}},
        {"loan_id": "L1", "observation_month": "2020-04", "available_at": "2020-05-06",
         "event": False, "exit_reason": None, "features": {"balance": 70}},
    ]


def test_window_uses_calendar_month_and_reporting_lag(records):
    one_month = label_window(records, "2020-01", 1)
    assert one_month["label_end"] == "2020-02-29"
    assert one_month["state"] == "non_event"
    assert one_month["label_available_at"] == "2020-03-02"
    full = label_window(records, "2020-01", 3)
    assert full["label_available_at"] == "2020-05-06"
    assert eligible_training_labels([full], "2020-05-05") == []
    assert eligible_training_labels([full], "2020-05-06") == [full]


def test_positive_matures_at_observed_event_but_horizon_stays_fixed(records):
    records[1]["event"] = True
    label = label_window(records, "2020-01", 3)
    assert label["label"] == 1
    assert label["event_month"] == "2020-02"
    assert label["label_end"] == "2020-04-30"
    assert label["label_available_at"] == "2020-03-02"
    assert eligible_training_labels([label], "2020-03-02") == [label]


def test_label_availability_is_max_of_needed_prefix(records):
    records[1]["available_at"] = "2020-06-01"
    records[2]["event"] = True
    label = label_window(records, "2020-01", 3)
    assert label["label_available_at"] == "2020-06-01"


def test_prepayment_is_a_competing_outcome_not_censoring(records):
    records[1]["exit_reason"] = "prepaid"
    records[3]["event"] = True
    label = label_window(records, "2020-01", 3)
    assert label["state"] == "competing_exit"
    assert label["label"] == 0
    assert label["label_available_at"] == "2020-03-02"
    assert label["censor_reason"] is None


def test_event_at_origin_is_excluded_and_event_outside_window_does_not_leak(records):
    records[0]["event"] = True
    assert label_window(records, "2020-01", 2)["reason"] == "prior_event"
    records[0]["event"] = False
    records[3]["event"] = True
    assert label_window(records, "2020-01", 2)["state"] == "non_event"


@pytest.mark.parametrize("kind,reason", [
    ("gap", "missing_month"), ("truncate", "observation_end"),
    ("unknown_event", "unknown_event_state"), ("unknown_exit", "unknown_exit"),
])
def test_unobserved_outcomes_are_not_good_loans(records, kind, reason):
    if kind == "gap":
        del records[1]
        records[1]["event"] = True
    elif kind == "truncate":
        records = records[:2]
    elif kind == "unknown_event":
        records[1]["event"] = None
    else:
        records[1]["exit_reason"] = "sold_unknown"
    label = label_window(records, "2020-01", 3)
    assert label["state"] == "censored"
    assert label["label"] is None
    assert label["censor_reason"] == reason
    assert eligible_training_labels([label], "2030-12-31") == []


def test_as_of_features_respect_availability_and_are_copied(records):
    assert features_as_of(records, "2019-12-31") is None
    before = features_as_of(records, "2020-02-29")
    assert before["observation_month"] == "2020-01"
    changed = copy.deepcopy(records)
    changed[-1]["features"]["balance"] = -1_000_000
    assert features_as_of(changed, "2020-02-29") == before
    assert features_as_of(records, "2020-03-02")["features"]["balance"] == 90
    before["features"]["balance"] = 0
    assert records[0]["features"]["balance"] == 100


@pytest.mark.parametrize("problem", ["duplicate", "other_loan", "event_exit", "early_available"])
def test_invalid_monthly_records_fail_explicitly(records, problem):
    if problem == "duplicate":
        records.append(records[1])
    elif problem == "other_loan":
        records[1]["loan_id"] = "other"
    elif problem == "event_exit":
        records[1].update(event=True, exit_reason="prepaid")
    else:
        records[1]["available_at"] = "2020-02-01"
    with pytest.raises(ValueError):
        label_window(records, "2020-01", 2)


def _split_label(loan, month, available):
    return {"loan_id": loan, "observation_month": month, "label_available_at": available,
            "state": "event", "label": 1}


@pytest.fixture
def splits():
    return {"train": [_split_label("A", "2018-01", "2018-04-30")],
            "calibration": [_split_label("B", "2019-01", "2019-04-30")],
            "test": [_split_label("C", "2020-01", "2020-04-30")]}


def test_calendar_split_and_loan_isolation(splits):
    cutoffs = {"train": "2018-12-31", "calibration": "2019-12-31"}
    assert validate_temporal_splits(splits, cutoffs)["passed"]
    splits["test"][0]["loan_id"] = "A"
    with pytest.raises(ValueError, match="loan identity"):
        validate_temporal_splits(splits, cutoffs)
    assert validate_temporal_splits(splits, cutoffs, isolate_loans=False)["passed"]


def test_early_training_date_is_insufficient_when_label_is_not_available(splits):
    splits["train"][0]["label_available_at"] = "2019-02-28"
    with pytest.raises(ValueError, match="unavailable"):
        validate_temporal_splits(splits, {"train": "2018-12-31", "calibration": "2019-12-31"})


def test_fit_after_next_scoring_time_and_overlapping_months_are_rejected(splits):
    with pytest.raises(ValueError, match="prior label cutoff"):
        validate_temporal_splits(splits, {"train": "2019-02-28", "calibration": "2019-12-31"})
    splits["calibration"][0]["observation_month"] = "2018-01"
    with pytest.raises(ValueError, match="calendar-month"):
        validate_temporal_splits(splits, {"train": "2018-12-31", "calibration": "2019-12-31"})


def test_synthetic_report_exercises_hand_specified_cases():
    report = run_temporal_checks()
    assert report["passed"]
    assert len(report["checks"]) >= 15
    assert report["evidence_kind"] == "synthetic_mechanism"
    assert all(check["passed"] for check in report["checks"])
    json.dumps(report, allow_nan=False)
