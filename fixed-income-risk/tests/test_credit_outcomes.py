"""Delayed labels must not alter scoring, review selection, or cohort membership."""

import copy
import json

import pandas as pd
import pytest

from bank_risk.credit.outcomes import evaluate_outcomes, horizon_end, parse_labels


@pytest.fixture
def scored():
    return {
        "schema_version": 1, "kind": "credit_score", "study_id": "test",
        "model_job_id": 7, "evidence_kind": "synthetic_fixture", "row_count": 4,
        "prediction_context": {"as_of": "2024-01-31", "horizon_months": 1},
        "predictions": [
            {"ID": 3, "probability": 0.9, "groups": {"X2": 2, "X3": 1, "X4": 1}},
            {"ID": 1, "probability": 0.9, "groups": {"X2": 1, "X3": 2, "X4": 2}},
            {"ID": 2, "probability": 0.1, "groups": {"X2": 1, "X3": 2, "X4": 2}},
            {"ID": 4, "probability": 0.3, "groups": {"X2": 2, "X3": 1, "X4": 1}},
        ],
    }


@pytest.fixture
def labels():
    return parse_labels(
        b"ID,observation_date,horizon_months,Y,label_available_at\n"
        b"1,2024-01-31,1,1,2024-02-29\n"
        b"2,2024-01-31,1,0,2024-02-29\n"
        b"3,2024-01-31,1,1,2024-02-29\n"
        b"4,2024-01-31,1,0,2024-02-29\n"
    )


@pytest.mark.parametrize(("start", "expected"), [
    ("2024-01-31", "2024-02-29"), ("2023-01-31", "2023-02-28"),
    ("2024-12-31", "2025-01-31"), ("2024-09-30", "2024-10-30"),
])
def test_horizon_calendar_clipping(start, expected):
    assert horizon_end(start) == expected


@pytest.mark.parametrize(("start", "months"), [
    ("2024-02-30", 1), ("2024-2-01", 1), ("2024-01-01T00:00:00", 1),
    ("9999-12-01", 1), ("2024-01-01", 2), ("2024-01-01", True),
])
def test_horizon_requires_strict_date_and_current_prediction_target(start, months):
    with pytest.raises(ValueError):
        horizon_end(start, months)


def test_full_batch_metrics_and_label_independent_review_tie(scored, labels):
    result = evaluate_outcomes(scored, labels, "2024-02-29")
    assert result["coverage"]["complete"]
    assert result["metrics"]["brier"] == pytest.approx(0.03)
    assert result["metrics"]["roc_auc"] == 1
    assert result["review_policy"]["selected_ids"] == [1]
    assert result["review_policy"]["observed_event_capture"] == 0.5
    assert result["review_policy"]["observed_precision"] == 1
    assert result["review_policy"]["realized_fraction"] == 0.25
    assert result["review_policy"]["cost_scenarios"][1]["cost_per_observed_record"] == 1.25
    assert result["supports_oot"] is False
    assert result["score_evidence_kind"] == "synthetic_fixture"
    json.dumps(result, allow_nan=False)


def test_no_outcome_is_observable_before_full_horizon(scored, labels):
    result = evaluate_outcomes(scored, labels, "2024-02-28")
    assert result["coverage"]["not_yet_matured_rows"] == 4
    assert result["coverage"]["not_yet_available_rows"] == 4
    assert result["coverage"]["eligible_rows"] == 0
    assert result["metrics"] is None
    assert all(row["metrics"] is None for row in result["subgroups"])
    assert result["review_policy"]["observed_precision"] is None
    assert result["review_policy"]["selected_ids"] == [1]
    json.dumps(result, allow_nan=False)


def test_future_arrival_cannot_be_used_and_missing_label_is_not_negative(scored, labels):
    labels.loc[labels.ID == 1, "label_available_at"] = "2024-03-02"
    labels = labels.loc[labels.ID != 4]
    first = evaluate_outcomes(scored, labels, "2024-03-01")
    coverage = first["coverage"]
    assert coverage["not_returned_rows"] == 1
    assert coverage["not_yet_available_rows"] == 1
    assert coverage["eligible_rows"] == 2
    assert coverage["eligible_fraction"] == 0.5
    assert first["metrics"]["event_rate"] == 0.5
    assert first["review_policy"]["selected_ids"] == [1]
    assert first["review_policy"]["selected_label_coverage"] == 0
    assert first["review_policy"]["observed_precision"] is None
    assert first["review_policy"]["observed_event_capture"] == 0
    later = evaluate_outcomes(scored, labels, "2024-03-02")
    assert later["coverage"]["eligible_rows"] == 3
    assert later["review_policy"]["selected_ids"] == [1]
    assert later["review_policy"]["observed_event_capture"] == 0.5


def test_wrong_observation_or_unknown_id_is_unmatched(scored, labels):
    labels.loc[labels.ID == 1, "ID"] = 99
    labels.loc[labels.ID == 4, "observation_date"] = "2024-01-30"
    result = evaluate_outcomes(scored, labels, "2024-03-01")
    assert result["coverage"]["unmatched_label_rows"] == 2
    assert result["coverage"]["not_returned_rows"] == 2
    assert result["metrics"]["count"] == 2


def test_empty_arrival_batch_is_valid_and_explains_missing_metrics(scored):
    empty = parse_labels(b"ID,observation_date,horizon_months,Y,label_available_at\n")
    result = evaluate_outcomes(scored, empty, "2024-03-01")
    assert result["coverage"]["not_returned_rows"] == 4
    assert result["metrics"] is None
    assert "metrics" in result["undefined_reasons"]
    assert result["review_policy"]["observed_event_capture"] is None
    assert result["review_policy"]["cost_scenarios"] == []


def test_single_class_and_unobserved_group_keep_defined_probability_metrics(scored, labels):
    labels = labels.loc[labels.ID == 2]
    result = evaluate_outcomes(scored, labels, "2024-03-01")
    assert result["metrics"]["brier"] == pytest.approx(0.01)
    assert result["metrics"]["roc_auc"] is None
    assert "roc_auc" in result["metrics"]["undefined_reasons"]
    observed = next(row for row in result["subgroups"] if row["group"] == "X2" and row["value"] == 1)
    missing = next(row for row in result["subgroups"] if row["group"] == "X2" and row["value"] == 2)
    assert observed["label_coverage"] == 0.5
    assert "roc_auc" in observed["undefined_reasons"]
    assert missing["metrics"] is None
    assert "metrics" in missing["undefined_reasons"]
    json.dumps(result, allow_nan=False)


def test_queue_is_invariant_to_label_values_return_pattern_and_row_order(scored, labels):
    before_scores, before_labels = copy.deepcopy(scored), labels.copy(deep=True)
    first = evaluate_outcomes(scored, labels, "2024-03-01")
    changed = labels.copy()
    changed["Y"] = 1 - changed["Y"]
    changed = changed.loc[changed.ID != 1].iloc[::-1]
    scored["predictions"].reverse()
    second = evaluate_outcomes(scored, changed, "2024-03-01")
    assert first["review_policy"]["selected_ids"] == second["review_policy"]["selected_ids"] == [1]
    assert labels.equals(before_labels)
    scored["predictions"].reverse()
    assert scored == before_scores


@pytest.mark.parametrize("line", [
    "1,2024-01-31,1,,2024-02-29", "1,2024-01-31,1,2,2024-02-29",
    "0,2024-01-31,1,1,2024-02-29", "1,2024-01-31,1,1,2024-02-28",
    "1,2024-01-31,2,1,2024-03-31", "1,2024-01-31,1,1,",
    "1,2024-01-31,1,1,2024-2-29", "1,2024-01-31,1,1,2024-02-29,extra",
])
def test_label_csv_rejects_invalid_fields(line):
    raw = ("ID,observation_date,horizon_months,Y,label_available_at\n" + line + "\n").encode()
    with pytest.raises(ValueError):
        parse_labels(raw)


def test_duplicate_label_keys_are_rejected_even_if_the_labels_agree(labels, scored):
    duplicate = pd.concat([labels, labels.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate label"):
        parse_labels(duplicate.to_csv(index=False).encode())
    with pytest.raises(ValueError, match="duplicate label"):
        evaluate_outcomes(scored, duplicate, "2024-03-01")


@pytest.mark.parametrize("raw", [
    b"", b"ID,observation_date,horizon_months,Y,Y\n",
    b"ID,observation_date,horizon_months,Y,label_available_at,extra\n", b"\xff",
])
def test_label_csv_rejects_invalid_headers_and_encoding(raw):
    with pytest.raises(ValueError):
        parse_labels(raw)


@pytest.mark.parametrize("field,value", [
    ("probability", float("nan")), ("probability", float("inf")), ("probability", 1.1),
    ("probability", True), ("ID", 0), ("ID", 1.5), ("groups", {}),
])
def test_invalid_score_record_is_rejected(scored, labels, field, value):
    scored["predictions"][0][field] = value
    with pytest.raises(ValueError):
        evaluate_outcomes(scored, labels, "2024-03-01")


def test_legacy_scores_have_no_invented_dates(scored, labels):
    scored.pop("prediction_context")
    with pytest.raises(ValueError, match="explicit prediction_context"):
        evaluate_outcomes(scored, labels, "2024-03-01")


def test_score_identity_count_and_evaluation_date_are_checked(scored, labels):
    with pytest.raises(ValueError, match="cannot precede"):
        evaluate_outcomes(scored, labels, "2024-01-30")
    bad_count = {**scored, "row_count": 5}
    with pytest.raises(ValueError, match="row_count"):
        evaluate_outcomes(bad_count, labels, "2024-03-01")
    scored["predictions"][0]["ID"] = 1
    with pytest.raises(ValueError, match="duplicate IDs"):
        evaluate_outcomes(scored, labels, "2024-03-01")
