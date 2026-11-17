"""Synthetic recovery and temporal-information boundaries, not customer evidence."""

import copy
import csv
import io
import json
import math
from datetime import date
from pathlib import Path

import pytest

from bank_risk.alm_behavior import project_nmd
from bank_risk.alm_calibration import (
    COLUMNS,
    analyze_behavior_validation,
    synthetic_observations,
    validate_observations,
)


def config():
    path = Path(__file__).parents[2] / "asset-liability/configs/behavior_validation.json"
    return json.loads(path.read_text())


def encode(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def provided(book):
    result = copy.deepcopy(book)
    result["source"] = {"kind": "provided_csv", "description": "Test observations only, not customer data."}
    return result


def test_noiseless_synthetic_recovery_and_independent_survival_calculation():
    book = config()
    book["source"]["rate_noise_bps"] = 0
    before = copy.deepcopy(book)
    result = analyze_behavior_validation(book)
    assert result["synthetic"]
    assert result["observations"] == 120
    truth = {p["name"]: p for p in book["source"]["products"]}
    for product in result["products"]:
        target = truth[product["product"]]
        fitted = product["fit"]
        assert fitted["lag_months"] == target["lag_months"]
        assert fitted["beta"] == pytest.approx(target["beta"], abs=1e-12)
        assert fitted["intercept"] == pytest.approx(target["intercept"], abs=1e-12)
        assert fitted["annual_runoff"] == pytest.approx(target["annual_runoff"], abs=1e-12)
        assert product["train_months"] == 45
        assert product["validation_months"] == 12
        assert product["train_last"] == "2024-12"
        assert product["validation_first"] == "2025-01"
        january = product["predictions"][0]
        expected = january["opening_balance"] * (1-math.exp(math.log(1-target["annual_runoff"])*31/365))
        assert january["fitted_runoff"] == pytest.approx(expected, abs=1e-8)
        assert product["rate_metrics"]["fitted"]["rmse_bps"] < 1e-9
        assert product["runoff_metrics"]["fitted"]["mae_amount"] < 1e-8
        assert len(product["rate_sensitivity"]) == 16
        assert len(product["runoff_sensitivity"]) == 4
    assert book == before
    json.dumps(result, allow_nan=False)


def test_noisy_recovery_has_explicit_labels_and_naive_benchmarks():
    result = analyze_behavior_validation(config())
    assert result["source"]["kind"] == "synthetic"
    for product in result["products"]:
        assert product["fit"]["beta_identified"]
        scores = product["rate_metrics"]
        assert scores["fitted"]["rmse_bps"] < 2
        assert scores["fitted"]["rmse_bps"] < scores["train_mean"]["rmse_bps"]
        assert scores["fitted"]["rmse_bps"] < scores["persistence"]["rmse_bps"]
        # Constant synthetic survival makes persistence just as effective.
        assert product["runoff_metrics"]["persistence"]["mae_amount"] < 1e-8


def test_recovered_single_pool_parameters_agree_with_existing_nmd_cashflow_model():
    book = config()
    book["source"]["rate_noise_bps"] = 0
    book["source"]["products"] = book["source"]["products"][:1]
    book["source"]["products"][0]["monthly_new_money"] = 0
    rows = synthetic_observations(book["source"])
    fitted = analyze_behavior_validation(book)["products"][0]["fit"]
    spec = {"name": "equivalent-single-pool", "balance": rows[0]["opening_balance"],
            "initial_rate": rows[0]["customer_rate"], "initial_reference_rate": rows[0]["reference_rate"],
            "beta": fitted["beta"], "lag_months": fitted["lag_months"], "core_fraction": 1.,
            "core_runoff_annual": fitted["annual_runoff"], "noncore_runoff_annual": fitted["annual_runoff"],
            "terminal_months": 61}
    references = {row["month"]: row["reference_rate"] for row in rows}
    _, projected = project_nmd(spec, date(2021, 1, 1),
                               lambda start, end: references.get(start.strftime("%Y-%m"), rows[-1]["reference_rate"]),
                               lambda day: day, behavior_mode="fixed")
    for observed, modeled in zip(rows, projected[:-1], strict=True):
        assert observed["customer_rate"] == pytest.approx(modeled["coupon_rate"], abs=1e-12)
        assert observed["runoff"] == pytest.approx(modeled["principal_amount"], abs=1e-8)
        assert observed["closing_balance"] == pytest.approx(modeled["closing_principal"], abs=1e-7)


def test_csv_and_generator_paths_agree_without_mutating_observations():
    book = config()
    rows = synthetic_observations(book["source"])
    before = copy.deepcopy(rows)
    a = analyze_behavior_validation(book)
    b = analyze_behavior_validation(provided(book), encode(rows))
    assert a["products"] == b["products"]
    assert not b["synthetic"]
    assert rows == before


def test_future_outcomes_cannot_change_frozen_fit_or_fitted_forecasts():
    book = config()
    rows = synthetic_observations(book["source"])
    specification = provided(book)
    a = analyze_behavior_validation(specification, encode(rows))
    for row in rows:
        if row["month"] >= "2025-01":
            row["customer_rate"] += .025
    b = analyze_behavior_validation(specification, encode(rows))
    for before, after in zip(a["products"], b["products"], strict=True):
        assert before["fit"] == after["fit"]
        assert before["candidates"] == after["candidates"]
        assert [p["fitted_rate"] for p in before["predictions"]] == [p["fitted_rate"] for p in after["predictions"]]
        assert after["rate_metrics"]["fitted"]["rmse_bps"] > 200


def test_late_training_outcomes_are_excluded_and_persistence_uses_known_history():
    book = config()
    rows = synthetic_observations(book["source"])
    for row in rows:
        if row["month"] == "2024-12":
            row["available_at"] = "2025-02-05"
    a = analyze_behavior_validation(provided(book), encode(rows))
    for row in rows:
        if row["month"] == "2024-12":
            row["customer_rate"] += .1
    b = analyze_behavior_validation(provided(book), encode(rows))
    for first, second in zip(a["products"], b["products"], strict=True):
        assert first["fit"] == second["fit"]
        assert first["training_unavailable_months"] == 1
        assert first["train_last"] == "2024-11"
        january = first["predictions"][0]
        assert january["persistence_source_month"] == "2024-11"
        assert january["persistence_rate"] == second["predictions"][0]["persistence_rate"]


def test_unavailable_validation_outcomes_are_not_scored():
    book = config()
    rows = synthetic_observations(book["source"])
    for row in rows:
        if row["month"] == "2025-12":
            row["available_at"] = "2026-01-10"
    result = analyze_behavior_validation(provided(book), encode(rows))
    assert all(p["validation_months"] == 11 and p["validation_last"] == "2025-11" for p in result["products"])


def test_flat_reference_does_not_claim_identified_beta_or_lag():
    book = config()
    rows = synthetic_observations(book["source"])
    for row in rows:
        row["reference_rate"] = .02
    result = analyze_behavior_validation(provided(book), encode(rows))
    for product in result["products"]:
        assert not product["fit"]["beta_identified"]
        assert product["fit"]["beta"] == 0
        assert product["fit"]["lag_months"] == 0
        assert product["rate_metrics"]["fitted"] == product["rate_metrics"]["train_mean"]


@pytest.mark.parametrize("defect", ["balance", "continuity", "duplicate", "missing_month", "future_reference",
                                    "early_outcome", "terminal", "nonfinite"])
def test_bad_observation_contract_is_rejected(defect):
    rows = synthetic_observations(config()["source"])
    if defect == "balance":
        rows[0]["closing_balance"] += 1
    elif defect == "continuity":
        rows[0]["new_money"] += 1
        rows[0]["closing_balance"] += 1
    elif defect == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif defect == "missing_month":
        rows.pop(20)
    elif defect == "future_reference":
        rows[0]["reference_available_at"] = "2021-01-02"
    elif defect == "early_outcome":
        rows[0]["available_at"] = "2021-01-30"
    elif defect == "terminal":
        rows[0]["runoff"] = rows[0]["opening_balance"]
        rows[0]["closing_balance"] = rows[0]["new_money"]
    else:
        rows[0]["reference_rate"] = float("nan")
    with pytest.raises(ValueError):
        validate_observations(rows)


@pytest.mark.parametrize("raw", [b"", b"product,product\nA,A\n", b"x,y\n1,2,3\n", b"\xff"])
def test_invalid_csv_has_context(raw):
    with pytest.raises(ValueError, match="observation CSV"):
        analyze_behavior_validation(provided(config()), raw)


def test_source_and_configuration_fail_explicitly():
    book = config()
    with pytest.raises(ValueError, match="external raw"):
        analyze_behavior_validation(book, b"input")
    with pytest.raises(ValueError, match="raw bytes"):
        analyze_behavior_validation(provided(book))
    book["train_end"] = "2024-12-30"
    with pytest.raises(ValueError, match="month-end"):
        analyze_behavior_validation(book)
    book = config()
    book["fit"]["min_train_months"] = 60
    with pytest.raises(ValueError, match="insufficient"):
        analyze_behavior_validation(book)


def test_sensitivity_scores_do_not_select_the_frozen_estimator():
    book = config()
    before = analyze_behavior_validation(book)
    book["sensitivity"]["beta"] = [1.]
    book["sensitivity"]["annual_runoff"] = [1.]
    after = analyze_behavior_validation(book)
    for a, b in zip(before["products"], after["products"], strict=True):
        assert a["fit"] == b["fit"]
        assert a["predictions"] == b["predictions"]
        assert len(b["rate_sensitivity"]) == 4
        assert b["runoff_sensitivity"][0]["annual_runoff"] == 1
