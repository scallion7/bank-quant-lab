"""Time availability, earned interest and persistent ALM rolling decisions."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import pytest
from test_alm_market import _body, _bundle, _put_body, _raw, _record

from bank_risk.alm_inputs import FIXING_ENDPOINT, InputStore
from bank_risk.alm_market import TERMS
from bank_risk.alm_rolling_market import bind_rolling_market, read_rolling_market
from bank_risk.alm_rolling_validation import analyze_rolling_validation, prepare_rolling_payload

PROTOCOL = Path(__file__).parents[2] / "asset-liability/configs/rolling_validation.json"


def _fixing_raw(rate, fetched_at, day="2026-11-16"):
    body = {"head": {"rep_code": "200"}, "data": {"startDateCN": day, "endDateCN": day},
            "records": [{"lfiProducDate": day, "frValueMap": {"date": day, "FR007": rate}}]}
    return json.dumps({"url": FIXING_ENDPOINT + "?" + urlencode({"startDate": day, "endDate": day}),
                       "fetched_at": fetched_at, "response_text": json.dumps(body)}).encode()


def _market_spec(kind, **fields):
    return {"kind": kind, "max_age_days": {"fr007_curve": 7, "fr007_fixing": 7, "lpr": 45}, **fields}


def test_official_market_index_freezes_each_source_and_rejects_late_or_stale_data(tmp_path):
    store = InputStore(tmp_path / "inputs.sqlite")
    original = _bundle()
    original_sha = store.put(_raw(original), "cfets")["sha256"]
    fixing_sha = store.put(_fixing_raw("1.42", "2026-11-16T05:00:00+00:00"), "fr007_fixings")["sha256"]
    spec = _market_spec("official", path="inputs.sqlite")
    day = date(2026, 11, 18)
    with pytest.raises(ValueError, match="no captured fr007_curve"):
        bind_rolling_market(spec, [date(2026, 11, 17)], tmp_path)
    frozen = bind_rolling_market(spec, [day], tmp_path)
    market = read_rolling_market(frozen, [day])
    curve, observation = market[day]
    assert curve.reference_date == day
    assert observation["fr007_fixing"] == pytest.approx(.0142)
    assert observation["references"]["fr007_curve"]["sha256"] == original_sha
    assert observation["references"]["fr007_fixing"]["sha256"] == fixing_sha
    assert observation["references"]["lpr"]["observed_on"] == "2026-10-20"
    assert observation["calibration"]["max_abs_quote_error_bps"] < 1e-7

    revised = _bundle()
    body = _body(revised, "fr007")
    body["records"][-1]["configPrice"][0] = "2.06"
    _put_body(revised, "fr007", body)
    revised["fr007"][0]["responses"][0]["fetched_at"] = "2026-11-18T16:00:00Z"
    revision = store.put(_raw(revised), "cfets")["sha256"]
    later_fixing = store.put(_fixing_raw("1.55", "2026-11-18T17:00:00Z"), "fr007_fixings")["sha256"]
    assert bind_rolling_market(spec, [day], tmp_path) == frozen
    assert read_rolling_market(frozen, [day]) == market
    later = bind_rolling_market(spec, [date(2026, 11, 19), date(2026, 11, 20)], tmp_path)["boundaries"]
    assert later["2026-11-19"]["fr007_curve"]["sha256"] == revision
    assert later["2026-11-19"]["fr007_fixing"]["sha256"] == fixing_sha
    assert later["2026-11-20"]["fr007_fixing"]["sha256"] == later_fixing
    with pytest.raises(ValueError, match="stale fr007_curve"):
        bind_rolling_market(spec, [date(2026, 11, 24)], tmp_path)


def test_synthetic_market_skips_later_capture_and_rejects_lookahead_in_binding(tmp_path):
    points = [
        {"observed_on": "2026-05-29", "available_at": "2026-05-29T16:40:00+08:00",
         "rates": [.02, .03], "fr007_fixing": .02, "lpr": {"LPR1Y": .03, "LPR5Y": .035}},
        {"observed_on": "2026-05-31", "available_at": "2026-06-01T00:01:00+08:00",
         "rates": [.03, .04], "fr007_fixing": .03, "lpr": {"LPR1Y": .03, "LPR5Y": .035}},
    ]
    day = date(2026, 6, 1)
    spec = _market_spec("synthetic", tenors=[1 / 365, 10], observations=points)
    binding = bind_rolling_market(spec, [day], tmp_path)
    assert binding["boundaries"][day.isoformat()]["observed_on"] == "2026-05-29"
    binding["boundaries"][day.isoformat()]["available_at"] = points[1]["available_at"]
    with pytest.raises(ValueError, match="not available before"):
        read_rolling_market(binding, [day])


def test_rolling_job_consumes_distinct_retained_market_batches(tmp_path):
    spec = json.loads(PROTOCOL.read_text())
    store = InputStore(tmp_path / "inputs.sqlite")
    for index, obs in enumerate(spec["market"]["observations"]):
        day, at = obs["observed_on"], obs["available_at"]
        curve = {"head": {"rep_code": "200"},
                 "data": {"startDateCN": day, "endDateCN": day, "bigthRowName": list(TERMS),
                          "cfgItemType": "72", "curveid": "16", "quoteTime": "16:30",
                          "pageTotal": 1, "total": 1, "pageSize": 20, "pageNum": 1},
                 "records": [{"date": day, "quoteTime": "16:30", "showDate": day + " 16:30",
                              "askBid": "均值", "askBidSort": "2", "curveType": "收盘",
                              "bigthType": "CISCF07", "id": "CISCF07",
                              "configPrice": [str(1.4 + i * .04 + index * .1) for i in range(len(TERMS))]}]}
        lpr = {"head": {"rep_code": "200"},
               "data": {"startDateCN": day, "endDateCN": day, "baseCurveCfgList": ["1Y", "5Y"]},
               "records": [{"showDateCN": day, "1Y": "3.00", "5Y": "3.50"}]}
        bundle = {"schema_version": 1, "provider": "CFETS"}
        for kind, body in (("fr007", curve), ("lpr", lpr)):
            response = {**_record(kind, day, day, body), "fetched_at": at}
            bundle[kind] = [{"start_date": day, "end_date": day, "responses": [response]}]
        store.put(_raw(bundle), "cfets")
        store.put(_fixing_raw(str(obs["fr007_fixing"] * 100), at, day), "fr007_fixings")
    spec["market"] = _market_spec("official", path="inputs.sqlite")
    spec["rollforward_path"] = str(PROTOCOL.parent / spec["rollforward_path"])
    result = analyze_rolling_validation(prepare_rolling_payload(spec, tmp_path / PROTOCOL.name)["config"])
    assert result["market_source_kind"] == "official"  # Endpoint-shaped fixtures, not real quotes.
    assert result["controls_passed"]
    assert len({m["references"]["fr007_curve"]["sha256"] for m in result["markets"].values()}) == 4
    for month in result["months"]:
        market = result["markets"][month["start"]]
        assert all(tool["first_fixing"] == market["fr007_fixing"] for tool in month["instruments"])


@pytest.fixture(scope="module")
def rolling_result():
    payload = prepare_rolling_payload(json.loads(PROTOCOL.read_text()), PROTOCOL)
    return analyze_rolling_validation(payload["config"])


def test_rolling_comparison_reconciles_monthly_balances_accrual_and_fees(rolling_result):
    result = rolling_result
    assert result["controls_passed"]
    assert result["market_source_kind"] == result["book_source_kind"] == "synthetic"
    assert list(result["markets"]) == ["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01"]
    months = result["months"]
    assert [row["reconciliation"]["actual_interest"] for row in months] == pytest.approx([351, 409.9, 268.8])
    for prev, following in zip(months[:-1], months[1:], strict=True):
        assert prev["closing_book"] == following["opening_book"]
    for month in months:
        accounts = month["reconciliation"]
        assert accounts["variance"] == pytest.approx(accounts["rate_effect"] + accounts["balance_effect"])
        none, dv01, constrained = month["strategies"]
        assert [s["strategy"] for s in month["strategies"]] == [
            "no_additional_hedge", "parallel_dv01", "income_limited"]
        assert none["closing_eve"] == month["closing_book"]["eve"]
        assert none["total_fee_cny"] == none["hedge_nii"] == 0
        assert constrained["satisfies_nii_limit"]
        assert constrained["worst_eve_loss"] <= none["worst_eve_loss"] + 1e-5
        days = (date.fromisoformat(month["end_exclusive"]) - date.fromisoformat(month["start"])).days
        for s in (dv01, constrained):
            positions = s["positions_cny"]
            assert s["gross_notional_cny"] == pytest.approx(sum(map(abs, positions.values())))
            assert s["total_fee_cny"] == pytest.approx(s["gross_notional_cny"] * .0004)
            assert s["total_fee_cny"] <= result["limits"]["fee_budget_cny"] + 1e-6
            expected_hedge_nii = sum(
                positions[tool["name"]] * (tool["fixed_rate"] - tool["first_fixing"]
                                           * tool["floating_notional_per_unit"] / 1_000_000) * days / 365
                for tool in month["instruments"])
            assert s["hedge_nii"] == pytest.approx(expected_hedge_nii)
            assert s["close_nii"] - s["forecast_nii"] == pytest.approx(accounts["variance"])
            assert s["delta_eve"] == pytest.approx(s["closing_eve"] - s["opening_eve"])
            assert len(s["scenarios"]) == 8
    assert not months[0]["strategies"][1]["satisfies_nii_limit"]


def test_rolling_opening_decision_uses_only_opening_curve_and_known_book(rolling_result):
    spec = json.loads(PROTOCOL.read_text())
    spec["market"]["observations"][1]["rates"] = [.025] * len(spec["market"]["tenors"])
    config = prepare_rolling_payload(spec, PROTOCOL)["config"]
    config["book"]["actual"][0]["rate"] = .09125
    # L1's higher coupon remains in effect until it matures on August 10.
    for month, extra_interest in (("06", 69), ("07", 124), ("08", 36)):
        config["book"]["controls"][f"2026-{month}-01"]["企业贷款"]["interest"] += extra_interest
    changed = analyze_rolling_validation(config)["months"][0]
    original = rolling_result["months"][0]
    assert changed["reconciliation"]["forecast_interest"] == original["reconciliation"]["forecast_interest"]
    assert changed["reconciliation"]["actual_interest"] != original["reconciliation"]["actual_interest"]
    for before, after in zip(original["strategies"], changed["strategies"], strict=True):
        assert before["positions_cny"] == after["positions_cny"]
        assert before["opening_eve"] == after["opening_eve"]
        assert before["scenarios"] == after["scenarios"]
        assert before["closing_eve"] != after["closing_eve"]


def test_rolling_cli_submits_reads_and_replays_the_frozen_task(tmp_path, rolling_result):
    db = tmp_path / "results.sqlite"

    def run(*args):
        output = subprocess.check_output([sys.executable, "-m", "bank_risk.cli", *map(str, args),
                                          "--db", str(db)], cwd=tmp_path, timeout=60,
                                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return json.loads(output)

    job = run("alm-rolling-validation", "--config", PROTOCOL)
    assert job["status"] == "succeeded"
    assert run("jobs", "submit", "--task", "alm_rolling_validation", "--config", PROTOCOL) == job
    assert run("jobs", "status", "--job-id", job["id"], "--result") == rolling_result
    assert run("alm-replay", "--job-id", job["id"]) == job
    recomputed = run("alm-replay", "--job-id", job["id"], "--run-tag", "integration-verification")
    assert recomputed["id"] != job["id"]
    assert recomputed["result_hash"] == job["result_hash"]
