"""Offline synthetic API fixtures and independent financial identities, not market evidence."""

import copy
import json
import math
from datetime import date
from urllib.parse import urlencode

import numpy as np
import pytest
import QuantLib as ql

from bank_risk import alm_market
from bank_risk.alm_market import (
    TERMS,
    build_fr007_curve,
    fetch_cny_market,
    history_curve_shocks,
    load_cny_market,
    market_config,
)


def _record(kind, start, end, body, page=1):
    query = ({"lang": "CN", "strStartDate": start, "strEndDate": end} if kind == "lpr" else
             {"cfgItemType": "72", "interestRateType": "16", "startDate": start,
              "endDate": end, "bidAskType": "avg", "lang": "CN", "quoteTime": "16:30",
              "pageSize": "20", "pageNum": str(page)})
    endpoint = alm_market.LPR_ENDPOINT if kind == "lpr" else alm_market.FR007_ENDPOINT
    return {"url": endpoint + "?" + urlencode(query),
            "method": "GET" if kind == "lpr" else "POST",
            "fetched_at": "2026-11-17T01:00:00+00:00",
            "response_text": json.dumps(body, ensure_ascii=False)}


def _bundle():
    # Entirely invented quotes in the real endpoint's schema.
    start, end = "2026-11-10", "2026-11-16"
    rows = [{"date": day, "quoteTime": "16:30", "showDate": day + " 16:30",
             "askBid": "均值", "askBidSort": "2", "curveType": "收盘",
             "bigthType": "CISCF07", "id": "CISCF07",
             "configPrice": [str(2+i*.1+j*.01) for i in range(len(TERMS))]}
            for j, day in enumerate((start, "2026-11-11", end))]
    curve = {"head": {"rep_code": "200"},
             "data": {"startDateCN": start, "endDateCN": end, "bigthRowName": list(TERMS),
                      "cfgItemType": "72", "curveid": "16", "quoteTime": "16:30",
                      "pageTotal": 1, "total": 3, "pageSize": 20, "pageNum": 1},
             "records": rows}
    lpr = {"head": {"rep_code": "200"},
           "data": {"startDateCN": "2025-01-01", "endDateCN": end,
                    "baseCurveCfgList": ["1Y", "5Y"]},
           "records": [{"showDateCN": "2025-10-20", "1Y": "3.10", "5Y": "3.60"},
                       {"showDateCN": "2026-10-20", "1Y": "3.00", "5Y": "3.50"}]}
    return {"schema_version": 1, "provider": "CFETS",
            "fr007": [{"start_date": start, "end_date": end,
                       "responses": [_record("fr007", start, end, curve)]}],
            "lpr": [{"start_date": "2025-01-01", "end_date": end,
                     "responses": [_record("lpr", "2025-01-01", end, lpr)]}]}


def _raw(bundle):
    return json.dumps(bundle, ensure_ascii=False).encode()


def _body(bundle, kind):
    return json.loads(bundle[kind][0]["responses"][0]["response_text"])


def _put_body(bundle, kind, body):
    bundle[kind][0]["responses"][0]["response_text"] = json.dumps(body, ensure_ascii=False)


def test_strict_percent_units_and_dates_are_preserved():
    parsed = load_cny_market(_raw(_bundle()))
    assert list(parsed["fr007"]) == ["2026-11-10", "2026-11-11", "2026-11-16"]
    assert parsed["fr007"]["2026-11-10"]["1M"] == .02
    assert parsed["lpr"]["2026-10-20"] == {"LPR1Y": .03, "LPR5Y": .035}
    assert len(parsed["sha256"]) == 64
    assert len(parsed["source_metadata"]) == 2


@pytest.mark.parametrize("defect", ["status", "dates", "grid", "page", "count", "incomplete",
                                    "duplicate", "mid", "time", "missing", "nan", "bool"])
def test_bad_curve_response_is_rejected_instead_of_filled(defect):
    bundle = _bundle()
    body = _body(bundle, "fr007")
    if defect == "status":
        body["head"]["rep_code"] = "500"
    elif defect == "dates":
        body["data"]["startDateCN"] = "2026-11-09"
    elif defect == "grid":
        body["data"]["bigthRowName"][0] = "1W"
    elif defect == "page":
        body["data"]["pageNum"] = 2
    elif defect == "count":
        body["data"]["total"] = 4
    elif defect == "incomplete":
        body["data"].update(total=21, pageTotal=2)
    elif defect == "duplicate":
        body["records"][1] = copy.deepcopy(body["records"][0])
    elif defect == "mid":
        body["records"][0]["askBid"] = "报买"
    elif defect == "time":
        body["records"][0]["quoteTime"] = "12:00"
    elif defect == "missing":
        body["records"][0]["configPrice"].pop()
    elif defect == "nan":
        body["records"][0]["configPrice"][0] = "NaN"
    elif defect == "bool":
        body["records"][0]["configPrice"][0] = True
    _put_body(bundle, "fr007", body)
    with pytest.raises(ValueError):
        load_cny_market(_raw(bundle))


def test_duplicate_json_keys_and_untrusted_request_are_rejected():
    with pytest.raises(ValueError, match="duplicate JSON"):
        load_cny_market(b'{"schema_version":1,"schema_version":1}')
    bundle = _bundle()
    bundle["lpr"][0]["responses"][0]["url"] = "https://example.org/fake"
    with pytest.raises(ValueError, match="source URL"):
        load_cny_market(_raw(bundle))


def test_flat_zero_recovered_from_independent_dated_discount_formula():
    observation = ql.Date(16, 11, 2026)
    calendar = ql.China(ql.China.IB)
    spot = calendar.advance(observation, 1, ql.Days)
    zero = .027
    quotes = {}
    for term in TERMS:
        maturity = spot + ql.Period(term)
        schedule = ql.Schedule(spot, maturity, ql.Period("1M" if term == "1M" else "3M"),
                               calendar, ql.ModifiedFollowing, ql.ModifiedFollowing,
                               ql.DateGeneration.Forward, False)
        dfs = [math.exp(-zero * (day-observation)/365) for day in schedule]
        annuity = math.fsum((schedule[i]-schedule[i-1])/365*dfs[i]
                           for i in range(1, len(schedule)))
        quotes[term] = (dfs[0]-dfs[-1])/annuity
    curve, diagnostics = build_fr007_curve("2026-11-16", quotes)
    np.testing.assert_allclose(curve.zero_curve.rates, zero, atol=1e-13, rtol=0)
    assert diagnostics["max_abs_quote_error_bps"] < 1e-8
    assert diagnostics["quote_repricing"][0]["payment_count"] == 1
    assert diagnostics["quote_repricing"][-1]["payment_count"] == 40


def test_derived_anchor_changes_values_without_changing_observed_quotes():
    quotes = load_cny_market(_raw(_bundle()))["fr007"]["2026-11-16"]
    base, _ = build_fr007_curve("2026-11-16", quotes)
    changed, diagnostics = build_fr007_curve("2026-11-16", quotes, short_end_spread_bps=25)
    assert abs(changed.zero_curve.rates[0]-base.zero_curve.rates[0]) > .002
    assert diagnostics["max_abs_quote_error_bps"] < 1e-8
    assert changed.discount_date(date(2026, 11, 17)) != base.discount_date(date(2026, 11, 17))


def test_calendar_keeps_chinese_holidays_and_model_rate_coordinate_explicit():
    curve, diagnostics = build_fr007_curve("2026-09-30", {term: .02 for term in TERMS})
    start = diagnostics["quote_repricing"][0]["start_date"]
    assert start > "2026-10-01"
    assert diagnostics["calendar"] == "QuantLib China.IB"
    assert diagnostics["zero_curve"].startswith("ACT/365F continuous")
    assert curve.discount_date(date.fromisoformat(start)) < 1
    with pytest.raises(ValueError, match="business day"):
        build_fr007_curve("2026-10-01", {term: .02 for term in TERMS})


def test_history_shocks_use_common_times_and_exclude_future_observations():
    parsed = load_cny_market(_raw(_bundle()))
    scenarios = history_curve_shocks(parsed, "2026-11-11")
    assert len(scenarios) == 1
    row = scenarios[0]
    assert row["history_start"] == "2026-11-10" and row["history_end"] == "2026-11-11"
    curves = [build_fr007_curve(day, parsed["fr007"][day])[0].zero_curve
              for day in (row["history_start"], row["history_end"])]
    expected = (np.interp(row["tenors"], curves[1].tenors, curves[1].rates)
                -np.interp(row["tenors"], curves[0].tenors, curves[0].rates))*1e4
    np.testing.assert_allclose(row["shocks_bps"], expected, atol=1e-12)
    with pytest.raises(ValueError, match="absent"):
        history_curve_shocks(parsed, "2026-11-13")


def _config():
    return {"book_name": "synthetic parser fixture", "currency": "CNY", "as_of": "2026-11-16",
            "market_data": {"observation_date": "2026-11-16", "include_history": True},
            "index_paths": {"LPR1Y": [{"date": "2026-11-16", "rate": .031}]},
            "contracts": [{"name": "synthetic loan", "side": "asset", "notional": 1000,
                           "rate_type": "floating", "index": "LPR1Y", "spread": .01,
                           "historical_fixings": {}, "payment_months": 3, "reset_months": 12,
                           "start_date": "2025-11-10", "maturity_date": "2027-11-10",
                           "principal_profile": "bullet", "calendar": "CN_IB"}]}


def test_market_binding_preserves_explicit_future_path_and_selects_known_fixing():
    parsed, config = load_cny_market(_raw(_bundle())), _config()
    before = copy.deepcopy(config)
    effective, provenance = market_config(config, parsed)
    assert config == before
    assert "market_data" not in effective
    assert effective["curve"]["source"] == "cfets_model"
    assert effective["projection_curve"] == effective["curve"]
    assert effective["index_paths"] == before["index_paths"]
    assert effective["contracts"][0]["historical_fixings"] == {"2026-11-10": .03}
    assert provenance["lpr_fixing_selections"][0]["publication_date"] == "2026-10-20"
    assert len(provenance["historical_scenarios"]) == 2
    config["contracts"][0]["historical_fixings"]["2026-11-10"] = .032
    with pytest.raises(ValueError, match="conflicts"):
        market_config(config, parsed)


def test_market_binding_has_no_date_or_fixing_fallback():
    parsed = load_cny_market(_raw(_bundle()))
    config = _config()
    config["market_data"]["observation_date"] = config["as_of"] = "2026-11-13"
    with pytest.raises(ValueError, match="absent"):
        market_config(config, parsed)
    parsed["lpr"] = {"2026-11-20": {"LPR1Y": .03, "LPR5Y": .035}}
    with pytest.raises(ValueError, match="missing LPR"):
        market_config(_config(), parsed)


def test_publication_after_reset_does_not_change_already_fixed_coupon():
    parsed = load_cny_market(_raw(_bundle()))
    parsed["lpr"]["2026-11-12"] = {"LPR1Y": .025, "LPR5Y": .03}
    config = _config()
    config["projection_curve"] = {"source": "synthetic", "description": "explicit model",
                                  "tenors": [.001, 20], "rates": [.04, .04]}
    effective, provenance = market_config(config, parsed)
    assert effective["contracts"][0]["historical_fixings"]["2026-11-10"] == .03
    assert provenance["lpr_fixing_selections"][0]["publication_date"] == "2026-10-20"
    assert effective["projection_curve"] == config["projection_curve"]


def test_lpr_missing_value_and_duplicate_publication_are_rejected():
    for defect in ("duplicate", "missing"):
        bundle = _bundle()
        body = _body(bundle, "lpr")
        if defect == "duplicate":
            body["records"].append(copy.deepcopy(body["records"][0]))
        else:
            body["records"][0]["5Y"] = "---"
        _put_body(bundle, "lpr", body)
        with pytest.raises(ValueError):
            load_cny_market(_raw(bundle))


def test_fetch_retains_legacy_input_and_validates_before_changing_current(tmp_path, monkeypatch):
    from bank_risk.alm_inputs import InputStore

    target = tmp_path / "cny_market.json"
    fixture = _bundle()
    legacy = _raw(fixture)
    target.write_bytes(legacy)

    def request(kind, start, end, page=1):
        record = copy.deepcopy(fixture[kind][0]["responses"][0])
        body = json.loads(record["response_text"])
        body["data"]["startDateCN"], body["data"]["endDateCN"] = start, end
        body["records"] = [row for row in body["records"]
                           if start <= row.get("date", row.get("showDateCN")) <= end]
        return _record(kind, start, end, body, page)

    monkeypatch.setattr(alm_market, "_fetch_response", request)
    summary = fetch_cny_market(target)
    assert summary["curve_dates"][-1] == "2026-11-16"
    store = InputStore(tmp_path / "inputs.sqlite")
    assert load_cny_market(store.read())["sha256"] == summary["sha256"]
    assert store.read(load_cny_market(legacy)["sha256"]) == legacy
    assert list(tmp_path.iterdir()) == [store.path]
    before = store.inventory()

    def bad_request(kind, start, end, page=1):
        record = request(kind, start, end, page)
        body = json.loads(record["response_text"])
        body["head"]["rep_code"] = "500"
        record["response_text"] = json.dumps(body)
        return record

    monkeypatch.setattr(alm_market, "_fetch_response", bad_request)
    with pytest.raises(ValueError, match="business status"):
        fetch_cny_market(target)
    assert store.inventory() == before
    assert list(tmp_path.iterdir()) == [store.path]
