"""Time availability, earned interest and persistent ALM rolling decisions."""

import json
from datetime import date
from urllib.parse import urlencode

import pytest
from test_alm_market import _body, _bundle, _put_body, _raw

from bank_risk.alm_inputs import FIXING_ENDPOINT, InputStore
from bank_risk.alm_rolling_market import bind_rolling_market, read_rolling_market


def _fixing_raw(rate, fetched_at):
    day = "2026-11-16"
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
