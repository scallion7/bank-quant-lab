"""Explicit-date CFETS inputs and a disclosed FR007 par calibration model.

The bundle is the sole raw input. Published LPR fixings, swap par quotes and
project-derived continuous zero rates remain different objects throughout.
"""

from __future__ import annotations

import calendar
import copy
import hashlib
import json
import math
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import QuantLib as ql
from scipy.optimize import brentq

from .cashflows import exact_keys, finite_number
from .core import ZeroCurve
from .dated import DateCurve, parse_date

BASE_URL = "https://www.chinamoney.com.cn"
LPR_ENDPOINT = BASE_URL + "/ags/ms/cm-u-bk-currency/LprHis"
FR007_ENDPOINT = BASE_URL + "/ags/ms/cm-u-bk-shibor/IfccHis"
DEFAULT_PATH = Path("../asset-liability/data/raw/inputs.sqlite")
TERMS = ("1M", "3M", "6M", "9M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y")
MONTHS = (1, 3, 6, 9, 12, 24, 36, 48, 60, 84, 120)
HISTORY_TENORS = (1 / 365, 1 / 12, .25, .5, .75, 1., 2., 3., 4., 5., 7., 10.)
_MAX_BYTES = 20 * 1024 * 1024


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_object,
                          parse_constant=lambda x: (_ for _ in ()).throw(
                              ValueError(f"non-finite JSON constant: {x}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid CFETS JSON") from exc


def _range(start, end):
    first, last = parse_date(start), parse_date(end)
    if first > last:
        raise ValueError("start date must not follow end date")
    return first, last


def _percent(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("CFETS percent quote must be a nonempty numeric string")
    try:
        result = float(value) / 100
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid CFETS percent quote") from exc
    if not math.isfinite(result) or not -1 < result < 1:
        raise ValueError("CFETS percent quote must be finite and between -100 and 100")
    return result


def _url(kind, start, end, page=1):
    if kind == "lpr":
        return LPR_ENDPOINT + "?" + urllib.parse.urlencode(
            {"lang": "CN", "strStartDate": start, "strEndDate": end})
    return FR007_ENDPOINT + "?" + urllib.parse.urlencode({
        "cfgItemType": "72", "interestRateType": "16", "startDate": start,
        "endDate": end, "bidAskType": "avg", "lang": "CN", "quoteTime": "16:30",
        "pageSize": "20", "pageNum": str(page),
    })


def _response(record, kind, start, end, page=1):
    exact_keys(record, {"url", "method", "fetched_at", "response_text"}, set(), "CFETS response")
    if record["url"] != _url(kind, start, end, page):
        raise ValueError("CFETS source URL or query does not match the declared request")
    if record["method"] != ("GET" if kind == "lpr" else "POST"):
        raise ValueError("unexpected CFETS request method")
    try:
        stamp = datetime.fromisoformat(record["fetched_at"])
    except (TypeError, ValueError) as exc:
        raise ValueError("fetched_at must be an ISO timestamp with timezone") from exc
    if stamp.tzinfo is None:
        raise ValueError("fetched_at must include timezone")
    if not isinstance(record["response_text"], str):
        raise ValueError("response_text must preserve the UTF-8 response text")
    body = _json(record["response_text"])
    if (not isinstance(body, dict) or not isinstance(body.get("head"), dict)
            or body["head"].get("rep_code") != "200"):
        raise ValueError("CFETS response business status is not 200")
    if not isinstance(body.get("data"), dict) or not isinstance(body.get("records"), list):
        raise ValueError("CFETS response requires data and records")
    data = body["data"]
    if data.get("startDateCN") != start or data.get("endDateCN") != end:
        raise ValueError("CFETS echoed date range differs from the requested range")
    return body


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def load_cny_market(raw_bytes: bytes, *, include_availability=False) -> dict:
    """Validate one bundle and return decimal observations without filling dates."""
    if not isinstance(raw_bytes, bytes) or len(raw_bytes) > _MAX_BYTES:
        raise ValueError("CNY raw input must be bytes, at most 20 MiB")
    bundle = _json(raw_bytes)
    exact_keys(bundle, {"schema_version", "provider", "fr007", "lpr"}, set(), "CNY bundle")
    if type(bundle["schema_version"]) is not int or bundle["schema_version"] != 1:
        raise ValueError("unsupported CNY bundle schema")
    if bundle["provider"] != "CFETS":
        raise ValueError("CNY bundle provider must be CFETS")
    curves, fixings, sources = {}, {}, []
    availability = {"fr007": {}, "lpr": {}}
    for kind, destination in (("fr007", curves), ("lpr", fixings)):
        groups = bundle[kind]
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{kind} requires at least one request group")
        previous_end = None
        for group in groups:
            exact_keys(group, {"start_date", "end_date", "responses"}, set(), "request group")
            start, end = group["start_date"], group["end_date"]
            first, last = _range(start, end)
            if previous_end is not None and first <= previous_end:
                raise ValueError("request groups must be ordered and nonoverlapping")
            previous_end = last
            responses = group["responses"]
            if not isinstance(responses, list) or not responses or len(responses) > 100:
                raise ValueError("request group must contain 1..100 response pages")
            if kind == "lpr" and len(responses) != 1:
                raise ValueError("LPR uses one unpaginated response per requested range")
            page_count = total = count = None
            for page, record in enumerate(responses, 1):
                body = _response(record, kind, start, end, page)
                data, rows = body["data"], body["records"]
                sources.append({key: record[key] for key in ("url", "method", "fetched_at")})
                if kind == "fr007":
                    if (data.get("bigthRowName") != list(TERMS)
                            or data.get("cfgItemType") != "72" or data.get("curveid") != "16"
                            or data.get("quoteTime") != "16:30"):
                        raise ValueError("FR007 response curve, quote time or tenor grid mismatch")
                    pages = _integer(data.get("pageTotal"), "pageTotal", 1)
                    nrows = _integer(data.get("total"), "total", 1)
                    size = _integer(data.get("pageSize"), "pageSize", 1)
                    if _integer(data.get("pageNum"), "pageNum", 1) != page or size != 20:
                        raise ValueError("FR007 response pagination mismatch")
                    if pages != math.ceil(nrows / size) or len(rows) != min(size, nrows-(page-1)*size):
                        raise ValueError("FR007 row count or page count mismatch")
                    if page_count is None:
                        page_count, total, count = pages, nrows, 0
                    if pages != page_count or nrows != total or pages != len(responses):
                        raise ValueError("FR007 incomplete or inconsistent response pages")
                    count += len(rows)
                elif data.get("baseCurveCfgList") != ["1Y", "5Y"]:
                    raise ValueError("LPR response must contain the two expected indices")
                for row in rows:
                    if not isinstance(row, dict):
                        raise ValueError("CFETS row must be an object")
                    day = row.get("date" if kind == "fr007" else "showDateCN")
                    if not first <= parse_date(day) <= last or day in destination:
                        raise ValueError("duplicate or out-of-range CFETS observation date")
                    if kind == "fr007":
                        if (row.get("bigthType") != "CISCF07" or row.get("id") != "CISCF07"
                                or row.get("askBid") != "均值" or row.get("askBidSort") != "2"
                                or row.get("curveType") != "收盘" or row.get("quoteTime") != "16:30"
                                or row.get("showDate") != day + " 16:30"):
                            raise ValueError("FR007 row is not the requested closing mid quote")
                        quotes = row.get("configPrice")
                        if not isinstance(quotes, list) or len(quotes) != len(TERMS):
                            raise ValueError("FR007 must contain exactly eleven quotes")
                        destination[day] = dict(zip(TERMS, map(_percent, quotes), strict=True))
                    else:
                        destination[day] = {"LPR1Y": _percent(row.get("1Y")),
                                            "LPR5Y": _percent(row.get("5Y"))}
                    if include_availability:
                        availability[kind][day] = record["fetched_at"]
            if kind == "fr007" and count != total:
                raise ValueError("FR007 response total is incomplete")
    if not curves or not fixings:
        raise ValueError("CNY input requires both observed curves and LPR fixings")
    return {"schema_version": 1, "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "fr007": dict(sorted(curves.items())), "lpr": dict(sorted(fixings.items())),
            "source_metadata": sources,
            **({"availability": availability} if include_availability else {})}


def _fetch_response(kind, start, end, page=1):
    url = _url(kind, start, end, page)
    request = urllib.request.Request(url, data=b"" if kind == "fr007" else None)
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise ValueError("CFETS HTTP status is not 200")
        raw = response.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("CFETS response exceeds 20 MiB")
    record = {"url": url, "method": "POST" if kind == "fr007" else "GET",
              "fetched_at": datetime.now(timezone.utc).isoformat(),
              "response_text": raw.decode("utf-8")}
    _response(record, kind, start, end, page)
    return record


def fetch_cny_market(path=DEFAULT_PATH, start_date="2026-11-10", end_date="2026-11-16",
                     *, lpr_start_date="2025-01-01") -> dict:
    """Fetch explicit periods into one retained store, migrating legacy JSON paths."""
    first, last = _range(start_date, end_date)
    lpr_first, _ = _range(lpr_start_date, end_date)
    if (last-first).days > 3653 or (last-lpr_first).days > 3653:
        raise ValueError("curve and LPR range are limited to ten years")
    curve_groups = []
    cursor = first
    while cursor <= last:
        stop = min(last, date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1]))
        start, end = cursor.isoformat(), stop.isoformat()
        response = _fetch_response("fr007", start, end)
        information = _json(response["response_text"])["data"]
        if information.get("pageTotal") == 0:
            raise ValueError(f"FR007 official quotes unavailable for {start}..{end}: "
                             f"{information.get('message') or 'empty historical response'}")
        pages = _integer(information.get("pageTotal"), "pageTotal", 1)
        if pages > 100:
            raise ValueError("too many FR007 response pages")
        curve_groups.append({"start_date": start, "end_date": end,
                             "responses": [response] + [_fetch_response("fr007", start, end, page)
                                                        for page in range(2, pages+1)]})
        cursor = stop + timedelta(days=1)
    lpr_groups = []
    cursor = lpr_first
    while cursor <= last:
        stop = min(last, date(cursor.year, 12, 31))
        start, end = cursor.isoformat(), stop.isoformat()
        lpr_groups.append({"start_date": start, "end_date": end,
                           "responses": [_fetch_response("lpr", start, end)]})
        cursor = stop + timedelta(days=1)
    raw = json.dumps({"schema_version": 1, "provider": "CFETS", "fr007": curve_groups,
                      "lpr": lpr_groups}, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    parsed = load_cny_market(raw)
    from .alm_inputs import InputStore

    target = Path(path)
    if target.suffix not in (".sqlite", ".json"):
        raise ValueError("market input path must be .sqlite or a legacy .json path")
    legacy = target if target.suffix == ".json" else target.parent / "cny_market.json"
    target = target if target.suffix == ".sqlite" else target.parent / "inputs.sqlite"
    store = InputStore(target)
    if legacy.exists():
        store.migrate_market(legacy)
    binding = store.put(raw, "cfets")
    return {"path": binding["data_path"], "sha256": binding["sha256"],
            "curve_dates": list(parsed["fr007"]), "lpr_dates": list(parsed["lpr"]),
            "source": "CFETS", "bytes": len(store.read(binding["sha256"]))}


def _ql(day):
    return ql.Date(day.day, day.month, day.year)


def _date(day):
    return date(day.year(), day.month(), day.dayOfMonth())


def _swap_schedule(observation: date, months: int) -> tuple[date, ...]:
    """Adjusted standard fixed-leg grid, separate from unadjusted ALM contracts."""
    business = ql.China(ql.China.IB)
    if not business.isBusinessDay(_ql(observation)):
        raise ValueError("FR007 observation must be a CN_IB business day")
    start = business.advance(_ql(observation), 1, ql.Days)
    maturity = start + ql.Period(months, ql.Months)
    schedule = ql.Schedule(start, maturity, ql.Period(1 if months == 1 else 3, ql.Months),
                           business, ql.ModifiedFollowing, ql.ModifiedFollowing,
                           ql.DateGeneration.Forward, False)
    return tuple(_date(day) for day in schedule)


def _model_par(curve: DateCurve, schedule: tuple[date, ...]) -> float:
    discounts = [curve.discount_date(day) for day in schedule]
    annuity = math.fsum((end-start).days / 365 * discount for start, end, discount
                       in zip(schedule[:-1], schedule[1:], discounts[1:], strict=True))
    return (discounts[0]-discounts[-1]) / annuity


def build_fr007_curve(observation_date: str, par_rates: dict,
                      *, short_end_spread_bps: float = 0.0) -> tuple[DateCurve, dict]:
    """Fit declared zero-value model tools; do not claim official CFETS zeros.

    The floating leg telescopes to D(start)-D(end). This calibration does not
    reconstruct the actual first known FR007 fixing or each weekly reset.
    """
    observation = parse_date(observation_date)
    if not isinstance(par_rates, dict) or set(par_rates) != set(TERMS):
        raise ValueError("FR007 calibration requires exactly the eleven standard tenors")
    quotes = [finite_number(par_rates[term], f"{term} decimal par quote") for term in TERMS]
    spread = finite_number(short_end_spread_bps, "short-end spread") * 1e-4
    schedules = [_swap_schedule(observation, months) for months in MONTHS]
    first_time = (schedules[0][-1]-observation).days / 365

    def first_residual(zero):
        curve = DateCurve(observation, ZeroCurve((1/365, first_time), (zero+spread, zero)))
        return _model_par(curve, schedules[0])-quotes[0]

    try:
        first_zero = brentq(first_residual, -2., 2., xtol=1e-14)
    except (ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError("cannot calibrate FR007 1M within zero bounds [-2,2]") from exc
    times, rates = [1/365, first_time], [first_zero+spread, first_zero]
    for term, quote, schedule in zip(TERMS[1:], quotes[1:], schedules[1:], strict=True):
        maturity = (schedule[-1]-observation).days / 365

        def residual(zero):
            candidate = DateCurve(observation, ZeroCurve(tuple([*times, maturity]),
                                                        tuple([*rates, zero])))
            return _model_par(candidate, schedule)-quote

        try:
            zero = brentq(residual, -2., 2., xtol=1e-14)
        except (ValueError, OverflowError, RuntimeError) as exc:
            raise ValueError(f"cannot calibrate FR007 {term} within zero bounds [-2,2]") from exc
        times.append(maturity)
        rates.append(zero)
    curve = DateCurve(observation, ZeroCurve(tuple(times), tuple(rates)))
    repricing = []
    for term, quote, schedule in zip(TERMS, quotes, schedules, strict=True):
        implied = _model_par(curve, schedule)
        repricing.append({"term": term, "quote_decimal": quote, "model_quote_decimal": implied,
                          "error_bps": (implied-quote)*1e4,
                          "start_date": schedule[0].isoformat(),
                          "maturity_date": schedule[-1].isoformat(),
                          "payment_count": len(schedule)-1})
    maximum = max(abs(row["error_bps"]) for row in repricing)
    if maximum > 1e-7:
        raise ValueError("FR007 model quote repricing tolerance exceeded")
    diagnostics = {
        "model": "fr007_par_single_curve_v1", "observation_date": observation_date,
        "source_quote_unit": "percent converted to decimal", "calendar": "QuantLib China.IB",
        "calendar_version": ql.__version__, "spot_lag_business_days": 1,
        "schedule": "forward standard maturities; ModifiedFollowing adjusted accrual and payment dates",
        "fixed_leg": "ACT/365F; quarterly except 1M bullet",
        "floating_leg": "model telescoping D(start)-D(end); no first fixing/weekly reset reconstruction",
        "zero_curve": "ACT/365F continuous; linear zero interpolation; no extrapolation",
        "short_end": "derived 1-day zero equals calibrated 1M zero plus spread; jointly fit 1M quote",
        "short_end_spread_bps": short_end_spread_bps,
        "quote_repricing": repricing, "max_abs_quote_error_bps": maximum,
        "limitations": "project model curve, not published CFETS zero rates or executable swap valuation",
    }
    return curve, diagnostics


def history_curve_shocks(parsed: dict, anchor_date: str,
                         *, short_end_spread_bps: float = 0.0) -> list[dict]:
    """Adjacent observed curve changes, on common times, for fixed-book stresses."""
    parse_date(anchor_date)
    if anchor_date not in parsed["fr007"]:
        raise ValueError("requested market anchor date is absent; no date fallback")
    observations = [day for day in sorted(parsed["fr007"]) if day <= anchor_date]
    if len(observations) < 2:
        raise ValueError("historical stresses require at least two observed curve dates")
    curves = []
    for day in observations:
        curve, _ = build_fr007_curve(day, parsed["fr007"][day],
                                     short_end_spread_bps=short_end_spread_bps)
        # Validate the complete interpolation grid before np.interp can clamp it.
        curve.zero_curve.discount(HISTORY_TENORS)
        curves.append(np.interp(HISTORY_TENORS, curve.zero_curve.tenors, curve.zero_curve.rates))
    return [{"name": f"historical_{start}_{end}", "history_start": start, "history_end": end,
             "tenors": list(HISTORY_TENORS), "shocks_bps": ((right-left)*1e4).tolist(),
             "interpretation": "adjacent observed model-zero change; fixed-book stress, not a return"}
            for start, end, left, right in zip(observations, observations[1:], curves, curves[1:])]


def _month_schedule(start: str, end: str, step: int, end_of_month: bool) -> list[date]:
    first, last = _range(start, end)
    if type(step) is not int or step not in (1, 3, 6, 12):
        raise ValueError("LPR contract schedule step must be 1, 3, 6 or 12")
    months = (last.year-first.year)*12+last.month-first.month
    if months <= 0 or months > 1200 or months % step:
        raise ValueError("LPR contract requires a regular schedule")
    if type(end_of_month) is not bool:
        raise ValueError("end_of_month must be boolean")
    if end_of_month and any(day.day != calendar.monthrange(day.year, day.month)[1]
                            for day in (first, last)):
        raise ValueError("end_of_month requires both contract endpoints at month end")
    result = []
    for offset in range(months, -1, -step):
        year, index = divmod(last.year*12+last.month-1-offset, 12)
        limit = calendar.monthrange(year, index+1)[1]
        result.append(date(year, index+1, limit if end_of_month else min(last.day, limit)))
    if result[0] != first:
        raise ValueError("LPR contract start is off the regular maturity-anchored grid")
    return result


def _lpr_fixings(contract, as_of, observations):
    """Only resets feeding still-unpaid interest need a historical observation."""
    payment = _month_schedule(contract["start_date"], contract["maturity_date"],
                              contract["payment_months"], contract.get("end_of_month", False))
    resets = _month_schedule(contract["start_date"], contract["maturity_date"],
                             contract.get("reset_months", contract["payment_months"]),
                             contract.get("end_of_month", False))
    calendar_name = contract.get("calendar", "CN_IB")
    if calendar_name != "CN_IB":
        raise ValueError("market LPR fixing injection requires contract calendar CN_IB")
    business = ql.China(ql.China.IB)
    unpaid_starts = [start for start, end in zip(payment, payment[1:])
                     if _date(business.adjust(_ql(end), ql.Following)) > as_of]
    known = copy.deepcopy(contract.get("historical_fixings", {}))
    if not isinstance(known, dict):
        raise ValueError("historical_fixings must be an object")
    evidence = []
    if not unpaid_starts:
        return known, evidence
    for start, end in zip(resets, resets[1:]):
        if start > as_of or end <= min(unpaid_starts):
            continue
        key = start.isoformat()
        available = [day for day in observations if day <= key]
        if not available:
            raise ValueError(f"missing LPR publication at or before required reset {key}")
        publication = max(available)
        rate = observations[publication][contract["index"]]
        if key in known and finite_number(known[key], "explicit LPR fixing") != rate:
            raise ValueError(f"explicit fixing conflicts with official LPR for reset {key}")
        known[key] = rate
        evidence.append({"contract": contract["name"], "index": contract["index"],
                         "reset_date": key, "publication_date": publication, "rate": rate})
    return known, evidence


def bind_lpr_fixings(contracts, as_of, publications):
    """Fill official known LPR resets on a working copy of the contracts."""
    evidence = []
    for contract in contracts:
        if contract.get("index") in ("LPR1Y", "LPR5Y"):
            known, selected = _lpr_fixings(contract, as_of, publications)
            contract["historical_fixings"] = known
            evidence.extend(selected)
    return evidence


def market_config(config: dict, parsed: dict) -> tuple[dict, dict]:
    """Bind an exact market date and past LPR publications; preserve future assumptions."""
    effective = copy.deepcopy(config)
    settings = effective.pop("market_data", None)
    exact_keys(settings, {"observation_date"},
               {"path", "short_end_spread_bps", "include_history"}, "market_data")
    observation = settings["observation_date"]
    if config.get("currency") != "CNY" or config.get("as_of") != observation:
        raise ValueError("CNY config as_of must equal the requested market observation date")
    if observation not in parsed["fr007"]:
        raise ValueError("requested market date is absent; no latest-date fallback")
    include = settings.get("include_history", False)
    if type(include) is not bool:
        raise ValueError("include_history must be boolean")
    spread = settings.get("short_end_spread_bps", 0.)
    curve, diagnostics = build_fr007_curve(observation, parsed["fr007"][observation],
                                          short_end_spread_bps=spread)
    effective["curve"] = {
        "source": "cfets_model", "description": "CFETS FR007 closing par quotes; project model zero calibration",
        "tenors": list(curve.zero_curve.tenors), "rates": list(curve.zero_curve.rates),
    }
    if "projection_curve" not in effective:
        effective["projection_curve"] = copy.deepcopy(effective["curve"])
    evidence = bind_lpr_fixings(effective["contracts"], parse_date(observation), parsed["lpr"])
    provenance = {
        "source": "CFETS", "raw_sha256": parsed["sha256"], "observation_date": observation,
        "source_metadata": parsed["source_metadata"], "calibration": diagnostics,
        "lpr_fixing_selections": evidence,
        "index_projection": "future index_paths are explicit config assumptions, never inferred from LPR history",
        "historical_scenarios": history_curve_shocks(parsed, observation,
                                                      short_end_spread_bps=spread) if include else [],
        "limitations": "historical public observations may be revised; not a point-in-time archive or regulatory report",
    }
    if "path" in settings:
        if not isinstance(settings["path"], str) or not settings["path"].strip():
            raise ValueError("market_data path must be nonempty text")
        provenance["raw_path"] = settings["path"]
    return effective, provenance
