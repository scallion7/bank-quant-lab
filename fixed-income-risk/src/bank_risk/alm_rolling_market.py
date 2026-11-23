"""Freeze the curve, fixing and LPR records available at each ALM boundary."""

from __future__ import annotations

import json
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .alm_inputs import InputStore, load_fr007_fixings
from .alm_market import build_fr007_curve, load_cny_market
from .cashflows import exact_keys, finite_number
from .core import ZeroCurve
from .dated import DateCurve, parse_date

KINDS = ("fr007_curve", "fr007_fixing", "lpr")
SHANGHAI = ZoneInfo("Asia/Shanghai")


def _utc(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is not None:
            return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("market availability must be a timezone-aware timestamp") from exc
    raise ValueError("market availability must be a timezone-aware timestamp")


def _cutoff(day):
    return _utc(datetime.combine(day, time.min, SHANGHAI).isoformat())


def _aged(observed_on, ages, kind, boundary):
    if (boundary - parse_date(observed_on)).days > ages[kind]:
        raise ValueError(f"stale {kind} observation {observed_on} at {boundary}")


def _official_rows(raw, kind):
    if kind == "cfets":
        market = load_cny_market(raw, include_availability=True)
        return {(kind, day): (_utc(market["availability"][field][day]), value)
                for kind, field in (("fr007_curve", "fr007"), ("lpr", "lpr"))
                for day, value in market[field].items()}
    fixings = load_fr007_fixings(raw)
    available_at = _utc(json.loads(raw)["fetched_at"])
    return {("fr007_fixing", day): (available_at, value) for day, value in fixings["rates"].items()}


def _index(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS market_observations (
        kind TEXT NOT NULL, observed_on TEXT NOT NULL, available_at TEXT NOT NULL,
        sha256 TEXT NOT NULL REFERENCES raw_inputs(sha256),
        PRIMARY KEY(kind, observed_on, available_at, sha256))""")
    conn.execute("CREATE INDEX IF NOT EXISTS market_observations_source ON market_observations(sha256)")
    batches = conn.execute("""SELECT sha256, kind, body FROM raw_inputs AS raw
        WHERE raw.kind IN ('cfets', 'fr007_fixings') AND NOT EXISTS
        (SELECT 1 FROM market_observations AS market WHERE market.sha256 = raw.sha256)""")
    entries = []
    for sha, kind, raw in batches:
        entries.extend((label, day, stamp, sha) for (label, day), (stamp, _) in
                       _official_rows(raw, kind).items())
    conn.executemany("INSERT OR IGNORE INTO market_observations VALUES (?, ?, ?, ?)", entries)


def _load_reference(store, cache, kind, observed_on, available_at, sha):
    if sha not in cache:
        raw_kind = "fr007_fixings" if kind == "fr007_fixing" else "cfets"
        cache[sha] = _official_rows(store.read(sha, kind=raw_kind), raw_kind)
    row = cache[sha].get((kind, observed_on))
    if row is None or row[0] != available_at:
        raise ValueError("bound market observation differs from its retained source")
    return row[1]


def _official_selection(path, boundaries, ages):
    if not path.is_file():
        raise ValueError("retained ALM market store is missing")
    store = InputStore(path)
    with store.connect() as conn:
        _index(conn)
    selected, cache = {}, {}
    with store.connect() as conn:
        # Read all cutoffs from a single indexed database snapshot.
        conn.execute("BEGIN")
        for day in boundaries:
            current = {}
            for kind in KINDS:
                row = conn.execute("""SELECT m.observed_on, m.available_at, m.sha256
                    FROM market_observations AS m JOIN raw_inputs AS r ON r.sha256 = m.sha256
                    WHERE m.kind=? AND m.observed_on<? AND m.available_at<=?
                    ORDER BY m.observed_on DESC, m.available_at DESC, r.rowid LIMIT 1""",
                                   (kind, day.isoformat(), _cutoff(day))).fetchone()
                if row is None:
                    raise ValueError(f"no captured {kind} available at {day} Shanghai midnight")
                observed_on, available_at, sha = row
                _aged(observed_on, ages, kind, day)
                candidates = conn.execute("""SELECT sha256 FROM market_observations
                    WHERE kind=? AND observed_on=? AND available_at=? AND sha256!=?""",
                                          (kind, observed_on, available_at, sha))
                value = _load_reference(store, cache, kind, observed_on, available_at, sha)
                if any(_load_reference(store, cache, kind, observed_on, available_at, other) != value
                       for other, in candidates):
                    raise ValueError(f"ambiguous captured {kind} version for {observed_on}")
                current[kind] = {"observed_on": observed_on, "available_at": available_at, "sha256": sha}
            selected[day.isoformat()] = current
    return {"kind": "official", "path": str(path), "boundaries": selected}


def _synthetic_selection(spec, boundaries, ages):
    if not isinstance(spec["observations"], list) or not spec["observations"]:
        raise ValueError("synthetic market requires observations")
    if not isinstance(spec["tenors"], list):
        raise ValueError("synthetic market requires a tenor list")
    points = {}
    for row in spec["observations"]:
        exact_keys(row, {"observed_on", "available_at", "rates", "fr007_fixing", "lpr"}, set(),
                   "synthetic market observation")
        day, stamp = parse_date(row["observed_on"]), _utc(row["available_at"])
        if (day, stamp) in points:
            raise ValueError(f"duplicate synthetic market observation for {day} and {stamp}")
        exact_keys(row["lpr"], {"LPR1Y", "LPR5Y"}, set(), "synthetic LPR")
        if not isinstance(row["rates"], list):
            raise ValueError("synthetic market rates must be a list")
        ZeroCurve(tuple(spec["tenors"]), tuple(row["rates"]))
        points[day, stamp] = {
            "observed_on": day.isoformat(), "available_at": stamp, "rates": row["rates"],
            "fr007_fixing": finite_number(row["fr007_fixing"], "synthetic FR007 fixing"),
            "lpr": {name: finite_number(rate, name) for name, rate in row["lpr"].items()},
        }
    selected = {}
    for boundary in boundaries:
        cutoff = _cutoff(boundary)
        key = max((point for point in points if point[0] < boundary and point[1] <= cutoff), default=None)
        if key is None:
            raise ValueError(f"no synthetic market available at {boundary} Shanghai midnight")
        row = points[key]
        for kind in KINDS:
            _aged(row["observed_on"], ages, kind, boundary)
        selected[boundary.isoformat()] = row
    return {"kind": "synthetic", "tenors": spec["tenors"], "boundaries": selected}


def bind_rolling_market(spec, boundaries, directory: Path):
    if not isinstance(spec, dict) or spec.get("kind") not in ("synthetic", "official"):
        raise ValueError("rolling market kind must be synthetic or official")
    kind = spec["kind"]
    fields = {"tenors", "observations"} if kind == "synthetic" else {"path"}
    exact_keys(spec, {"kind", "max_age_days", *fields}, set(), "rolling market")
    ages = spec["max_age_days"]
    exact_keys(ages, set(KINDS), set(), "market maximum age")
    if any(type(age) is not int or age < 1 for age in ages.values()):
        raise ValueError("market maximum ages must be positive integer calendar days")
    if kind == "synthetic":
        selection = _synthetic_selection(spec, boundaries, ages)
    else:
        if not isinstance(spec["path"], str) or not spec["path"].strip():
            raise ValueError("rolling market path must name the retained input store")
        selection = _official_selection((directory / spec["path"]).resolve(), boundaries, ages)
    return {**selection, "max_age_days": ages}


def read_rolling_market(binding, boundaries):
    kind = binding.get("kind") if isinstance(binding, dict) else None
    if kind not in ("synthetic", "official"):
        raise ValueError("invalid rolling market binding")
    fields = {"tenors"} if kind == "synthetic" else {"path"}
    exact_keys(binding, {"kind", "boundaries", "max_age_days", *fields}, set(), "rolling market binding")
    exact_keys(binding["boundaries"], {day.isoformat() for day in boundaries}, set(), "market boundaries")
    ages = binding["max_age_days"]
    exact_keys(ages, set(KINDS), set(), "market maximum age")
    if any(type(age) is not int or age < 1 for age in ages.values()):
        raise ValueError("market maximum ages must be positive integer calendar days")
    if kind == "official" and not Path(binding["path"]).is_file():
        raise ValueError("retained ALM market store is missing")
    store = InputStore(binding["path"]) if kind == "official" else None
    cache, market = {}, {}
    for day in boundaries:
        current = binding["boundaries"][day.isoformat()]
        if kind == "synthetic":
            exact_keys(current, {"observed_on", "available_at", "rates", "fr007_fixing", "lpr"}, set(),
                       "bound synthetic observation")
            provenance = {key: current[key] for key in ("observed_on", "available_at")}
            references = dict.fromkeys(KINDS, provenance)
            zero = ZeroCurve(tuple(binding["tenors"]), tuple(current["rates"]))
            fixing, lpr, calibration = current["fr007_fixing"], current["lpr"], None
        else:
            exact_keys(current, set(KINDS), set(), "bound official observation")
            references, values = current, {}
            for label, ref in references.items():
                exact_keys(ref, {"observed_on", "available_at", "sha256"}, set(), "market reference")
                values[label] = _load_reference(store, cache, label, ref["observed_on"],
                                                ref["available_at"], ref["sha256"])
            curve, calibration = build_fr007_curve(references["fr007_curve"]["observed_on"],
                                                   values["fr007_curve"])
            zero = curve.zero_curve
            fixing, lpr = values["fr007_fixing"], values["lpr"]
        for label, ref in references.items():
            if parse_date(ref["observed_on"]) >= day or _utc(ref["available_at"]) > _cutoff(day):
                raise ValueError(f"{label} was not available before {day} Shanghai midnight")
            _aged(ref["observed_on"], ages, label, day)
        market[day] = (DateCurve(day, zero), {
            "cutoff_utc": _cutoff(day), "source_kind": kind, "references": references,
            "fr007_fixing": fixing, "lpr": lpr,
            "calibration": ({key: calibration[key] for key in ("model", "max_abs_quote_error_bps")}
                            if calibration else None),
        })
    return market
