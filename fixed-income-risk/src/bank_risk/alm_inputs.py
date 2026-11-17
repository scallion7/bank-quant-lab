"""Canonical ALM input retention, contract ingestion, and saved-result comparison."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import sqlite3
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .cashflows import exact_keys, finite_number

DEFAULT_STORE = Path("../asset-liability/data/raw/inputs.sqlite")
FIXING_ENDPOINT = "https://www.chinamoney.com.cn/ags/ms/cm-u-bk-currency/FrrHis"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


class InputStore:
    """One retained byte sequence per content identity; pointers are not copies."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS raw_inputs(
                    sha256 TEXT PRIMARY KEY, kind TEXT NOT NULL, semantic_sha TEXT NOT NULL, body BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS input_heads(kind TEXT PRIMARY KEY, sha256 TEXT NOT NULL
                    REFERENCES raw_inputs(sha256));
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def put(self, raw: bytes, kind: str, *, preserve_identity=False) -> dict:
        if not isinstance(raw, bytes) or not raw or not isinstance(kind, str) or not kind:
            raise ValueError("retained input requires nonempty bytes and kind")
        identity = _sha(raw)
        semantic = identity
        if kind == "cfets":
            from .alm_market import load_cny_market

            parsed = load_cny_market(raw)
            content = {k: parsed[k] for k in ("fr007", "lpr")}
            content["requests"] = [{k: row[k] for k in ("url", "method")} for row in parsed["source_metadata"]]
            semantic = _sha(json.dumps(content, sort_keys=True, separators=(",", ":")).encode())
        elif kind == "fr007_fixings":
            parsed = load_fr007_fixings(raw)
            semantic = _sha(json.dumps({k: parsed[k] for k in ("rates", "url")}, sort_keys=True).encode())
        with self.connect() as conn:
            existing = conn.execute("SELECT sha256 FROM raw_inputs WHERE kind=? AND semantic_sha=?",
                                    (kind, semantic)).fetchone()
            if existing and not preserve_identity:
                identity = existing[0]
            else:
                conn.execute("INSERT OR IGNORE INTO raw_inputs VALUES(?,?,?,?)", (identity, kind, semantic, raw))
            conn.execute("INSERT INTO input_heads VALUES(?,?) ON CONFLICT(kind) DO UPDATE SET sha256=excluded.sha256",
                         (kind, identity))
        return {"data_path": str(self.path), "sha256": identity}

    def read(self, identity=None, *, kind="cfets") -> bytes:
        with self.connect() as conn:
            if identity is None:
                row = conn.execute("SELECT sha256 FROM input_heads WHERE kind=?", (kind,)).fetchone()
                if row is None:
                    raise ValueError(f"no retained input for {kind}")
                identity = row[0]
            row = conn.execute("SELECT body,kind FROM raw_inputs WHERE sha256=?", (identity,)).fetchone()
        if row is None or row[1] != kind:
            raise ValueError(f"retained {kind} input not found: {identity}")
        raw = bytes(row[0])
        if _sha(raw) != identity:
            raise ValueError("retained input SHA256 mismatch")
        return raw

    def inventory(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT r.sha256,r.kind,length(r.body),h.sha256=r.sha256 "
                                "FROM raw_inputs r LEFT JOIN input_heads h ON r.kind=h.kind "
                                "ORDER BY r.kind,r.sha256").fetchall()
        return [dict(zip(("sha256", "kind", "bytes", "current"), row, strict=True)) for row in rows]

    def migrate_market(self, legacy_path):
        """Move a validated legacy bundle into the sole store, preserving old jobs."""
        from .alm_market import load_cny_market

        legacy = Path(legacy_path)
        raw = legacy.read_bytes()
        load_cny_market(raw)
        binding = self.put(raw, "cfets", preserve_identity=True)
        if self.read(binding["sha256"]) != raw:
            raise ValueError("migration verification failed")
        legacy.unlink()
        return binding


def bind_input(path, *, kind="cfets", identity=None):
    source = Path(path).resolve()
    if not source.exists():
        raise FileNotFoundError(2, "No such file or directory", str(source))
    raw = InputStore(source).read(identity, kind=kind) if source.suffix == ".sqlite" else source.read_bytes()
    if identity is not None and identity != _sha(raw):
        raise ValueError("input SHA256 differs from the configured identity")
    return {"data_path": str(source), "sha256": _sha(raw)}


def read_bound_input(binding, *, kind="cfets") -> bytes:
    source, identity = Path(binding["data_path"]), binding["sha256"]
    if source.suffix == ".sqlite":
        if not source.exists():
            raise ValueError(f"input store does not exist: {source}")
        return InputStore(source).read(identity, kind=kind)
    if source.exists():
        raw = source.read_bytes()
        if _sha(raw) != identity:
            raise ValueError("ALM source SHA256 changed since submission")
        return raw
    # The original JSON was intentionally moved, not silently replaced by new data.
    archive = source.parent / "inputs.sqlite"
    if not archive.exists():
        raise ValueError(f"input and canonical retained source are missing: {source}")
    return InputStore(archive).read(identity, kind=kind)


def load_fr007_fixings(raw):
    from .dated import parse_date

    record = json.loads(raw)
    exact_keys(record, {"url", "fetched_at", "response_text"}, set(), "FR007 fixing source")
    url = urllib.parse.urlparse(record["url"])
    if f"{url.scheme}://{url.netloc}{url.path}" != FIXING_ENDPOINT:
        raise ValueError("FR007 fixing source must be the official FrrHis endpoint")
    query = urllib.parse.parse_qs(url.query)
    first, last = parse_date(query["startDate"][0]), parse_date(query["endDate"][0])
    body = json.loads(record["response_text"])
    if body.get("head", {}).get("rep_code") != "200" or not isinstance(body.get("records"), list):
        raise ValueError("FR007 fixing response failed")
    if (body.get("data", {}).get("startDateCN") != first.isoformat()
            or body.get("data", {}).get("endDateCN") != last.isoformat()):
        raise ValueError("FR007 fixing echoed dates differ from request")
    rates = {}
    for row in body["records"]:
        values = row.get("frValueMap", {})
        day = parse_date(values.get("date"))
        if row.get("lfiProducDate") != day.isoformat() or "FR007" not in values:
            raise ValueError("FR007 fixing row has mismatched date or missing FR007 column")
        if not first <= day <= last or day.isoformat() in rates:
            raise ValueError("FR007 fixing date is duplicated or out of range")
        rate = finite_number(float(values["FR007"]) / 100, "FR007 rate")
        if not -1 < rate < 1:
            raise ValueError("invalid FR007 percentage")
        rates[day.isoformat()] = rate
    if not rates:
        raise ValueError("official FR007 fixing response is empty")
    return {"rates": rates, "url": record["url"], "sha256": _sha(raw)}


def fetch_fr007_fixings(path=DEFAULT_STORE, start_date="2026-11-16", end_date="2026-11-16"):
    from .dated import parse_date

    if parse_date(start_date) > parse_date(end_date):
        raise ValueError("fixing start_date must not exceed end_date")
    url = FIXING_ENDPOINT + "?" + urllib.parse.urlencode(
        {"lang": "CN", "startDate": start_date, "endDate": end_date})
    with urllib.request.urlopen(url, timeout=30) as response:
        body = response.read(2_000_001)
    if len(body) > 2_000_000:
        raise ValueError("fixing response is too large")
    raw = json.dumps({"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(),
                      "response_text": body.decode("utf-8")}, ensure_ascii=False).encode()
    parsed = load_fr007_fixings(raw)
    binding = InputStore(path).put(raw, "fr007_fixings")
    return {**binding, "dates": list(parsed["rates"]), "source": url}


def import_contracts(config: dict, raw: bytes, controls: dict) -> tuple[dict, dict]:
    """Parse one contract per CSV row and reconcile original-principal controls."""
    from .alm import _parse_contract

    exact_keys(controls, {"asset", "liability"}, set(), "import principal controls")
    expected = {side: finite_number(value, f"{side} control", minimum=0) for side, value in controls.items()}
    required = {"name", "side", "notional", "start_date", "maturity_date", "payment_months",
                "principal_profile", "rate_type"}
    optional = {"fixed_rate", "spread", "historical_fixings", "end_of_month", "calendar", "day_count",
                "reset_months", "index", "annual_prepayment", "annual_withdrawal", "withdrawal_interest_rate"}
    number_fields = {"notional", "fixed_rate", "spread", "annual_prepayment", "annual_withdrawal",
                     "withdrawal_interest_rate"}
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        fields = reader.fieldnames
        if (not fields or len(fields) != len(set(fields)) or not required <= set(fields)
                or set(fields) - required - optional):
            raise ValueError("contract CSV requires unique declared columns")
        records, sums, names = [], {"asset": [], "liability": []}, set()
        for row in reader:
            line = reader.line_num
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("CSV row has wrong field count")
                record = {k: v.strip() for k, v in row.items() if v.strip()}
                for field in number_fields & record.keys():
                    record[field] = finite_number(float(record[field]), field)
                for field in {"payment_months", "reset_months"} & record.keys():
                    record[field] = int(record[field])
                if "historical_fixings" in record:
                    record["historical_fixings"] = json.loads(record["historical_fixings"])
                if "end_of_month" in record:
                    if record["end_of_month"] not in ("true", "false"):
                        raise ValueError("end_of_month must be true or false")
                    record["end_of_month"] = record["end_of_month"] == "true"
                if config.get("currency") == "CNY":
                    record.setdefault("calendar", "CN_IB")
                contract = _parse_contract(record)
                if contract.name in names:
                    raise ValueError("duplicate contract name")
                names.add(contract.name)
                sums[contract.side].append(contract.notional)
                records.append(record)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"contract CSV line {line}: {exc}") from exc
    except (UnicodeError, csv.Error) as exc:
        raise ValueError(f"invalid contract CSV: {exc}") from exc
    if not records:
        raise ValueError("contract CSV has no contracts")
    totals = {side: math.fsum(values) for side, values in sums.items()}
    for side, total in totals.items():
        if not math.isclose(total, expected[side], rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"{side} original-principal control mismatch: {total} versus {expected[side]}")
    result = copy.deepcopy(config)
    result["contracts"] = records
    return result, {"csv_sha256": _sha(raw), "row_count": len(records), "controls": expected,
                    "original_principal": totals,
                    "basis": "original contractual principal; excludes NMD and is not a general-ledger balance"}


def compare_alm_results(records: list[tuple[int, dict]]) -> dict:
    """Side-by-side values; deltas only have matching currency, date and NII basis."""
    if len(records) < 2:
        raise ValueError("comparison requires at least two saved ALM results")
    rows = []
    for identifier, result in records:
        base = result["base"]
        rows.append({"job_id": identifier, "book_name": result["book_name"], "as_of": result["as_of"],
                     "currency": result["currency"], "eve": base["eve"], "runoff_nii": base["nii_12m"],
                     "operating_nii": result.get("operating", {}).get("nii_12m"),
                     "behavior_mode": result.get("behavior_mode", "unspecified"),
                     "raw_sha256": result.get("provenance", {}).get("raw_sha256")})
    matching = len({(r["currency"], r["as_of"], r["behavior_mode"]) for r in rows}) == 1
    if matching:
        for row in rows:
            row["eve_difference_to_first"] = row["eve"] - rows[0]["eve"]
            row["runoff_nii_difference_to_first"] = row["runoff_nii"] - rows[0]["runoff_nii"]
    return {"rows": rows, "same_date_currency_behavior": matching,
            "interpretation": "cross-sectional comparisons; cross-date values are not time P&L; no FX aggregation"}
