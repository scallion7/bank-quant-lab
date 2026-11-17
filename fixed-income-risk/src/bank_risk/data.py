"""Explicit-date access to the Federal Reserve's fitted GSW zero curves.

Only SVENY01 through SVENY10 are used: these are annual-tenor, continuously
compounded zero yields quoted in percent.  Missing data are never filled, and
no date is selected on behalf of the caller.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import shutil
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

from bank_risk.core import ZeroCurve

GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
_ZERO_COLUMNS = tuple(f"SVENY{year:02d}" for year in range(1, 11))
_TENORS = tuple(float(year) for year in range(1, 11))
_CAVEAT = (
    "GSW zero yields are fitted estimates from off-the-run Treasury coupon securities, "
    "not executable quotes. This staff research product is not an official statistical "
    "release and is subject to delay, revision and methodological changes. "
    "Only the observed 1–10 year zero-yield nodes are used; no dates are filled."
)


def _observation_date(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError("observation date must have the exact format YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid observation date: {value}") from exc
    return value


def _parse_rows(raw: bytes) -> dict[str, dict[str, str]]:
    """Locate the real CSV header after its preamble and reject ambiguous dates."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next((row for row in reader if row and row[0] == "Date"), None)
    if header is None:
        raise ValueError("GSW CSV has no Date header")
    if len(header) != len(set(header)):
        raise ValueError("GSW CSV contains duplicate column names")
    missing = set(_ZERO_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"GSW CSV is missing zero-yield columns: {', '.join(sorted(missing))}")
    indices = {column: header.index(column) for column in _ZERO_COLUMNS}
    result = {}
    for row in reader:
        if not row or all(not field.strip() for field in row):
            continue
        if len(row) > len(header):
            raise ValueError(f"GSW CSV has too many fields on line {reader.line_num}")
        observation = _observation_date(row[0])
        if observation in result:
            raise ValueError(f"GSW CSV contains duplicate observation date: {observation}")
        # Truncated or empty yield cells remain missing rather than becoming zero.
        result[observation] = {
            column: row[index] if index < len(row) else ""
            for column, index in indices.items()
        }
    return result


def _rows(raw: bytes) -> dict[str, dict[str, str]]:
    try:
        return _parse_rows(raw)
    except csv.Error as exc:
        raise ValueError(f"Malformed GSW CSV: {exc}") from exc


def _rates(row: dict[str, str], observation: str) -> tuple[float, ...]:
    rates = []
    for column in _ZERO_COLUMNS:
        try:
            value = float(row[column])
        except ValueError as exc:
            raise ValueError(f"{observation}: missing or invalid {column} zero yield") from exc
        if not math.isfinite(value):
            raise ValueError(f"{observation}: non-finite {column} zero yield")
        rates.append(value / 100.0)
    return tuple(rates)


def _valid_dates(rows: dict[str, dict[str, str]]) -> list[str]:
    valid = []
    for observation, row in rows.items():
        try:
            _rates(row, observation)
        except ValueError:
            continue
        valid.append(observation)
    return sorted(valid)


def gsw_dates(path: Path | str) -> list[str]:
    """Return all dates with finite 1–10Y zero yields, without choosing a date.

    Missing and non-finite curve rows are excluded. Structural errors, invalid
    calendar dates and duplicate observation dates make the file ambiguous and
    are rejected instead of silently deduplicated.
    """
    return _valid_dates(_rows(Path(path).read_bytes()))


def load_gsw(path: Path | str, observation_date: str) -> tuple[ZeroCurve, dict]:
    """Load exactly one requested observation and provenance for those file bytes."""
    observation = _observation_date(observation_date)
    source_path = Path(path)
    raw = source_path.read_bytes()
    rows = _rows(raw)
    if observation not in rows:
        raise ValueError(f"GSW observation date {observation} is absent; no date fallback is allowed")
    curve = ZeroCurve(_TENORS, _rates(rows[observation], observation))
    provenance = {
        "source": "gsw",
        "source_url": GSW_URL,
        "observation_date": observation,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "path": str(source_path.resolve()),
        "caveat": _CAVEAT,
        "quality": {
            "columns": list(_ZERO_COLUMNS),
            "source_unit": "percent",
            "curve_unit": "decimal",
            "compounding": "continuous",
            "missing_data_filled": False,
        },
    }
    return curve, provenance


def fetch_gsw(path: Path | str = "data/raw/gsw.csv") -> dict:
    """Validate a download before atomically replacing the one canonical CSV.

    Network and validation errors propagate; the previous file is preserved.
    The urllib timeout is 30 seconds per blocking network operation. No
    manifest or historical copy is created.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    request = urllib.request.Request(
        GSW_URL,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; BankQuantLab/0.1; research data client)"
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError(f"GSW download returned HTTP {response.status}, expected 200")
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{target.name}.", suffix=".tmp",
                dir=target.parent, delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                shutil.copyfileobj(response, temporary)
        raw = temporary_path.read_bytes()
        valid_dates = _valid_dates(_rows(raw))
        if not valid_dates:
            raise ValueError("GSW download contains no complete finite 1–10Y zero curve")
        metadata = {
            "path": str(target.resolve()),
            "valid_dates": len(valid_dates),
            "latest_observation_date": valid_dates[-1],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        os.replace(temporary_path, target)
        return metadata
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
