"""Explicit-date Treasury par quotes and a disclosed synthetic-tool bootstrap.

The published CMT rates are par yields, not zero yields. This module constructs
its own continuous zero curve; it does not reproduce Treasury's official curve
methodology or executable Treasury security prices.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from bank_risk.core import BP, ZeroCurve
from bank_risk.data import _observation_date

TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_yield_curve&field_tdr_date_value={year}"
)
PAR_NODES = (
    ("BC_1MONTH", 1 / 12), ("BC_2MONTH", 2 / 12), ("BC_3MONTH", 3 / 12),
    ("BC_4MONTH", 4 / 12), ("BC_6MONTH", 0.5), ("BC_1YEAR", 1.0),
    ("BC_2YEAR", 2.0), ("BC_3YEAR", 3.0), ("BC_5YEAR", 5.0),
    ("BC_7YEAR", 7.0), ("BC_10YEAR", 10.0),
)
_ATOM = "{http://www.w3.org/2005/Atom}"
_META = "{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}"
_DATA = "{http://schemas.microsoft.com/ado/2007/08/dataservices}"
_CONSTRUCTION = {
    "short_end": (
        "For T <= 0.5, D(T)=(1+c/2)^(-2*T) and z=2*log1p(c/2), using decimal "
        "par quote c. This is a fractional-period semiannual model mapping."
    ),
    "short_end_anchor": (
        "The 1/365-year node inherits the 1-month continuous zero rate. Constant "
        "zero over 0..1 month is a derived assumption, not an observed overnight quote. "
        "The core curve only accepts positive times from 1/365 through 10 years; "
        "the dated valuation layer separately defines D(reference_date)=1."
    ),
    "long_end": (
        "For T >= 1, solve an ideal semiannual par instrument: "
        "sum(c/2 * D(k/2), k=1..2*T) + D(T) = 1. "
        "Bootstrap each terminal continuous zero with brentq on [-2,2], xtol=1e-13."
    ),
    "interpolation": "Linear continuous zero rates between constructed nodes.",
    "time_basis": "Model years; dated valuation maps dates using ACT/365F.",
}
_LIMITS = (
    "Treasury CMT inputs are published par yields. The resulting zero curve and "
    "short instruments are project models, not official Treasury zero rates or "
    "actual bill prices. Calibration verifies only the declared theoretical tools. "
    "The curve is not asserted to be executable or arbitrage-free. Negative implied "
    "forwards are reported without clipping. Only non-negative finite input par "
    "quotes are supported; dates and tenors are never filled. The maximum time is "
    "10 ACT/365F years, which may be shorter than 10 calendar years. Published "
    "data may be revised and do not establish historical point-in-time availability."
)


def _source_date(value: str | None) -> str:
    if not isinstance(value, str) or re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T00:00:00", value
    ) is None:
        raise ValueError("Treasury NEW_DATE must have exact format YYYY-MM-DDT00:00:00")
    return _observation_date(value[:10])


def _rows(raw: bytes) -> dict[str, dict[str, str | None]]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed Treasury XML: {exc}") from exc
    if root.tag != f"{_ATOM}feed":
        raise ValueError("Treasury XML must contain a namespace-qualified Atom feed")
    if any(child.tag.rsplit("}", 1)[-1] == "entry" and child.tag != f"{_ATOM}entry"
           for child in root):
        raise ValueError("Treasury XML entries must use the Atom namespace")
    rows = {}
    for entry in root.findall(f"{_ATOM}entry"):
        properties = entry.findall(f"{_ATOM}content/{_META}properties")
        if len(properties) != 1:
            raise ValueError("Each Treasury XML entry must contain exactly one properties element")
        row = {}
        for field in properties[0]:
            if not field.tag.startswith(_DATA):
                raise ValueError("Treasury XML columns must use the data-services namespace")
            column = field.tag[len(_DATA):]
            if column in row:
                raise ValueError(f"Treasury XML contains duplicate column: {column}")
            if list(field):
                raise ValueError(f"Treasury XML column {column} must contain scalar text")
            row[column] = None if field.get(f"{_META}null") in {"true", "1"} else field.text
        observation = _source_date(row.get("NEW_DATE"))
        if observation in rows:
            raise ValueError(f"Treasury XML contains duplicate observation date: {observation}")
        rows[observation] = row
    return rows


def _rates(row: dict[str, str | None], observation: str) -> dict[str, float]:
    rates = {}
    for column, _ in PAR_NODES:
        try:
            value = float(row.get(column))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{observation}: missing or invalid {column} par yield") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{observation}: {column} par yield must be finite and non-negative")
        rates[column] = value / 100.0
    return rates


def _valid_dates(rows: dict[str, dict[str, str | None]]) -> list[str]:
    valid = []
    for observation, row in rows.items():
        try:
            _rates(row, observation)
        except ValueError:
            continue
        valid.append(observation)
    return sorted(valid)


def treasury_dates(path: Path | str) -> list[str]:
    """List complete finite non-negative quote dates, without choosing or filling one.

    Incomplete quote rows are excluded. Invalid dates, duplicate dates/columns,
    and malformed XML structure are rejected for the entire source file. Curve
    calibration remains a separate validation performed by load_treasury_curve.
    """
    return _valid_dates(_rows(Path(path).read_bytes()))


def _par_value(curve: ZeroCurve, tenor: float, coupon: float) -> float:
    discounts = curve.discount(np.arange(1, int(2 * tenor) + 1, dtype=float) / 2)
    value = math.fsum(coupon / 2 * float(discount) for discount in discounts) + float(discounts[-1])
    if not math.isfinite(value):
        raise ValueError("Synthetic par instrument produces a non-finite value")
    return value


def build_par_curve(
    par_rates: Mapping[str, float], *, anchor_spread_bps: float = 0.0,
) -> tuple[ZeroCurve, dict]:
    """Bootstrap exactly the eleven PAR_NODES, supplied as decimal par yields.

    Mapping keys are source field names, such as BC_1MONTH and BC_10YEAR. Missing
    or additional keys are rejected so percent/decimal conversions and source
    selection remain explicit. The 1-day zero node is derived, not an input.
    An optional continuous-zero spread changes only this unobserved anchor;
    observed quote nodes and their theoretical repricing remain unchanged.
    """
    if isinstance(anchor_spread_bps, bool) or not isinstance(anchor_spread_bps, Real):
        raise ValueError("anchor_spread_bps must be a finite real number")
    try:
        spread = float(anchor_spread_bps)
    except (ValueError, OverflowError) as exc:
        raise ValueError("anchor_spread_bps must be a finite real number") from exc
    if not math.isfinite(spread):
        raise ValueError("anchor_spread_bps must be a finite real number")
    if not isinstance(par_rates, Mapping):
        raise ValueError("par_rates must map the eleven Treasury column names to decimal rates")
    columns = {column for column, _ in PAR_NODES}
    if set(par_rates) != columns:
        raise ValueError("par_rates must contain exactly the eleven required Treasury columns")
    rates = {}
    for column, _ in PAR_NODES:
        try:
            value = float(par_rates[column])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{column} par rate must be finite and non-negative") from exc
        if isinstance(par_rates[column], bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{column} par rate must be finite and non-negative")
        rates[column] = value

    first_zero = 2 * math.log1p(rates[PAR_NODES[0][0]] / 2) + spread * BP
    tenors, zeros = [1 / 365], [first_zero]
    for column, tenor in PAR_NODES:
        coupon = rates[column]
        if tenor <= 0.5:
            zero = 2 * math.log1p(coupon / 2)
        else:
            def residual(terminal_zero):
                candidate = ZeroCurve(tuple([*tenors, tenor]), tuple([*zeros, terminal_zero]))
                return _par_value(candidate, tenor, coupon) - 1.0

            try:
                zero = brentq(residual, -2.0, 2.0, xtol=1e-13)
            except (ValueError, OverflowError, RuntimeError) as exc:
                raise ValueError(f"Cannot calibrate {column} within zero-rate bounds [-2, 2]") from exc
        tenors.append(tenor)
        zeros.append(zero)
    curve = ZeroCurve(tuple(tenors), tuple(zeros))
    discounts = curve.discount(curve.tenors)

    nodes = []
    for index, (column, tenor) in enumerate(PAR_NODES, start=1):
        zero, discount = curve.rates[index], float(discounts[index])
        if tenor <= 0.5:
            implied = 2 * math.expm1(zero / 2)
            price_error = None
        else:
            coupon_discounts = curve.discount(np.arange(1, int(2 * tenor) + 1) / 2)
            implied = 2 * (1 - discount) / math.fsum(float(d) for d in coupon_discounts)
            price_error = _par_value(curve, tenor, rates[column]) - 1.0
        nodes.append({
            "tenor": tenor,
            "source_column": column,
            "par_rate_percent": rates[column] * 100,
            "zero_rate_decimal": zero,
            "discount_factor": discount,
            "model_implied_quote_percent": implied * 100,
            "quote_error_bps": (implied - rates[column]) * 10000,
            "model_price_error": price_error,
        })
    max_quote_error = max(abs(node["quote_error_bps"]) for node in nodes)
    max_price_error = max(
        abs(node["model_price_error"]) for node in nodes if node["model_price_error"] is not None
    )
    if not math.isfinite(max_quote_error) or max_quote_error > 1e-6:
        raise ValueError("Treasury model quote calibration error exceeds 1e-6 basis points")
    if not math.isfinite(max_price_error) or max_price_error > 1e-10:
        raise ValueError("Treasury synthetic par price calibration error exceeds 1e-10 unit face")

    intervals = []
    for left, right in zip(range(len(tenors) - 1), range(1, len(tenors))):
        forward = (zeros[right] * tenors[right] - zeros[left] * tenors[left]) / (
            tenors[right] - tenors[left]
        )
        intervals.append({
            "start_tenor": tenors[left], "end_tenor": tenors[right],
            "average_forward_rate_decimal": forward,
        })
    forwards = [interval["average_forward_rate_decimal"] for interval in intervals]
    diagnostics = {
        "nodes": nodes,
        "short_end_anchor": {
            "tenor": curve.tenors[0], "zero_rate_decimal": first_zero,
            "discount_factor": float(discounts[0]), "derived_from": "BC_1MONTH",
            "observed_quote": False,
        },
        "max_quote_error_bps": max_quote_error,
        "max_model_price_error": max_price_error,
        "forward_rates": {
            "intervals": intervals, "min": min(forwards), "max": max(forwards),
            "negative_count": sum(forward < 0 for forward in forwards),
        },
    }
    if spread != 0.0:
        diagnostics["short_end_anchor"]["spread_bps"] = spread
    return curve, diagnostics


def load_treasury_curve(path: Path | str, observation_date: str) -> tuple[ZeroCurve, dict]:
    """Load the exact requested quote date and disclose the model and source bytes."""
    observation = _observation_date(observation_date)
    source_path = Path(path)
    raw = source_path.read_bytes()
    rows = _rows(raw)
    if observation not in rows:
        raise ValueError(f"Treasury observation date {observation} is absent; no date fallback is allowed")
    rates = _rates(rows[observation], observation)
    curve, diagnostics = build_par_curve(rates)
    provenance = {
        "source": "treasury_par_bootstrap",
        "source_url": TREASURY_URL.format(year=observation[:4]),
        "observation_date": observation,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "path": str(source_path.resolve()),
        "construction": dict(_CONSTRUCTION),
        "limits": _LIMITS,
        "calibration": diagnostics,
        "raw_quotes": [
            {"tenor": tenor, "source_column": column,
             "par_rate_percent": float(rows[observation][column])}
            for column, tenor in PAR_NODES
        ],
        "quality": {
            "columns": [column for column, _ in PAR_NODES],
            "source_unit": "percent", "curve_unit": "decimal", "compounding": "continuous",
            "missing_data_filled": False,
        },
    }
    return curve, provenance


def fetch_treasury(year: int, path: Path | str = "data/raw/treasury_par.xml") -> dict:
    """Validate a single requested year before atomically replacing the canonical XML.

    At least one complete finite non-negative quote row must be present. Every
    row, including incomplete rows, must belong to the requested year. Failures
    preserve the old file and remove temporary files; no snapshots are created.
    """
    if isinstance(year, bool) or not isinstance(year, Integral) or not 1990 <= year <= 9999:
        raise ValueError("Treasury year must be an integer between 1990 and 9999")
    source_url = TREASURY_URL.format(year=int(year))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    request = urllib.request.Request(
        source_url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; BankQuantLab/0.1; research data client)"
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ValueError(f"Treasury download returned HTTP {response.status}, expected 200")
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{target.name}.", suffix=".tmp",
                dir=target.parent, delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                shutil.copyfileobj(response, temporary)
        raw = temporary_path.read_bytes()
        rows = _rows(raw)
        if any(int(observation[:4]) != year for observation in rows):
            raise ValueError(f"Treasury download contains dates outside requested year {year}")
        valid_dates = _valid_dates(rows)
        if not valid_dates:
            raise ValueError("Treasury download contains no complete finite non-negative par quote row")
        metadata = {
            "path": str(target.resolve()), "year": int(year), "source_url": source_url,
            "valid_dates": len(valid_dates), "latest_observation_date": valid_dates[-1],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        os.replace(temporary_path, target)
        return metadata
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
