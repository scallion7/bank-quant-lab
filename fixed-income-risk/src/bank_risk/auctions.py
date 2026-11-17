"""Fixed historical Treasury auction evidence, separate from curve valuation.

Only the three disclosed January 2025 fixed-rate auctions are accepted.  The
official issue date is the auction settlement date; no T+n inference is made.
The conversion follows 31 CFR 356 Appendix B, not fractional-power discounting
or a fitted secondary-market curve. Analysis is entirely in memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import urllib.request
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext
from pathlib import Path

from bank_risk.dated import (
    DatedBond,
    accrued_interest,
    coupon_schedule,
    dated_cashflows,
    parse_date,
)

AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
    "v1/accounting/od/auctions_query?filter="
    "cusip%3Ain%3A%2891282CMH1%2C91282CLW9%2C912810UE6%29"
    "%2Cauction_date%3Agte%3A2025-01-01%2Cauction_date%3Alte%3A2025-01-31"
    "&page%5Bsize%5D=100&sort=auction_date"
)
REGULATION_URL = (
    "https://www.ecfr.gov/current/title-31/subtitle-B/chapter-II/subchapter-A/"
    "part-356/appendix-Appendix%20B%20to%20Part%20356"
)
_PDF_ROOT = "https://treasurydirect.gov/instit/annceresult/press/preanre/2025/"
# Contract identity is frozen; yields and prices are parsed from source evidence,
# never replaced by expected numerical answers in the conversion.
_CONTRACTS = {
    ("91282CLW9", "2025-01-07"): {
        "security_type": "Note", "issue_date": "2025-01-15",
        "dated_date": "2024-11-15", "maturity_date": "2034-11-15",
        "first_int_payment_date": "2025-05-15", "reopening": "Yes",
        "coupon_percent": Decimal("4.25"), "end_of_month": False,
        "pdf_filenm_comp_results": "R_20250107_2.pdf",
        "pdf_filenm_announcemt": "A_20250102_3.pdf",
    },
    ("912810UE6", "2025-01-08"): {
        "security_type": "Bond", "issue_date": "2025-01-15",
        "dated_date": "2024-11-15", "maturity_date": "2054-11-15",
        "first_int_payment_date": "2025-05-15", "reopening": "Yes",
        "coupon_percent": Decimal("4.5"), "end_of_month": False,
        "pdf_filenm_comp_results": "R_20250108_2.pdf",
        "pdf_filenm_announcemt": "A_20250102_2.pdf",
    },
    ("91282CMH1", "2025-01-27"): {
        "security_type": "Note", "issue_date": "2025-01-31",
        "dated_date": "2025-01-31", "maturity_date": "2027-01-31",
        "first_int_payment_date": "2025-07-31", "reopening": "No",
        "coupon_percent": Decimal("4.125"), "end_of_month": True,
        "pdf_filenm_comp_results": "R_20250127_1.pdf",
        "pdf_filenm_announcemt": "A_20250123_7.pdf",
    },
}
_PRODUCT = {
    "first_int_period": "Normal", "int_payment_frequency": "Semi-Annual",
    "floating_rate": "No", "inflation_index_security": "No", "callable": "No",
}
_REQUIRED = {
    "cusip", "auction_date", "security_type", "issue_date", "dated_date", "maturity_date",
    "first_int_payment_date", "original_issue_date", "original_dated_date", "reopening",
    "int_rate", "high_yield", "price_per100", "accrued_int_per1000",
    "pdf_filenm_comp_results", "pdf_filenm_announcemt", *_PRODUCT,
}
_LIMITS = [
    "Three fixed historical primary-market auctions; not secondary-market executable prices.",
    "Only regular non-callable, non-indexed fixed semiannual contracts; no stubs or ex-coupon rules.",
    "Yield conversion uses unadjusted contractual dates and the published issue/settlement date.",
    "Following payment dates are disclosed separately by the existing dated engine; payment "
    "delays do not change the auction conversion or create additional coupon interest.",
    "No zero curve is constructed or extrapolated, including for the 30-year bond; "
    "this does not validate the project's CMT curve against traded bond prices.",
    "Published historical data may be revised; the source hash records the bytes analyzed, "
    "not historical point-in-time availability or an independently authenticated signature.",
]


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Auction JSON contains duplicate key: {key}")
        result[key] = value
    return result


def _number(row: dict, field: str, *, positive: bool = False) -> Decimal:
    value = row[field]
    if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError(f"{field} must be a finite decimal source string")
    try:
        number = Decimal(value)
        finite = math.isfinite(float(number))
    except (InvalidOperation, OverflowError, ValueError) as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not finite or (number <= 0 if positive else number < 0):
        raise ValueError(f"{field} must be finite and {'positive' if positive else 'nonnegative'}")
    return number


def _rounded(value: Decimal, places: int) -> Decimal:
    try:
        return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError("Auction decimal exceeds supported precision") from exc


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def _analyze_record(row: dict) -> dict:
    if not isinstance(row, dict) or _REQUIRED - row.keys():
        missing = sorted(_REQUIRED - row.keys()) if isinstance(row, dict) else []
        raise ValueError(f"Auction record must contain required fields; missing={missing}")
    identity = (row["cusip"], row["auction_date"])
    if not all(isinstance(value, str) for value in identity) or identity not in _CONTRACTS:
        raise ValueError("Auction record is outside the three frozen CUSIP/auction-date identities")
    expected = _CONTRACTS[identity]
    for field, value in _PRODUCT.items():
        if row[field] != value:
            raise ValueError(f"Unsupported auction product: {field} must be {value}")
    for field, value in expected.items():
        if field not in {"coupon_percent", "end_of_month"} and row[field] != value:
            raise ValueError(f"Frozen auction contract {identity[0]} has inconsistent {field}")
    dates = {field: parse_date(row[field]) for field in (
        "auction_date", "issue_date", "dated_date", "maturity_date", "first_int_payment_date"
    )}
    issue, dated = dates["issue_date"], dates["dated_date"]
    if not dates["auction_date"] <= issue or not dated <= issue < dates["first_int_payment_date"]:
        raise ValueError("Auction and settlement dates are inconsistent with the first coupon period")
    for field in ("original_issue_date", "original_dated_date"):
        value = row[field]
        if row["reopening"] == "Yes":
            if value != row["dated_date"]:
                raise ValueError(f"Reopened regular auction has inconsistent {field}")
        elif value not in ("null", row["dated_date"]):
            raise ValueError(f"New regular auction has inconsistent {field}")
    coupon = _number(row, "int_rate", positive=True)
    if coupon != expected["coupon_percent"]:
        raise ValueError("Coupon differs from the frozen CUSIP contract")
    annual_yield = _number(row, "high_yield") / 100
    published_clean = _number(row, "price_per100", positive=True)
    ai_missing = row["accrued_int_per1000"] == "null"
    if ai_missing:
        if row["reopening"] != "No" or issue != dated:
            raise ValueError("Missing accrued interest allowed only for Normal new issue at dated_date")
        published_ai = Decimal(0)
    else:
        published_ai = _number(row, "accrued_int_per1000")
    if _rounded(published_clean, 6) != published_clean or _rounded(published_ai, 5) != published_ai:
        raise ValueError("Published price/AI exceeds official six/five decimal precision")

    bond = DatedBond(identity[0], dated, dates["maturity_date"], float(coupon / 100),
                     1000, expected["end_of_month"])
    schedule = coupon_schedule(bond)
    if schedule[1] != dates["first_int_payment_date"]:
        raise ValueError("Official first coupon differs from the existing dated-engine schedule")
    r, s, n = (schedule[1] - issue).days, (schedule[1] - dated).days, len(schedule) - 2
    with localcontext() as context:
        context.prec = 50
        half_coupon, half_yield = coupon / 2, annual_yield / 2
        fraction = Decimal(r) / s
        v = 1 / (1 + half_yield)
        annuity = sum((v ** k for k in range(1, n + 1)), Decimal(0))
        dirty = (half_coupon + half_coupon * annuity + 100 * v ** n) / (
            1 + fraction * half_yield
        )
        mathematical_ai = 10 * half_coupon * Decimal(s - r) / s
        rounded_ai = _rounded(mathematical_ai, 5)
        clean_before_rounding = dirty - rounded_ai / 10
        rounded_clean = _rounded(clean_before_rounding, 6)
        clean_error = clean_before_rounding - published_clean
        ai_error = mathematical_ai - published_ai
        engine_ai_error = Decimal(str(accrued_interest(bond, issue))) - mathematical_ai
        price_pass = rounded_clean == published_clean
        ai_pass = rounded_ai == published_ai
        engine_pass = abs(engine_ai_error) <= Decimal("1e-12")
        validated = price_pass and ai_pass and engine_pass
        validation = {
            "high_yield_percent": float(annual_yield * 100),
            "remaining_days_to_first_coupon": r, "days_in_coupon_period": s,
            "full_periods_after_first_coupon": n,
            "dirty_price_per100_before_rounding": float(dirty),
            "clean_price_per100_before_rounding": float(clean_before_rounding),
            "mathematical_ai_per1000": float(mathematical_ai),
            "calculated_clean_price_per100": format(rounded_clean, ".6f"),
            "published_clean_price_per100": format(published_clean, ".6f"),
            "calculated_ai_per1000": format(rounded_ai, ".5f"),
            "published_ai_per1000": format(published_ai, ".5f"),
            "published_dirty_price_per100": float(published_clean + published_ai / 10),
            "clean_price_rounding_error_per100": float(clean_error),
            "ai_rounding_error_per1000": float(ai_error),
            "dated_engine_ai_error_per1000": float(engine_ai_error),
            "ai_zero_inferred_from_new_issue_contract": ai_missing,
            "price_pass": price_pass, "ai_pass": ai_pass,
            "dated_engine_ai_pass": engine_pass,
        }
    return {
        "cusip": identity[0], "auction_date": identity[1],
        "contract": {
            "security_type": row["security_type"], "dated_date": dated.isoformat(),
            "issue_date": issue.isoformat(), "settlement_date": issue.isoformat(),
            "maturity_date": row["maturity_date"], "coupon_rate_percent": float(coupon),
            "first_interest_payment_date": row["first_int_payment_date"],
            "end_of_month": expected["end_of_month"], "reopening": row["reopening"] == "Yes",
            "frequency": "Semi-Annual", "first_interest_period": "Normal",
        },
        "schedule": [{
            "accrual_start": flow["accrual_start"].isoformat(),
            "contract_date": flow["accrual_end"].isoformat(),
            "following_payment_date": flow["payment_date"].isoformat(),
            "coupon_per1000": flow["coupon_amount"],
            "principal_per1000": flow["principal_amount"],
        } for flow in dated_cashflows(bond)],
        "quote_validation": validation,
        "pdf_urls": {
            "results": _PDF_ROOT + row["pdf_filenm_comp_results"],
            "announcement": _PDF_ROOT + row["pdf_filenm_announcemt"],
        },
        "passed": validated,
    }


def analyze_auctions(raw: bytes, source_path: str | None = None) -> dict:
    """Validate exact input bytes without reading paths or accessing the network.

    Malformed products, identities and source structures raise ValueError.
    Well-formed numerical discrepancies remain visible with passed=False.
    Metadata is retained in the source file, not copied wholesale into results.
    """
    if not isinstance(raw, bytes):
        raise ValueError("Auction analysis requires raw bytes")
    if source_path is not None and not isinstance(source_path, str):
        raise ValueError("source_path must be a string or None; it is descriptive only")
    try:
        response = json.loads(
            raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Malformed auction JSON") from exc
    if not isinstance(response, dict) or not isinstance(response.get("data"), list):
        raise ValueError("Auction response must contain a data list")
    rows = response["data"]
    if len(rows) != len(_CONTRACTS):
        raise ValueError("Auction response must contain exactly the three frozen records")
    # A caller's Decimal precision/traps must not change source acceptance or
    # the declared 50-digit calculation and public settlement rounding.
    with localcontext(Context(prec=50)):
        records = [_analyze_record(row) for row in rows]
    identities = [(row["cusip"], row["auction_date"]) for row in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Auction response contains duplicate CUSIP/auction-date records")
    # Fiscal Data supplies these in real responses; minimal offline fixtures may
    # omit metadata. Never accept a paginated or count-inconsistent full response.
    if "meta" in response:
        metadata = response["meta"]
        if not isinstance(metadata, dict) or any(
            metadata.get(field) != expected for field, expected in (
                ("count", 3), ("total-count", 3), ("total-pages", 1)
            )
        ):
            raise ValueError("Auction response metadata count/page mismatch")
    if "links" in response and (
        not isinstance(response["links"], dict) or response["links"].get("next") is not None
    ):
        raise ValueError("Auction response must not have an unconsumed next page")
    records.sort(key=lambda row: (row["auction_date"], row["cusip"]))
    return {
        "schema_version": 1,
        "source": {
            "source": "treasury_primary_auction", "source_url": AUCTIONS_URL,
            "file_sha256": hashlib.sha256(raw).hexdigest(), "path": source_path,
            "record_count": len(records), "market": "primary_auction",
            "regulation_url": REGULATION_URL,
        },
        "conventions": {
            "currency": "USD", "settlement": "Published issue_date, not inferred T+n.",
            "discounting": "First fraction simple; subsequent full periods semiannual compound.",
            "rounding": "AI per 1000 HALF_UP to 5 places, then subtract AI/10; clean per 100 "
                        "HALF_UP to 6 places. Internal Decimal precision: 50.",
            "acceptance": "Exact equality of official rounded price and AI; engine AI abs <=1e-12.",
            "curve_used": False,
        },
        "records": records, "passed": all(record["passed"] for record in records),
        "limits": list(_LIMITS),
    }


def fetch_auctions(path: Path | str = "data/raw/treasury_auctions.json") -> dict:
    """Download the fixed three-row query, validate, then replace one canonical file.

    Failure preserves any existing file. Temporary atomic-write files are always
    removed; no snapshot or second persistent format is generated.
    """
    target = Path(path)
    request = urllib.request.Request(
        AUCTIONS_URL, headers={"User-Agent": "BankQuantLab/1.1 public research data client"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise ValueError(f"Auction download returned HTTP {response.status}, expected 200")
        raw = response.read()
    analysis = analyze_auctions(raw, str(target.resolve()))
    if not analysis["passed"]:
        raise ValueError("Official auction price/accrued-interest validation failed; source preserved")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp", dir=target.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(raw)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return {
        "path": str(target.resolve()), "source_url": AUCTIONS_URL,
        "sha256": analysis["source"]["file_sha256"], "records": 3, "passed": True,
    }
