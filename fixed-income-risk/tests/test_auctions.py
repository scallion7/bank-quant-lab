"""Official auction values, rounding order, product boundaries and atomic input."""

import hashlib
import io
import json
from decimal import Decimal, Inexact, localcontext

import pytest
import QuantLib as ql

from bank_risk.auctions import AUCTIONS_URL, analyze_auctions, fetch_auctions


@pytest.fixture
def official_rows():
    # Minimal fields from the three named official results, not another copy of
    # the full raw response. Omitted API allocation/metadata fields are irrelevant.
    rows = []
    for cusip, auction, issue, dated, maturity, first, kind, reopening, coupon, yld, price, ai, result, ann in [
        ("91282CMH1", "2025-01-27", "2025-01-31", "2025-01-31", "2027-01-31", "2025-07-31",
         "Note", "No", "4.125000", "4.2110", "99.836686", "null", "R_20250127_1.pdf", "A_20250123_7.pdf"),
        ("91282CLW9", "2025-01-07", "2025-01-15", "2024-11-15", "2034-11-15", "2025-05-15",
         "Note", "Yes", "4.250000", "4.6800", "96.631098", "7.1616000000", "R_20250107_2.pdf", "A_20250102_3.pdf"),
        ("912810UE6", "2025-01-08", "2025-01-15", "2024-11-15", "2054-11-15", "2025-05-15",
         "Bond", "Yes", "4.500000", "4.9130", "93.557438", "7.5828700000", "R_20250108_2.pdf", "A_20250102_2.pdf"),
    ]:
        rows.append({
            "cusip": cusip, "auction_date": auction, "issue_date": issue,
            "dated_date": dated, "maturity_date": maturity, "first_int_payment_date": first,
            "original_issue_date": dated if reopening == "Yes" else "null",
            "original_dated_date": dated if reopening == "Yes" else "null",
            "security_type": kind, "reopening": reopening, "int_rate": coupon,
            "high_yield": yld, "price_per100": price, "accrued_int_per1000": ai,
            "first_int_period": "Normal", "int_payment_frequency": "Semi-Annual",
            "floating_rate": "No", "inflation_index_security": "No", "callable": "No",
            "pdf_filenm_comp_results": result, "pdf_filenm_announcemt": ann,
        })
    return rows


def raw_response(rows, **extra):
    return json.dumps({"data": rows, **extra}).encode()


def by_cusip(result, cusip):
    return next(row for row in result["records"] if row["cusip"] == cusip)


def test_official_price_and_accrual_match_with_traceable_source(official_rows):
    raw = raw_response(official_rows)
    result = analyze_auctions(raw, "descriptive-not-read.json")
    assert result["passed"] is True
    assert result["source"]["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["source"]["source_url"] == AUCTIONS_URL
    assert result["source"]["path"] == "descriptive-not-read.json"
    assert result["source"]["market"] == "primary_auction"
    assert [row["auction_date"] for row in result["records"]] == [
        "2025-01-07", "2025-01-08", "2025-01-27",
    ]
    for row in result["records"]:
        validation = row["quote_validation"]
        assert validation["price_pass"] and validation["ai_pass"]
        assert validation["dated_engine_ai_pass"]
        assert abs(validation["clean_price_rounding_error_per100"]) <= 5e-7
        assert abs(validation["ai_rounding_error_per1000"]) <= 5e-6
        assert row["contract"]["settlement_date"] == row["contract"]["issue_date"]
        assert row["pdf_urls"]["results"].startswith("https://treasurydirect.gov/")
    assert "not secondary-market" in " ".join(result["limits"])
    json.dumps(result, allow_nan=False)


def test_fractional_first_period_is_simple_not_fractional_power(official_rows):
    row = by_cusip(analyze_auctions(raw_response(official_rows)), "91282CLW9")
    val = row["quote_validation"]
    assert (val["remaining_days_to_first_coupon"], val["days_in_coupon_period"],
            val["full_periods_after_first_coupon"]) == (120, 181, 19)
    # Independent cashflow sum with the wrong common convention must be detectably
    # different; the correct reference is the external published auction price.
    power_dirty = sum(2.125 / 1.0234 ** (120 / 181 + k) for k in range(20))
    power_dirty += 100 / 1.0234 ** (120 / 181 + 19)
    assert abs(power_dirty - val["dirty_price_per100_before_rounding"]) > 0.001
    assert val["dirty_price_per100_before_rounding"] == pytest.approx(
        97.34725751656836, abs=1e-11,
    )


def test_round_accrual_before_subtracting_to_reproduce_last_price_digit(official_rows):
    val = by_cusip(analyze_auctions(raw_response(official_rows)), "91282CLW9")["quote_validation"]
    assert val["calculated_ai_per1000"] == "7.16160"
    assert val["calculated_clean_price_per100"] == "96.631098"
    wrong_clean = val["dirty_price_per100_before_rounding"] - val["mathematical_ai_per1000"] / 10
    assert f"{wrong_clean:.6f}" == "96.631097"
    assert val["clean_price_per100_before_rounding"] == pytest.approx(96.63109751656836)


def test_caller_decimal_context_cannot_change_verification(official_rows):
    raw = raw_response(official_rows)
    baseline = analyze_auctions(raw)
    with localcontext() as context:
        context.prec = 4
        context.traps[Inexact] = True
        assert analyze_auctions(raw) == baseline


def test_date_engine_schedule_and_ai_have_independent_quantlib_reference(official_rows):
    result = analyze_auctions(raw_response(official_rows))
    for row in result["records"]:
        contract = row["contract"]
        start = ql.DateParser.parseISO(contract["dated_date"])
        maturity = ql.DateParser.parseISO(contract["maturity_date"])
        schedule = ql.Schedule(start, maturity, ql.Period(6, ql.Months), ql.NullCalendar(),
                               ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward,
                               contract["end_of_month"])
        assert [item["contract_date"] for item in row["schedule"]] == [
            day.ISO() for day in list(schedule)[1:]
        ]
        dc = ql.ActualActual(ql.ActualActual.Bond, schedule)
        issue = ql.DateParser.parseISO(contract["issue_date"])
        independent_ai = 1000 * contract["coupon_rate_percent"] / 100 * dc.yearFraction(start, issue)
        assert row["quote_validation"]["mathematical_ai_per1000"] == pytest.approx(
            independent_ai, abs=1e-12,
        )
    new = by_cusip(result, "91282CMH1")
    assert new["schedule"][-1]["contract_date"] == "2027-01-31"
    assert new["schedule"][-1]["following_payment_date"] == "2027-02-01"


def test_new_issue_price_matches_quantlib_unadjusted_contract_yield_price(official_rows):
    schedule = ql.Schedule(ql.Date(31, 1, 2025), ql.Date(31, 1, 2027), ql.Period(6, ql.Months),
                           ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                           ql.DateGeneration.Backward, True)
    dc = ql.ActualActual(ql.ActualActual.Bond, schedule)
    bond = ql.FixedRateBond(0, 100, schedule, [0.04125], dc, ql.Unadjusted)
    price = ql.BondFunctions.cleanPrice(bond, 0.04211, dc, ql.Compounded, ql.Semiannual,
                                       ql.Date(31, 1, 2025))
    validation = by_cusip(analyze_auctions(raw_response(official_rows)), "91282CMH1")["quote_validation"]
    assert validation["clean_price_per100_before_rounding"] == pytest.approx(price, abs=1e-11)
    assert validation["ai_zero_inferred_from_new_issue_contract"] is True


def test_analysis_uses_no_network_disk_or_curve_even_for_thirty_year_bond(official_rows, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Auction yield validation must not use file/network/curve pricing")
    monkeypatch.setattr("bank_risk.auctions.urllib.request.urlopen", forbidden)
    monkeypatch.setattr("pathlib.Path.read_bytes", forbidden)
    monkeypatch.setattr("bank_risk.core.ZeroCurve.discount", forbidden)
    monkeypatch.setattr("bank_risk.dated.value_dated_bond", forbidden)
    result = analyze_auctions(raw_response(official_rows), "/does/not/exist.json")
    assert result["conventions"]["curve_used"] is False
    assert len(by_cusip(result, "912810UE6")["schedule"]) == 60


@pytest.mark.parametrize("field,value", [
    ("first_int_period", "Short"), ("first_int_period", "Long"),
    ("floating_rate", "Yes"), ("inflation_index_security", "Yes"), ("callable", "Yes"),
    ("int_payment_frequency", "Quarterly"), ("security_type", "Bill"),
    ("cusip", "91282CLW8"), ("auction_date", "2025-01-28"),
    ("issue_date", "2025-02-01"), ("dated_date", "2025-01-30"),
    ("maturity_date", "2027-02-01"), ("first_int_payment_date", "2025-07-30"),
    ("original_issue_date", "2025-01-30"), ("original_dated_date", "2024-01-31"),
    ("int_rate", "4.25"), ("pdf_filenm_comp_results", "../other.pdf"),
    ("reopening", "Yes"),
])
def test_contract_product_and_frozen_identity_mismatches_fail(official_rows, field, value):
    official_rows[0][field] = value
    with pytest.raises(ValueError):
        analyze_auctions(raw_response(official_rows))


@pytest.mark.parametrize("field", ["cusip", "dated_date", "high_yield", "accrued_int_per1000",
                                  "original_issue_date", "first_int_period", "callable"])
def test_missing_fields_are_not_silently_filled(official_rows, field):
    del official_rows[0][field]
    with pytest.raises(ValueError, match="required fields"):
        analyze_auctions(raw_response(official_rows))


@pytest.mark.parametrize("field", ["high_yield", "int_rate", "price_per100", "accrued_int_per1000"])
@pytest.mark.parametrize("value", [None, True, 4.25, "NaN", "Infinity", "-1", "", "null"])
def test_invalid_source_numerics_are_rejected(official_rows, field, value):
    official_rows[1][field] = value
    with pytest.raises(ValueError):
        analyze_auctions(raw_response(official_rows))


def test_valid_numerical_discrepancy_is_reported_instead_of_hidden(official_rows):
    official_rows[1]["price_per100"] = "96.631099"
    official_rows[2]["accrued_int_per1000"] = "7.58288"
    result = analyze_auctions(raw_response(official_rows))
    assert result["passed"] is False
    assert by_cusip(result, "91282CLW9")["quote_validation"]["price_pass"] is False
    assert by_cusip(result, "912810UE6")["quote_validation"]["ai_pass"] is False


def test_source_precision_and_new_issue_explicit_zero(official_rows):
    official_rows[0]["accrued_int_per1000"] = "0.0000000000"
    result = analyze_auctions(raw_response(official_rows))
    assert result["passed"]
    assert not by_cusip(result, "91282CMH1")["quote_validation"]["ai_zero_inferred_from_new_issue_contract"]
    official_rows[0]["price_per100"] = "99.8366861"
    with pytest.raises(ValueError, match="precision"):
        analyze_auctions(raw_response(official_rows))


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "extra", "null", "list"])
def test_duplicate_missing_extra_and_bad_record_structures(official_rows, mutation):
    if mutation == "duplicate":
        official_rows[1] = official_rows[0]
    elif mutation == "missing":
        official_rows.pop()
    elif mutation == "extra":
        official_rows.append(official_rows[0])
    else:
        official_rows[1] = None if mutation == "null" else []
    with pytest.raises(ValueError):
        analyze_auctions(raw_response(official_rows))


@pytest.mark.parametrize("raw", [b"{}", b"[]", b"{", b"\xff", b'{"data":null}',
                                  b'{"data":[],"data":[]}', b'{"data":NaN}'])
def test_malformed_and_duplicate_key_json_fails(raw):
    with pytest.raises(ValueError):
        analyze_auctions(raw)


def test_response_pagination_and_declared_count_must_be_complete(official_rows):
    good_meta = {"count": 3, "total-count": 3, "total-pages": 1}
    assert analyze_auctions(raw_response(official_rows, meta=good_meta, links={"next": None}))["passed"]
    for extra in [
        {"meta": {**good_meta, "count": 2}}, {"meta": {**good_meta, "total-pages": 2}},
        {"meta": None}, {"links": {"next": "next-page"}}, {"links": []},
    ]:
        with pytest.raises(ValueError):
            analyze_auctions(raw_response(official_rows, **extra))


def test_half_up_not_even_rounding():
    from bank_risk.auctions import _rounded
    assert _rounded(Decimal("1.234565"), 5) == Decimal("1.23457")
    assert _rounded(Decimal("1.2345665"), 6) == Decimal("1.234567")


class Response(io.BytesIO):
    status = 200


def mock_response(monkeypatch, raw, status=200):
    def urlopen(request, timeout):
        assert request.full_url == AUCTIONS_URL
        assert request.get_method() == "GET"
        assert timeout == 30
        response = Response(raw)
        response.status = status
        return response
    monkeypatch.setattr("bank_risk.auctions.urllib.request.urlopen", urlopen)


def test_fetch_replaces_only_canonical_raw_after_validation(official_rows, tmp_path, monkeypatch):
    path = tmp_path / "treasury_auctions.json"
    path.write_bytes(b"old")
    raw = raw_response(official_rows)
    mock_response(monkeypatch, raw)
    metadata = fetch_auctions(path)
    assert metadata == {"path": str(path), "source_url": AUCTIONS_URL,
                        "sha256": hashlib.sha256(raw).hexdigest(), "records": 3, "passed": True}
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("failure", ["network", "http", "invalid", "mismatch", "replace"])
def test_fetch_failure_preserves_existing_source_and_leaves_no_copies(
    official_rows, tmp_path, monkeypatch, failure,
):
    path = tmp_path / "treasury_auctions.json"
    path.write_bytes(b"old")
    if failure == "mismatch":
        official_rows[0]["price_per100"] = "99.836687"
    raw = b"not-json" if failure == "invalid" else raw_response(official_rows)
    mock_response(monkeypatch, raw, status=503 if failure == "http" else 200)
    expected = ValueError
    if failure in {"network", "replace"}:
        def fail(*args, **kwargs):
            raise OSError("injected failure")
        monkeypatch.setattr("bank_risk.auctions." + (
            "urllib.request.urlopen" if failure == "network" else "os.replace"
        ), fail)
        expected = OSError
    with pytest.raises(expected):
        fetch_auctions(path)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
