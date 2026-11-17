"""Offline tests for disclosed par conversion, source validation and atomic fetches."""

import hashlib
import io
import math
import urllib.error
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from bank_risk.treasury import (
    PAR_NODES,
    TREASURY_URL,
    build_par_curve,
    fetch_treasury,
    load_treasury_curve,
    treasury_dates,
)

ATOM = "{http://www.w3.org/2005/Atom}"
META = "{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}"
DATA = "{http://schemas.microsoft.com/ado/2007/08/dataservices}"
COLUMNS = [column for column, _ in PAR_NODES]


def sample_xml(rows, columns=None):
    root = ET.Element(f"{ATOM}feed")
    for observation, values in rows:
        entry = ET.SubElement(root, f"{ATOM}entry")
        content = ET.SubElement(entry, f"{ATOM}content")
        properties = ET.SubElement(content, f"{META}properties")
        ET.SubElement(properties, f"{DATA}NEW_DATE").text = observation
        for column, value in zip(columns or COLUMNS, values):
            field = ET.SubElement(properties, f"{DATA}{column}")
            if value is None:
                field.set(f"{META}null", "true")
            else:
                field.text = str(value)
        ET.SubElement(properties, f"{DATA}BC_20YEAR").text = "NA"
        ET.SubElement(properties, f"{DATA}BC_1_5MONTH").text = "999"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def write_sample(tmp_path, rows, columns=None):
    path = tmp_path / "treasury_par.xml"
    path.write_bytes(sample_xml(rows, columns))
    return path


def quotes_from_known_zeros(zeros):
    """Independent analytic pricing of a prescribed piecewise-linear zero curve."""
    tenors = [tenor for _, tenor in PAR_NODES]
    quotes = {}
    for (column, tenor), zero in zip(PAR_NODES, zeros):
        if tenor <= 0.5:
            quote = 2 * math.expm1(zero / 2)
        else:
            times = np.arange(0.5, tenor + 0.5, 0.5)
            discounts = [math.exp(-float(np.interp(t, tenors, zeros)) * t) for t in times]
            quote = 2 * (1 - discounts[-1]) / math.fsum(discounts)
        quotes[column] = quote
    return quotes


@pytest.mark.parametrize("coupon", [0, 0.04, 0.15])
def test_flat_par_curve_has_analytic_constant_continuous_zero(coupon):
    curve, diagnostics = build_par_curve(dict.fromkeys(COLUMNS, coupon))
    expected_zero = 2 * math.log1p(coupon / 2)
    assert curve.tenors == (1 / 365, *(tenor for _, tenor in PAR_NODES))
    assert curve.rates == pytest.approx([expected_zero] * 12, abs=5e-14)
    assert curve.discount(curve.tenors) == pytest.approx(
        [(1 + coupon / 2) ** (-2 * t) for t in curve.tenors], abs=1e-13
    )
    assert diagnostics["max_quote_error_bps"] <= 1e-6
    assert diagnostics["max_model_price_error"] <= 1e-10
    assert diagnostics["forward_rates"]["min"] == pytest.approx(expected_zero, abs=1e-13)
    assert diagnostics["forward_rates"]["max"] == pytest.approx(expected_zero, abs=1e-13)


def test_nonflat_curve_recovers_independently_constructed_zero_nodes_and_par_prices():
    zeros = [0.05, 0.049, 0.046, 0.044, 0.042, 0.039, 0.036, 0.037, 0.04, 0.043, 0.046]
    quotes = quotes_from_known_zeros(zeros)
    curve, diagnostics = build_par_curve(quotes)
    assert curve.rates == pytest.approx([zeros[0], *zeros], abs=1e-13)
    for node, (column, tenor) in zip(diagnostics["nodes"], PAR_NODES):
        assert node["source_column"] == column
        assert node["tenor"] == tenor
        assert node["par_rate_percent"] == pytest.approx(quotes[column] * 100)
        assert node["model_implied_quote_percent"] == pytest.approx(quotes[column] * 100, abs=1e-10)
        assert abs(node["quote_error_bps"]) <= 1e-6
        assert node["discount_factor"] == pytest.approx(math.exp(-node["zero_rate_decimal"] * tenor))
        if tenor >= 1:
            times = np.arange(0.5, tenor + 0.5, 0.5)
            discounts = curve.discount(times)
            price = quotes[column] / 2 * math.fsum(discounts) + discounts[-1]
            assert price == pytest.approx(1, abs=1e-10)
            assert node["model_price_error"] == pytest.approx(price - 1, abs=1e-15)
        else:
            assert node["model_price_error"] is None


def test_short_end_is_an_explicit_constant_zero_assumption_and_not_observed():
    quotes = dict.fromkeys(COLUMNS, 0.04)
    quotes["BC_1MONTH"] = 0.06
    curve, diagnostics = build_par_curve(quotes)
    expected = 2 * math.log1p(0.06 / 2)
    assert curve.discount([1 / 365, 7 / 365, 1 / 12]) == pytest.approx(
        [math.exp(-expected * t) for t in [1 / 365, 7 / 365, 1 / 12]]
    )
    anchor = diagnostics["short_end_anchor"]
    assert anchor["observed_quote"] is False
    assert anchor["derived_from"] == "BC_1MONTH"
    assert anchor["zero_rate_decimal"] == expected
    for time in [0, 0.5 / 365, 10 + 1 / 365]:
        with pytest.raises(ValueError, match="outside"):
            curve.discount(time)


def test_anchor_spread_changes_only_unobserved_node_and_preserves_quote_repricing():
    quotes = {column: 0.035 + index * 0.001 for index, (column, _) in enumerate(PAR_NODES)}
    base, base_diagnostics = build_par_curve(quotes)
    explicit, explicit_diagnostics = build_par_curve(quotes, anchor_spread_bps=0.0)
    assert explicit == base
    assert explicit_diagnostics == base_diagnostics
    for spread in (-25, 25):
        curve, diagnostics = build_par_curve(quotes, anchor_spread_bps=spread)
        assert curve.rates[0] == pytest.approx(base.rates[0] + spread * 1e-4, abs=1e-16)
        assert curve.rates[1:] == base.rates[1:]
        assert diagnostics["nodes"] == base_diagnostics["nodes"]
        assert diagnostics["short_end_anchor"]["zero_rate_decimal"] == curve.rates[0]
        assert diagnostics["short_end_anchor"]["spread_bps"] == spread
        assert diagnostics["short_end_anchor"]["observed_quote"] is False
        t = 5 / 365
        weight = (1 / 12 - t) / (1 / 12 - 1 / 365)
        assert curve.discount(t) == pytest.approx(
            base.discount(t) * math.exp(-weight * spread * 1e-4 * t), rel=1e-13)


def test_negative_anchor_zero_is_allowed_without_negative_par_input():
    curve, diagnostics = build_par_curve(dict.fromkeys(COLUMNS, 0), anchor_spread_bps=-25)
    assert curve.rates[0] == -0.0025
    assert curve.discount(1 / 365) > 1
    assert diagnostics["max_quote_error_bps"] <= 1e-6
    assert diagnostics["max_model_price_error"] <= 1e-10


@pytest.mark.parametrize("spread", [True, "25", None, complex(1, 0), float("inf"), float("nan")])
def test_invalid_anchor_spread_rejected(spread):
    with pytest.raises(ValueError, match="anchor_spread_bps"):
        build_par_curve(dict.fromkeys(COLUMNS, 0.04), anchor_spread_bps=spread)


def test_negative_interval_forwards_are_reported_without_modifying_nodes():
    zeros = [0.06, 0.045, 0.03, 0.02, 0.01, 0.012, 0.015, 0.02, 0.03, 0.032, 0.035]
    curve, diagnostics = build_par_curve(quotes_from_known_zeros(zeros))
    assert curve.rates[1:] == pytest.approx(zeros, abs=1e-13)
    forwards = diagnostics["forward_rates"]
    assert forwards["min"] < 0
    assert forwards["negative_count"] >= 2
    for interval in forwards["intervals"]:
        start, end = interval["start_tenor"], interval["end_tenor"]
        expected = -math.log(float(curve.discount(end) / curve.discount(start))) / (end - start)
        assert interval["average_forward_rate_decimal"] == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.001, None, "NA", True])
def test_invalid_decimal_par_inputs_rejected(bad):
    quotes = dict.fromkeys(COLUMNS, 0.04)
    quotes["BC_3YEAR"] = bad
    with pytest.raises(ValueError, match="BC_3YEAR"):
        build_par_curve(quotes)


def test_input_mapping_rejects_missing_extra_columns_and_non_mapping():
    for quotes in [dict.fromkeys(COLUMNS[:-1], 0.04), {**dict.fromkeys(COLUMNS, 0.04), "extra": 0.04}, []]:
        with pytest.raises(ValueError, match="eleven"):
            build_par_curve(quotes)


def test_unbracketed_calibration_and_failed_repricing_are_rejected(monkeypatch):
    quotes = dict.fromkeys(COLUMNS, 0.04)
    quotes["BC_1YEAR"] = 100
    with pytest.raises(ValueError, match="Cannot calibrate BC_1YEAR"):
        build_par_curve(quotes)
    monkeypatch.setattr("bank_risk.treasury.brentq", lambda *args, **kwargs: 0.04)
    with pytest.raises(ValueError, match="calibration error"):
        build_par_curve(dict.fromkeys(COLUMNS, 0.04))


def test_load_converts_percent_quotes_and_records_exact_source_and_model(tmp_path):
    path = write_sample(tmp_path, [("2026-11-06T00:00:00", [4] * 11)])
    curve, provenance = load_treasury_curve(str(path), "2026-11-06")
    assert curve.rates == pytest.approx([2 * math.log1p(0.04 / 2)] * 12, abs=5e-14)
    assert provenance["source"] == "treasury_par_bootstrap"
    assert provenance["source_url"] == TREASURY_URL.format(year=2026)
    assert provenance["observation_date"] == "2026-11-06"
    assert provenance["path"] == str(path)
    assert provenance["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["quality"]["columns"] == COLUMNS
    assert provenance["quality"]["missing_data_filled"] is False
    assert [quote["par_rate_percent"] for quote in provenance["raw_quotes"]] == [4] * 11
    assert "not an observed" in provenance["construction"]["short_end_anchor"]
    assert "not official" in provenance["limits"]
    assert "arbitrage-free" in provenance["limits"]


@pytest.mark.parametrize("bad", ["NA", "", None, "nan", "inf", "-0.01", "not-a-number"])
def test_incomplete_or_invalid_quote_day_is_excluded_and_cannot_be_loaded(tmp_path, bad):
    values = [4] * 11
    values[6] = bad
    path = write_sample(tmp_path, [
        ("2026-11-09T00:00:00", [3] * 11), ("2026-11-06T00:00:00", values),
        ("2026-11-05T00:00:00", [4] * 11),
    ])
    assert treasury_dates(path) == ["2026-11-05", "2026-11-09"]
    with pytest.raises(ValueError, match="BC_2YEAR"):
        load_treasury_curve(path, "2026-11-06")
    with pytest.raises(ValueError, match="absent.*no date fallback"):
        load_treasury_curve(path, "2026-11-07")


def test_missing_selected_xml_column_is_not_replaced_by_unused_quote(tmp_path):
    path = write_sample(tmp_path, [("2026-11-06T00:00:00", [4] * 10)], COLUMNS[:-1])
    assert treasury_dates(path) == []
    with pytest.raises(ValueError, match="missing or invalid BC_10YEAR"):
        load_treasury_curve(path, "2026-11-06")


@pytest.mark.parametrize("observation", [
    "2026-1-06T00:00:00", "2026-11-6T00:00:00", "2026-02-29T00:00:00",
    "2026-11-06", "2026-11-06T01:00:00", "2026-11-06T00:00:00Z", None,
])
def test_source_date_must_be_exact_midnight_datetime_and_valid_calendar_date(tmp_path, observation):
    path = write_sample(tmp_path, [(observation, [4] * 11)])
    with pytest.raises(ValueError, match="date|NEW_DATE"):
        treasury_dates(path)


@pytest.mark.parametrize("observation", ["2026-1-06", "20261106", "2026-11-06T00:00:00", None])
def test_requested_date_must_be_strict_iso_date(tmp_path, observation):
    path = write_sample(tmp_path, [("2026-11-06T00:00:00", [4] * 11)])
    with pytest.raises(ValueError, match="date"):
        load_treasury_curve(path, observation)


def test_duplicate_rows_and_columns_are_rejected_for_whole_file(tmp_path):
    path = write_sample(tmp_path, [
        ("2026-11-06T00:00:00", [4] * 11), ("2026-11-06T00:00:00", [None] * 11),
    ])
    with pytest.raises(ValueError, match="duplicate observation date"):
        treasury_dates(path)
    with pytest.raises(ValueError, match="duplicate observation date"):
        load_treasury_curve(path, "2026-11-06")
    path = write_sample(tmp_path, [("2026-11-06T00:00:00", [4] * 12)], [*COLUMNS, "BC_1YEAR"])
    with pytest.raises(ValueError, match="duplicate column"):
        treasury_dates(path)


@pytest.mark.parametrize("raw, expected", [
    (b"<feed>", "Malformed Treasury XML"),
    (b"<feed/>", "namespace-qualified Atom"),
    (f'<feed xmlns="{ATOM[1:-1]}"><entry/></feed>'.encode(), "exactly one properties"),
    (sample_xml([("2026-11-06T00:00:00", [4] * 11)]).replace(
        (DATA[1:-1] + '"').encode(), b'urn:wrong"'),
     "data-services namespace"),
    (f'<feed xmlns="{ATOM[1:-1]}"><entry xmlns="urn:wrong"/></feed>'.encode(),
     "entries must use the Atom namespace"),
])
def test_malformed_and_wrong_namespace_xml_is_rejected(tmp_path, raw, expected):
    path = tmp_path / "treasury_par.xml"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=expected):
        treasury_dates(path)


class Response(io.BytesIO):
    status = 200


def mock_response(monkeypatch, raw, status=200):
    def urlopen(request, *, timeout):
        assert request.full_url == TREASURY_URL.format(year=2026)
        assert request.get_method() == "GET"
        assert request.get_header("User-agent") == (
            "Mozilla/5.0 (compatible; BankQuantLab/0.1; research data client)"
        )
        assert timeout == 30
        response = Response(raw)
        response.status = status
        return response
    monkeypatch.setattr("bank_risk.treasury.urllib.request.urlopen", urlopen)


def test_successful_fetch_atomically_replaces_single_canonical_file(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "treasury_par.xml"
    path.parent.mkdir()
    path.write_bytes(b"previous data")
    raw = sample_xml([
        ("2026-11-09T00:00:00", [None] * 11), ("2026-11-05T00:00:00", [4] * 11),
        ("2026-11-06T00:00:00", [3] * 11),
    ])
    mock_response(monkeypatch, raw)
    result = fetch_treasury(2026, path)
    assert path.read_bytes() == raw
    assert result == {
        "path": str(path), "year": 2026, "source_url": TREASURY_URL.format(year=2026),
        "valid_dates": 2, "latest_observation_date": "2026-11-06",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("raw, expected", [
    (b"<html>unavailable</html>", "namespace-qualified Atom"),
    (sample_xml([]), "no complete finite"),
    (sample_xml([("2026-11-06T00:00:00", [None] * 11)]), "no complete finite"),
    (sample_xml([("2026-11-06T00:00:00", [4] * 11)] * 2), "duplicate observation"),
    (sample_xml([("2026-11-06T00:00:00", [4] * 11), ("2025-11-06T00:00:00", [None] * 11)]),
     "outside requested year"),
])
def test_invalid_download_preserves_old_file_and_cleans_temporary(tmp_path, monkeypatch, raw, expected):
    path = tmp_path / "treasury_par.xml"
    path.write_bytes(b"previous data")
    mock_response(monkeypatch, raw)
    with pytest.raises(ValueError, match=expected):
        fetch_treasury(2026, path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("year", [True, "2026", 2026.0, 1989, 10000, None])
def test_invalid_year_rejected_before_any_files_or_network(tmp_path, monkeypatch, year):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid year must not trigger network")
    monkeypatch.setattr("bank_risk.treasury.urllib.request.urlopen", forbidden)
    with pytest.raises(ValueError, match="year"):
        fetch_treasury(year, tmp_path / "new" / "treasury_par.xml")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["network", "interrupted", "http", "replace"])
def test_download_failures_leave_existing_file_and_no_temporary(tmp_path, monkeypatch, failure):
    path = tmp_path / "treasury_par.xml"
    path.write_bytes(b"previous data")
    raw = sample_xml([("2026-11-06T00:00:00", [4] * 11)])
    mock_response(monkeypatch, raw)
    if failure == "network":
        def offline(*args, **kwargs):
            raise urllib.error.URLError("offline")
        monkeypatch.setattr("bank_risk.treasury.urllib.request.urlopen", offline)
        error = urllib.error.URLError
    elif failure == "interrupted":
        class InterruptedResponse(Response):
            def read(self, size=-1):
                if self.tell():
                    raise TimeoutError("connection interrupted")
                return super().read(10)
        monkeypatch.setattr(
            "bank_risk.treasury.urllib.request.urlopen", lambda *args, **kwargs: InterruptedResponse(raw)
        )
        error = TimeoutError
    elif failure == "http":
        mock_response(monkeypatch, raw, status=503)
        error = ValueError
    else:
        def failed_replace(source, target):
            raise PermissionError("cannot replace")
        monkeypatch.setattr("bank_risk.treasury.os.replace", failed_replace)
        error = PermissionError
    with pytest.raises(error):
        fetch_treasury(2026, path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]
