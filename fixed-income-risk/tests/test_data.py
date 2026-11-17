"""Offline checks for zero-curve semantics, explicit dates and atomic downloads."""

import csv
import hashlib
import io
import urllib.error

import pytest

from bank_risk.data import GSW_URL, fetch_gsw, gsw_dates, load_gsw

ZERO_COLUMNS = [f"SVENY{year:02d}" for year in range(1, 11)]


def sample_csv(rows, columns=None):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Staff research data, may be revised"])
    writer.writerow([])
    writer.writerow(["Series", "Compounding Convention", "Mnemonic(s)"])
    writer.writerow(["Zero-coupon yield", "Continuously Compounded", "SVENYXX"])
    writer.writerow(["Date", *(columns or ZERO_COLUMNS), "SVENPY01", "SVENY30"])
    for observation, values in rows:
        writer.writerow([observation, *values, "99.9", "NA"])
    return output.getvalue().encode("utf-8-sig")


def write_sample(tmp_path, rows, columns=None):
    path = tmp_path / "gsw.csv"
    path.write_bytes(sample_csv(rows, columns))
    return path


def test_load_reads_zero_yields_and_percent_units_after_preamble(tmp_path):
    values = ["-0.25", "0", "1", "2", "3", "4", "5", "6", "7", "8"]
    path = write_sample(tmp_path, [("2025-01-03", values)])
    curve, provenance = load_gsw(str(path), "2025-01-03")
    assert curve.tenors == tuple(range(1, 11))
    assert curve.rates == pytest.approx([-0.0025, 0, 0.01, 0.02, 0.03,
                                         0.04, 0.05, 0.06, 0.07, 0.08])
    assert provenance["source"] == "gsw"
    assert provenance["source_url"] == GSW_URL
    assert provenance["observation_date"] == "2025-01-03"
    assert provenance["path"] == str(path)
    assert provenance["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["quality"]["missing_data_filled"] is False
    assert "fitted" in provenance["caveat"] and "revision" in provenance["caveat"]


@pytest.mark.parametrize("bad", ["NA", "", "NaN", "inf", "-inf", "not-a-yield"])
def test_selected_missing_or_nonfinite_zero_node_is_rejected_without_fallback(tmp_path, bad):
    values = ["4"] * 10
    values[4] = bad
    path = write_sample(tmp_path, [("2025-01-02", ["4"] * 10), ("2025-01-03", values)])
    with pytest.raises(ValueError, match="SVENY05"):
        load_gsw(path, "2025-01-03")
    assert gsw_dates(path) == ["2025-01-02"]


def test_date_listing_is_sorted_and_does_not_require_longer_tenors(tmp_path):
    path = write_sample(tmp_path, [
        ("2025-01-06", ["3"] * 10),
        ("2025-01-02", ["4"] * 10),
        ("2025-01-03", ["NA"] * 10),
    ])
    assert gsw_dates(path) == ["2025-01-02", "2025-01-06"]
    with pytest.raises(ValueError, match="absent"):
        load_gsw(path, "2025-01-04")


@pytest.mark.parametrize("observation", [
    "20250103", "2025-1-03", "2025-01-3", "2025-02-29", "2025-13-01",
    "2025-01-03T00:00:00", " 2025-01-03", "2025-01-03 ", None,
])
def test_requested_date_requires_strict_calendar_date(tmp_path, observation):
    path = write_sample(tmp_path, [("2025-01-03", ["4"] * 10)])
    with pytest.raises(ValueError, match="date"):
        load_gsw(path, observation)


def test_duplicate_dates_are_rejected_even_when_only_one_row_has_complete_nodes(tmp_path):
    path = write_sample(tmp_path, [
        ("2025-01-03", ["4"] * 10), ("2025-01-03", ["NA"] * 10),
    ])
    with pytest.raises(ValueError, match="duplicate observation date"):
        load_gsw(path, "2025-01-03")
    with pytest.raises(ValueError, match="duplicate observation date"):
        gsw_dates(path)


def test_par_column_cannot_substitute_for_missing_zero_column(tmp_path):
    path = write_sample(tmp_path, [("2025-01-03", ["4"] * 9)], ZERO_COLUMNS[:-1])
    with pytest.raises(ValueError, match="missing zero-yield columns: SVENY10"):
        load_gsw(path, "2025-01-03")


def test_duplicate_columns_and_invalid_file_dates_are_rejected(tmp_path):
    path = write_sample(tmp_path, [("2025-01-03", ["4"] * 11)], [*ZERO_COLUMNS, "SVENY01"])
    with pytest.raises(ValueError, match="duplicate column"):
        gsw_dates(path)
    path = write_sample(tmp_path, [("2025-02-30", ["4"] * 10)])
    with pytest.raises(ValueError, match="invalid observation date"):
        gsw_dates(path)


class Response(io.BytesIO):
    status = 200


def mock_response(monkeypatch, raw):
    def urlopen(request, *, timeout):
        assert request.full_url == GSW_URL
        assert request.get_method() == "GET"
        assert request.get_header("User-agent") == (
            "Mozilla/5.0 (compatible; BankQuantLab/0.1; research data client)"
        )
        assert timeout == 30
        return Response(raw)
    monkeypatch.setattr("bank_risk.data.urllib.request.urlopen", urlopen)


def test_successful_fetch_replaces_canonical_file_and_leaves_no_extra_file(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "gsw.csv"
    path.parent.mkdir()
    path.write_bytes(b"old canonical data")
    raw = sample_csv([
        ("2025-01-03", ["4"] * 10), ("2025-01-06", ["NA"] * 10),
        ("2025-01-02", ["3"] * 10),
    ])
    mock_response(monkeypatch, raw)
    result = fetch_gsw(path)
    assert path.read_bytes() == raw
    assert result == {
        "path": str(path), "valid_dates": 2, "latest_observation_date": "2025-01-03",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("raw,expected", [
    (b"<html>service unavailable</html>", "no Date header"),
    (sample_csv([("2025-01-03", ["NA"] * 10)]), "no complete finite"),
    (sample_csv([("2025-01-03", ["4"] * 10)] * 2), "duplicate observation date"),
])
def test_invalid_download_preserves_old_file_and_cleans_temporary(tmp_path, monkeypatch, raw, expected):
    path = tmp_path / "gsw.csv"
    path.write_bytes(b"previous data")
    mock_response(monkeypatch, raw)
    with pytest.raises(ValueError, match=expected):
        fetch_gsw(path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]


def test_network_failure_preserves_old_file(tmp_path, monkeypatch):
    path = tmp_path / "gsw.csv"
    path.write_bytes(b"previous data")

    def fail(url, *, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("bank_risk.data.urllib.request.urlopen", fail)
    with pytest.raises(urllib.error.URLError):
        fetch_gsw(path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]


def test_interrupted_transfer_preserves_old_file_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "gsw.csv"
    path.write_bytes(b"previous data")

    class InterruptedResponse(Response):
        def read(self, size=-1):
            if self.tell():
                raise TimeoutError("connection interrupted")
            return super().read(10)

    monkeypatch.setattr(
        "bank_risk.data.urllib.request.urlopen", lambda *args, **kwargs: InterruptedResponse(b"x" * 20)
    )
    with pytest.raises(TimeoutError):
        fetch_gsw(path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]


def test_failed_replace_preserves_old_file_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "gsw.csv"
    path.write_bytes(b"previous data")
    mock_response(monkeypatch, sample_csv([("2025-01-03", ["4"] * 10)]))

    def fail_replace(source, target):
        raise PermissionError("cannot replace")

    monkeypatch.setattr("bank_risk.data.os.replace", fail_replace)
    with pytest.raises(PermissionError):
        fetch_gsw(path)
    assert path.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [path]
