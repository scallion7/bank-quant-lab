"""Canonical input retention, legacy replay and contract-import accounting."""

import copy
import csv
import hashlib
import io
import json

import pytest
from test_alm_market import _body, _bundle, _config, _put_body, _raw

from bank_risk.alm_inputs import (
    FIXING_ENDPOINT,
    InputStore,
    bind_input,
    compare_alm_results,
    import_contracts,
    read_bound_input,
)
from bank_risk.jobs import execute_task


def contract_csv(*, defect=None):
    fields = ["name", "side", "notional", "start_date", "maturity_date", "payment_months",
              "principal_profile", "rate_type", "fixed_rate", "historical_fixings", "end_of_month"]
    rows = [dict(zip(fields, ["loan", "asset", "1000", "2026-11-16", "2027-11-16", "12",
                              "bullet", "fixed", ".05", "", "false"], strict=True)),
            dict(zip(fields, ["deposit", "liability", "800", "2026-11-16", "2027-11-16", "12",
                              "bullet", "fixed", ".02", "", "false"], strict=True))]
    if defect == "negative":
        rows[0]["notional"] = "-1"
    elif defect == "duplicate":
        rows[1]["name"] = "loan"
    elif defect == "missing":
        rows[0]["maturity_date"] = ""
    elif defect == "nan":
        rows[0]["fixed_rate"] = "nan"
    elif defect == "boolean":
        rows[0]["end_of_month"] = "yes"
    elif defect == "fixings":
        rows[0]["historical_fixings"] = "bad JSON"
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def import_book():
    return {"book_name": "CSV imported synthetic book", "currency": "CNY", "as_of": "2026-11-16",
            "curve": {"source": "synthetic", "description": "flat independent test curve",
                      "tenors": [1 / 365, 10.], "rates": [.02, .02]}, "contracts": []}


def test_same_observations_with_new_fetch_metadata_are_stored_once(tmp_path):
    store = InputStore(tmp_path / "inputs.sqlite")
    bundle = _bundle()
    raw = _raw(bundle)
    original = store.put(raw, "cfets")
    assert store.put(raw, "cfets") == original
    for kind in ("fr007", "lpr"):
        bundle[kind][0]["responses"][0]["fetched_at"] = "2026-11-18T01:00:00+00:00"
    different_bytes = _raw(bundle)
    assert different_bytes != raw
    assert store.put(different_bytes, "cfets") == original
    assert store.read() == raw
    assert len(store.inventory()) == 1


def test_changed_observation_updates_head_without_breaking_old_binding(tmp_path):
    path = tmp_path / "inputs.sqlite"
    store = InputStore(path)
    old_raw = _raw(_bundle())
    old = store.put(old_raw, "cfets")
    bundle = _bundle()
    body = _body(bundle, "fr007")
    body["records"][-1]["configPrice"][0] = "2.10"
    _put_body(bundle, "fr007", body)
    new_raw = _raw(bundle)
    new = store.put(new_raw, "cfets")
    assert new["sha256"] != old["sha256"]
    assert bind_input(path) == new
    assert bind_input(path, identity=old["sha256"]) == old
    assert read_bound_input(old) == old_raw
    assert read_bound_input(new) == new_raw
    rows = store.inventory()
    assert len(rows) == 2
    assert sum(row["current"] for row in rows) == 1


def test_fixing_fetch_metadata_deduplicates_but_a_rate_revision_is_retained(tmp_path):
    store = InputStore(tmp_path / "inputs.sqlite")

    def raw(timestamp, rate):
        body = {"head": {"rep_code": "200"},
                "data": {"startDateCN": "2026-11-16", "endDateCN": "2026-11-16"}, "records": [
                    {"lfiProducDate": "2026-11-16", "frValueMap": {"date": "2026-11-16", "FR007": rate}}]}
        return json.dumps({"url": FIXING_ENDPOINT + "?lang=CN&startDate=2026-11-16&endDate=2026-11-16",
                           "fetched_at": timestamp, "response_text": json.dumps(body)}).encode()

    original_raw = raw("2026-11-17T01:00:00+00:00", "1.42")
    original = store.put(original_raw, "fr007_fixings")
    assert store.put(raw("2026-11-18T01:00:00+00:00", "1.42"), "fr007_fixings") == original
    revised = store.put(raw("2026-11-18T02:00:00+00:00", "1.43"), "fr007_fixings")
    assert revised != original
    assert read_bound_input(original, kind="fr007_fixings") == original_raw
    assert len(store.inventory()) == 2


def test_migration_deletes_legacy_file_but_recalculates_legacy_job_payload(tmp_path):
    legacy = tmp_path / "cny_market.json"
    raw = _raw(_bundle())
    legacy.write_bytes(raw)
    binding = bind_input(legacy)
    payload = {"config": _config(), "market_input": binding}
    before = execute_task("alm", payload)
    store = InputStore(tmp_path / "inputs.sqlite")
    migrated = store.migrate_market(legacy)
    assert not legacy.exists()
    assert migrated["sha256"] == binding["sha256"]
    assert read_bound_input(binding) == raw
    assert execute_task("alm", payload) == before
    assert [path.name for path in tmp_path.iterdir()] == ["inputs.sqlite"]


def test_bad_or_missing_identity_is_rejected_and_failed_migration_keeps_source(tmp_path):
    path = tmp_path / "inputs.sqlite"
    store = InputStore(path)
    binding = store.put(_raw(_bundle()), "cfets")
    with pytest.raises(ValueError, match="not found"):
        read_bound_input({**binding, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="not found"):
        store.read(binding["sha256"], kind="behavior_csv")
    with store.connect() as conn:
        conn.execute("UPDATE raw_inputs SET body=? WHERE sha256=?", (b"corrupted", binding["sha256"]))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        read_bound_input(binding)
    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(b"not JSON")
    with pytest.raises(ValueError):
        store.migrate_market(invalid)
    assert invalid.read_bytes() == b"not JSON"
    missing = tmp_path / "missing" / "inputs.sqlite"
    with pytest.raises(FileNotFoundError, match="No such file"):
        bind_input(missing)
    assert not missing.exists()


def test_import_reconciles_original_principal_and_preserves_configuration():
    base, raw = import_book(), contract_csv()
    before = copy.deepcopy(base)
    book, evidence = import_contracts(base, raw, {"asset": 1000, "liability": 800})
    assert base == before
    assert len(book["contracts"]) == 2
    assert all(row["calendar"] == "CN_IB" for row in book["contracts"])
    assert evidence["row_count"] == 2
    assert evidence["original_principal"] == {"asset": 1000, "liability": 800}
    assert evidence["csv_sha256"] == hashlib.sha256(raw).hexdigest()
    assert "excludes NMD" in evidence["basis"]
    with pytest.raises(ValueError, match="control mismatch"):
        import_contracts(base, raw, {"asset": 999, "liability": 800})


@pytest.mark.parametrize("defect", ["negative", "duplicate", "missing", "nan", "boolean", "fixings"])
def test_invalid_import_reports_the_data_row(defect):
    line = 3 if defect == "duplicate" else 2
    with pytest.raises(ValueError, match=f"CSV line {line}:"):
        import_contracts(import_book(), contract_csv(defect=defect), {"asset": 1000, "liability": 800})


def test_import_rejects_duplicate_columns_extra_fields_and_empty_data():
    raw = contract_csv()
    header, rest = raw.split(b"\n", 1)
    variants = [header + b",name\n" + rest, header + b"\n", raw.replace(b"loan,asset", b"loan,extra,asset")]
    for invalid in variants:
        with pytest.raises(ValueError):
            import_contracts(import_book(), invalid, {"asset": 1000, "liability": 800})


@pytest.mark.parametrize("difference", ["currency", "as_of", "behavior_mode"])
def test_cross_currency_date_or_behavior_comparison_never_reports_pnl_deltas(difference):
    first = {"book_name": "A", "currency": "CNY", "as_of": "2026-11-16", "behavior_mode": "dynamic",
             "base": {"eve": 100., "nii_12m": 10.}}
    second = copy.deepcopy(first)
    second[difference] = {"currency": "USD", "as_of": "2026-11-17", "behavior_mode": "fixed"}[difference]
    second["base"]["eve"] = 200
    result = compare_alm_results([(1, first), (2, second)])
    assert result["same_date_currency_behavior"] is False
    assert not any("eve_difference_to_first" in row for row in result["rows"])
    assert "not time P&L" in result["interpretation"]
    second[difference] = first[difference]
    matched = compare_alm_results([(1, first), (2, second)])
    assert matched["same_date_currency_behavior"] is True
    assert matched["rows"][1]["eve_difference_to_first"] == 100
