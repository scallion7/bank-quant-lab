"""Durability, fencing and multi-process contention, with real SQLite files."""

import json
import multiprocessing as mp
from pathlib import Path

import pytest

from bank_risk.jobs import JobStore, LeaseLost, execute_task, run_one

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = {"config": {"label": "independent test input"}}


def submit_process(path, output):
    output.put(JobStore(path).submit("alm", PAYLOAD)["id"])


def claim_process(path, output):
    job = JobStore(path).claim("competing-process", now=100, lease_seconds=10)
    output.put(None if job is None else job["id"])


def write_process(path, name):
    from bank_risk.pipeline import write_section

    write_section(name, {"value": name}, path)


def test_spine_runs_existing_dated_calculation_to_one_durable_result(tmp_path):
    store = JobStore(tmp_path / "results.sqlite")
    config = json.loads((ROOT / "configs/dated_bonds.json").read_text())
    job = store.submit("dated_analysis", {"config": config})
    done = run_one(store, job_id=job["id"])
    assert done["status"] == "succeeded", done
    assert store.read_result(job["id"])["totals"]["dirty_value"] > 0
    assert store.head("dated_analysis") == job["id"]
    assert store.health()["integrity_check"] == "ok"
    assert store.submit("dated_analysis", {"config": config})["id"] == job["id"]


def test_idempotent_submission_concurrent_processes(tmp_path):
    path = tmp_path / "results.sqlite"
    JobStore(path)
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    processes = [ctx.Process(target=submit_process, args=(path, out)) for _ in range(4)]
    for process in processes:
        process.start()
    ids = [out.get(timeout=20) for _ in processes]
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    assert len(set(ids)) == 1
    assert len(JobStore(path).list_jobs()) == 1


def test_only_one_process_claims_each_lease(tmp_path):
    path = tmp_path / "results.sqlite"
    job = JobStore(path).submit("alm", PAYLOAD, now=90)
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    processes = [ctx.Process(target=claim_process, args=(path, out)) for _ in range(4)]
    for process in processes:
        process.start()
    ids = [out.get(timeout=20) for _ in processes]
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    assert ids.count(job["id"]) == 1
    assert ids.count(None) == 3


def test_expired_lease_recovery_and_late_commit_are_fenced(tmp_path):
    store = JobStore(tmp_path / "results.sqlite")
    job = store.submit("alm", PAYLOAD, now=0)
    first = store.claim("dead-worker", now=1, lease_seconds=2)
    assert store.recover_expired(now=3) == 1
    assert store.claim("early", now=3.5) is None
    second = store.claim("replacement", now=4, lease_seconds=10)
    assert second["epoch"] == 2
    for operation in (
        lambda: store.complete(job["id"], first["epoch"], {"wrong": True}, now=5),
        lambda: store.heartbeat(job["id"], first["epoch"], now=5),
        lambda: store.fail(job["id"], first["epoch"], "late error", now=5),
    ):
        with pytest.raises(LeaseLost):
            operation()
    store.complete(job["id"], second["epoch"], {"correct": True}, now=5)
    assert store.read_result(job["id"]) == {"correct": True}
    assert [r["outcome"] for r in store.get(job["id"])["attempts"]] == ["lease_expired", "succeeded"]


def test_out_of_order_completion_and_failed_new_job_preserve_head(tmp_path):
    store = JobStore(tmp_path / "results.sqlite")
    a = store.submit("alm", PAYLOAD, now=0)
    b = store.submit("alm", PAYLOAD, run_tag="different run", now=0)
    ca = store.claim("a", job_id=a["id"], now=1)
    cb = store.claim("b", job_id=b["id"], now=1)
    store.complete(b["id"], cb["epoch"], {"value": 2}, now=2)
    store.complete(a["id"], ca["epoch"], {"value": 1}, now=3)
    assert store.head("alm") == b["id"]
    c = store.submit("alm", PAYLOAD, run_tag="failed run", now=4)
    cc = store.claim("c", now=5)
    store.fail(c["id"], cc["epoch"], "invalid input", now=6)
    assert store.head("alm") == b["id"]
    assert store.get(c["id"])["status"] == "failed"


def test_retries_bounded_dedup_results_and_atomic_failed_serialization(tmp_path):
    store = JobStore(tmp_path / "results.sqlite")
    job = store.submit("alm", PAYLOAD, max_attempts=2, now=0)
    c = store.claim("a", now=1)
    store.fail(job["id"], c["epoch"], "temporary IO", retryable=True, now=2)
    c = store.claim("a", now=3)
    store.fail(job["id"], c["epoch"], "temporary IO", retryable=True, now=4)
    assert store.get(job["id"])["status"] == "failed"
    for tag in ("first", "second"):
        job = store.submit("alm", PAYLOAD, run_tag=tag, now=5)
        c = store.claim("a", now=6)
        with pytest.raises(ValueError):
            store.complete(job["id"], c["epoch"], {"value": float("nan")}, now=7)
        store.complete(job["id"], c["epoch"], {"same": "result"}, now=7)
    assert store.health()["result_count"] == 1


def test_unknown_task_key_conflict_changed_source_and_code_rejected(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "results.sqlite")
    with pytest.raises(ValueError):
        store.submit("shell", {"command": "anything"})
    store.submit("alm", PAYLOAD, idempotency_key="user key")
    with pytest.raises(ValueError, match="different"):
        store.submit("alm", {"config": {}}, idempotency_key="user key")
    data = tmp_path / "raw.json"
    data.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        execute_task("auctions", {"data_path": str(data), "sha256": "0" * 64})
    monkeypatch.setattr("bank_risk.jobs.code_identity", lambda: "different-code")
    done = run_one(store)
    assert done["status"] == "failed"
    assert "identity changed" in done["error"]


def test_json_report_parallel_sections_and_unknown_section_survive(tmp_path):
    from bank_risk.pipeline import write_report

    path = tmp_path / "analysis.json"
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=write_process, args=(path, f"independent_{i}")) for i in range(6)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    write_report({"snapshot": True}, path)
    result = json.loads(path.read_text())
    assert all(result[f"independent_{i}"] == {"value": f"independent_{i}"} for i in range(6))
    assert list(tmp_path.iterdir()) == [path]
