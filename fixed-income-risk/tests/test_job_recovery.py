"""Real-process failure boundaries against temporary SQLite stores (POSIX).

The synchronization gates select crash points; the processes and SQLite commits
are real. No canonical result database, source data or project reports are used.
"""

import multiprocessing as mp
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

import bank_risk.jobs as jobs
from bank_risk.jobs import JobStore, LeaseLost

CTX = mp.get_context("spawn")
PAYLOAD = {"config": {"case": "recovery"}}


class CommitGateStore(JobStore):
    """Pause after complete's SQL statements but before the actual COMMIT."""

    pause = False

    def __init__(self, path, ready, gate):
        self.ready, self.gate = ready, gate
        super().__init__(path)

    @contextmanager
    def transaction(self):
        with super().transaction() as conn:
            yield conn
            if self.pause:
                self.ready.put("before_commit")
                self.gate.wait(30)


def crash_boundary_worker(path, phase, ready, gate):
    store = CommitGateStore(path, ready, gate)
    claim = store.claim("crash-target", now=100, lease_seconds=10)
    if phase == "before_commit":
        store.pause = True
        store.complete(claim["id"], claim["epoch"], {"unfinished": True}, now=101)
    elif phase == "computing":
        ready.put(phase)
        # Keep calculating, rather than merely submitting a queued work item.
        value = 0
        while not gate.is_set():
            value = (value * 17 + 3) % 1000003
    else:
        ready.put(phase)
        gate.wait(30)


def late_worker(path, ready, release, outcome):
    store = JobStore(path)
    claim = store.claim("late-process", now=1, lease_seconds=2)
    ready.put(claim["epoch"])
    release.wait(20)
    try:
        store.complete(claim["id"], claim["epoch"], {"writer": "obsolete"}, now=5)
    except LeaseLost:
        outcome.put("fenced")
    else:
        outcome.put("incorrectly_committed")


def independent_writer(path, task, index, barrier, out):
    store = JobStore(path)
    job = store.submit(task, {"config": {"independent_input": index}}, now=100)
    claim = store.claim(f"writer-{index}", job_id=job["id"], now=101, lease_seconds=60)
    barrier.wait(20)
    store.complete(job["id"], claim["epoch"], {"task": task, "input": index}, now=102)
    out.put((job["id"], task, index))


def blocked_completion_worker(path, job_id, ready, start, outcome):
    store = JobStore(path)
    ready.put("initialized")
    start.wait(10)
    ready.put("attempting_completion")
    try:
        store.complete(job_id, 1, {"must_not_publish_after_expiry": True})
    except LeaseLost:
        outcome.put("fenced")
    else:
        outcome.put("incorrectly_committed")


def sleeping_descendant(pid_path):
    Path(pid_path).write_text(str(os.getpid()))
    while True:
        time.sleep(0.05)


def injected_calculation(task, payload):
    """Exercise the production child/lease supervisor around controlled work."""
    config = payload["config"]
    if "pid_path" in config:
        Path(config["pid_path"]).write_text(str(os.getpid()))
    mode = config["mode"]
    if mode == "nonfinite":
        return {"value": float("nan")}
    if mode == "nonjson":
        return {"value": {1, 2}}
    if mode == "crash":
        os._exit(23)
    if mode == "code_change":
        Path(config["marker"]).write_text("changed during calculation")
        return {"computed": True}
    if mode == "slow":
        time.sleep(config["delay"])
        return {"computed": True}
    if config.get("ignore_sigterm"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if "descendant_pid_path" in config:
        child = CTX.Process(target=sleeping_descendant, args=(config["descendant_pid_path"],))
        child.start()
        if mode == "crash_tree":
            wait_until(lambda: Path(config["descendant_pid_path"]).exists())
            os._exit(23)
    while True:
        time.sleep(0.05)


def injected_child(send, task, payload, *supervisor_args):
    # A spawned process imports a fresh jobs module. Delegating to its original
    # _child preserves the production parent-death and process-group handling.
    jobs.execute_task = injected_calculation
    jobs._child(send, task, payload, *supervisor_args)


def run_worker_host(path, job_id):
    jobs._child = injected_child
    jobs.run_one(JobStore(path), job_id=job_id, lease_seconds=0.6, timeout_seconds=20)


def wait_until(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    pytest.fail("process synchronization condition did not occur before timeout")


def live_pid(pid):
    try:
        # A killed orphan can remain a zombie until the container's init reaps
        # it; it has stopped computing and is not an escaped live worker.
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"}
    except FileNotFoundError:
        return False


def stop(process):
    if process.is_alive():
        process.kill()
    process.join(5)


@pytest.mark.parametrize("phase", ["after_claim", "computing", "before_commit"])
def test_kill_at_each_boundary_recovers_without_partial_results(tmp_path, phase):
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    job = store.submit("alm", PAYLOAD, now=99)
    ready, gate = CTX.Queue(), CTX.Event()
    process = CTX.Process(target=crash_boundary_worker, args=(path, phase, ready, gate))
    process.start()
    try:
        assert ready.get(timeout=10) == phase
        assert store.get(job["id"])["status"] == "running"
        assert store.health()["result_count"] == 0
        assert store.head("alm") is None
        with pytest.raises(ValueError, match="no successful result"):
            store.read_result(job["id"])
        process.kill()
        process.join(5)
        assert process.exitcode == -signal.SIGKILL
        assert store.recover_expired(now=110) == 1
        assert store.claim("too-soon", now=110.5) is None
        replacement = store.claim("replacement", now=111, lease_seconds=10)
        assert replacement["epoch"] == 2
        store.complete(job["id"], replacement["epoch"], {"recovered": True}, now=112)
        assert store.read_result(job["id"]) == {"recovered": True}
        assert store.health()["result_count"] == 1
        assert store.health()["integrity_check"] == "ok"
        assert [attempt["outcome"] for attempt in store.get(job["id"])["attempts"]] == [
            "lease_expired", "succeeded",
        ]
    finally:
        stop(process)
        ready.close()


def test_old_live_process_cannot_publish_after_replacement_succeeds(tmp_path):
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    job = store.submit("alm", PAYLOAD, now=0)
    ready, outcome, release = CTX.Queue(), CTX.Queue(), CTX.Event()
    process = CTX.Process(target=late_worker, args=(path, ready, release, outcome))
    process.start()
    try:
        assert ready.get(timeout=10) == 1
        assert store.recover_expired(now=3) == 1
        current = store.claim("replacement", now=4)
        store.complete(job["id"], current["epoch"], {"writer": "current"}, now=5)
        release.set()
        assert outcome.get(timeout=10) == "fenced"
        process.join(5)
        assert process.exitcode == 0
        assert store.read_result(job["id"]) == {"writer": "current"}
        assert store.health()["result_count"] == 1
    finally:
        stop(process)
        ready.close()
        outcome.close()


def test_distinct_tasks_and_inputs_commit_concurrently_without_lost_results(tmp_path):
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    tasks = ("alm", "lifecycle", "dated_analysis") * 2
    barrier, out = CTX.Barrier(len(tasks)), CTX.Queue()
    processes = [CTX.Process(target=independent_writer, args=(path, task, index, barrier, out))
                 for index, task in enumerate(tasks)]
    for process in processes:
        process.start()
    try:
        completed = [out.get(timeout=20) for _ in processes]
        assert len({job_id for job_id, _, _ in completed}) == len(tasks)
        for job_id, task, index in completed:
            assert store.read_result(job_id) == {"task": task, "input": index}
        for task in set(tasks):
            assert store.head(task) == max(job_id for job_id, name, _ in completed if name == task)
        for process in processes:
            process.join(5)
            assert process.exitcode == 0
        assert store.health()["result_count"] == len(tasks)
        assert store.health()["integrity_check"] == "ok"
    finally:
        for process in processes:
            stop(process)
        out.close()


def test_lease_is_checked_after_waiting_for_sqlite_writer_lock(tmp_path):
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    job = store.submit("alm", PAYLOAD)
    ready, outcome, start = CTX.Queue(), CTX.Queue(), CTX.Event()
    process = CTX.Process(target=blocked_completion_worker,
                          args=(path, job["id"], ready, start, outcome))
    process.start()
    try:
        assert ready.get(timeout=10) == "initialized"
        claim = store.claim("blocked-writer", lease_seconds=0.5)
        with store.connect() as lock:
            lock.execute("BEGIN IMMEDIATE")
            start.set()
            assert ready.get(timeout=10) == "attempting_completion"
            time.sleep(max(0, claim["lease_until"] - time.time()) + 0.15)
            lock.rollback()
        assert outcome.get(timeout=10) == "fenced"
        process.join(5)
        assert process.exitcode == 0
        assert store.health()["result_count"] == 0
        assert store.head("alm") is None
        assert store.recover_expired() == 1
    finally:
        stop(process)
        ready.close()
        outcome.close()


@pytest.mark.parametrize("mode", ["nonfinite", "nonjson"])
def test_unserializable_result_is_permanent_failed_not_running_or_retrying(tmp_path, monkeypatch, mode):
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": mode}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    done = jobs.run_one(store, job_id=job["id"], lease_seconds=1, timeout_seconds=5)
    assert done["status"] == "failed"
    assert done["attempts"][0]["outcome"] == "failed"
    assert store.health()["result_count"] == 0
    assert store.head("alm") is None


def test_heartbeat_keeps_long_calculation_on_its_original_attempt(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": "slow", "delay": 0.9}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    done = jobs.run_one(store, job_id=job["id"], lease_seconds=0.3, timeout_seconds=5)
    assert done["status"] == "succeeded"
    assert done["epoch"] == 1
    assert len(done["attempts"]) == 1
    assert store.read_result(job["id"]) == {"computed": True}


def test_child_crash_without_result_becomes_retryable_and_leaves_no_result(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": "crash"}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    done = jobs.run_one(store, job_id=job["id"], lease_seconds=1, timeout_seconds=5)
    assert done["status"] == "retry_wait"
    assert done["attempts"][0]["outcome"] == "retry_wait"
    assert store.health()["result_count"] == 0


def test_crashed_calculation_does_not_leave_running_descendant(tmp_path, monkeypatch):
    pid_path = tmp_path / "descendant.pid"
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": "crash_tree",
                                         "descendant_pid_path": str(pid_path)}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    descendant = None
    try:
        done = jobs.run_one(store, job_id=job["id"], lease_seconds=1, timeout_seconds=5)
        assert done["status"] == "retry_wait"
        descendant = int(pid_path.read_text())
        wait_until(lambda: not live_pid(descendant), timeout=3)
        assert store.health()["result_count"] == 0
    finally:
        if descendant is not None and live_pid(descendant):
            try:
                os.kill(descendant, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_timeout_force_stops_a_child_ignoring_sigterm(tmp_path, monkeypatch):
    pid_path = tmp_path / "compute.pid"
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": "hang", "ignore_sigterm": True,
                                         "pid_path": str(pid_path)}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    started = time.monotonic()
    # Spawn imports may take >1s under the full suite's multi-process load.
    # Allow startup time so this actually exercises an already-running child.
    done = jobs.run_one(store, job_id=job["id"], lease_seconds=0.6, timeout_seconds=5)
    elapsed = time.monotonic() - started
    assert done["status"] == "retry_wait"
    assert "timeout" in done["error"]
    assert elapsed < 13
    assert pid_path.exists()
    assert not live_pid(int(pid_path.read_text()))
    assert store.health()["result_count"] == 0


@pytest.mark.skipif(not Path("/proc").exists(), reason="Linux parent-death semantics")
@pytest.mark.parametrize("host_signal", [signal.SIGTERM, signal.SIGKILL])
def test_killing_worker_host_stops_computation_and_descendants_then_lease_recovers(
    tmp_path, host_signal,
):
    path = tmp_path / "jobs.sqlite"
    pid_path, descendant_path = tmp_path / "compute.pid", tmp_path / "descendant.pid"
    store = JobStore(path)
    job = store.submit("alm", {"config": {"mode": "hang", "pid_path": str(pid_path),
                                         "descendant_pid_path": str(descendant_path)}})
    host = CTX.Process(target=run_worker_host, args=(path, job["id"]))
    host.start()
    pids = []
    try:
        wait_until(lambda: pid_path.exists() and descendant_path.exists()
                   and pid_path.read_text() and descendant_path.read_text())
        pids = [int(pid_path.read_text()), int(descendant_path.read_text())]
        assert all(live_pid(pid) for pid in pids)
        os.kill(host.pid, host_signal)
        host.join(5)
        assert not host.is_alive()
        wait_until(lambda: all(not live_pid(pid) for pid in pids), timeout=4)
        expired_at = max(time.time(), store.get(job["id"])["lease_until"]) + 0.1
        assert store.recover_expired(now=expired_at) == 1
        retry = store.claim("replacement", now=expired_at + 1, lease_seconds=10)
        assert retry["epoch"] == 2
        store.complete(job["id"], retry["epoch"], {"recovered": True}, now=expired_at + 2)
        assert store.read_result(job["id"]) == {"recovered": True}
        assert store.health()["result_count"] == 1
    finally:
        stop(host)
        for pid in pids:
            if live_pid(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_code_identity_change_during_computation_cannot_publish(tmp_path, monkeypatch):
    marker = tmp_path / "changed-code.marker"
    real_identity = jobs.code_identity()
    monkeypatch.setattr(jobs, "code_identity", lambda: "changed-code" if marker.exists() else real_identity)
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.submit("alm", {"config": {"mode": "code_change", "marker": str(marker)}})
    monkeypatch.setattr(jobs, "_child", injected_child)
    done = jobs.run_one(store, job_id=job["id"], lease_seconds=1, timeout_seconds=5)
    assert marker.exists()
    assert done["status"] == "failed"
    assert "identity" in done["error"]
    assert store.health()["result_count"] == 0
