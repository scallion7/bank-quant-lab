"""Single-host durable research jobs. Results live here, never in a second report.

SQLite transactions fence leases; computation happens in a spawned process. A
crash may repeat computation, but only the current unexpired lease can commit.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import signal
import sqlite3
import time
import uuid
from contextlib import contextmanager
from importlib.metadata import distributions
from pathlib import Path

from . import __version__

TASKS = ("auctions", "lifecycle", "alm", "dated_benchmark", "dated_analysis",
         "alm_quote_risk", "alm_attribution", "alm_deposit_controls", "alm_income_limit", "alm_rollforward",
         "alm_rolling_validation", "alm_study", "alm_behavior_validation", "alm_fr007", "alm_benchmark", "alm_import",
         "credit_audit", "credit_train", "credit_score", "credit_monitor", "credit_temporal",
         "credit_evaluate", "credit_stability", "credit_benchmark")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def code_identity() -> str:
    """Content identity works for clean archives and uncommitted local development."""
    package = Path(__file__).resolve().parent
    parts = [__version__, sorted((d.metadata["Name"], d.version) for d in distributions())]
    for path in sorted(package.rglob("*.py")):
        parts += [path.relative_to(package).as_posix(), digest(path.read_bytes())]
    lock = package.parents[1] / "uv.lock"
    if lock.exists():
        parts += ["uv.lock", digest(lock.read_bytes())]
    # The runtime SQLite version is operational evidence, not a financial input.
    return digest(canonical(parts))


def validate_payload(task: str, payload: dict) -> None:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    if task.startswith("alm_"):
        from .alm_commands import validate_payload as validate_alm_payload

        validate_alm_payload(task, payload)
        canonical(payload)
        return
    if task.startswith("credit_"):
        from .credit.commands import validate_payload as validate_credit_payload

        validate_credit_payload(task, payload)
        canonical(payload)
        return
    expected = {"data_path", "sha256"} if task == "auctions" else {"config"}
    has_market = task == "alm" and isinstance(payload.get("config"), dict) and "market_data" in payload["config"]
    if has_market:
        expected.add("market_input")
    if set(payload) != expected:
        raise ValueError(f"{task} payload requires exactly {sorted(expected)}")
    if task == "auctions":
        if (not isinstance(payload["data_path"], str) or not payload["data_path"]
                or not isinstance(payload["sha256"], str)
                or len(payload["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in payload["sha256"])):
            raise ValueError("auction task requires a path and SHA256")
    elif not isinstance(payload["config"], dict):
        raise ValueError("config must be an object")
    if has_market:
        source = payload["market_input"]
        if (not isinstance(source, dict) or set(source) != {"data_path", "sha256"}
                or not isinstance(source["data_path"], str) or not source["data_path"]
                or not isinstance(source["sha256"], str) or len(source["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in source["sha256"])):
            raise ValueError("ALM market input requires a path and SHA256")
    canonical(payload)


class LeaseLost(RuntimeError):
    """This worker no longer has authority to modify a job."""


class _Connection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


class JobStore:
    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                INSERT OR IGNORE INTO metadata VALUES('schema_version','1');
                CREATE TABLE IF NOT EXISTS inputs(
                    hash TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS results(
                    hash TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    fingerprint TEXT NOT NULL, task TEXT NOT NULL,
                    input_hash TEXT NOT NULL REFERENCES inputs(hash),
                    code_hash TEXT NOT NULL, run_tag TEXT NOT NULL,
                    status TEXT NOT NULL, created_at REAL NOT NULL,
                    available_at REAL NOT NULL, finished_at REAL,
                    max_attempts INTEGER NOT NULL, epoch INTEGER NOT NULL DEFAULT 0,
                    lease_until REAL, worker TEXT, error TEXT,
                    result_hash TEXT REFERENCES results(hash));
                CREATE TABLE IF NOT EXISTS attempts(
                    job_id INTEGER NOT NULL REFERENCES jobs(id), epoch INTEGER NOT NULL,
                    worker TEXT NOT NULL, started_at REAL NOT NULL, finished_at REAL,
                    outcome TEXT, error TEXT, PRIMARY KEY(job_id,epoch));
                CREATE TABLE IF NOT EXISTS section_heads(
                    task TEXT PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(id));
                CREATE INDEX IF NOT EXISTS available_jobs ON jobs(status,available_at,id);
            """)
            version = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0]
            if version != "1":
                raise ValueError(f"unsupported jobs schema {version}")

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None, factory=_Connection)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    @contextmanager
    def transaction(self):
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def submit(self, task: str, payload: dict, *, idempotency_key: str | None = None,
               max_attempts: int = 3, run_tag: str = "", now: float | None = None) -> dict:
        validate_payload(task, payload)
        if (type(max_attempts) is not int or not 1 <= max_attempts <= 10
                or not isinstance(run_tag, str)):
            raise ValueError("max_attempts must be 1..10 and run_tag must be text")
        stamp = _now(now)
        body = canonical(payload)
        input_hash, code_hash = digest(body), code_identity()
        fingerprint = digest(canonical([task, input_hash, code_hash, max_attempts, run_tag]))
        key = fingerprint if idempotency_key is None else idempotency_key
        if not isinstance(key, str) or not key.strip():
            raise ValueError("idempotency key must be nonempty text")
        with self.transaction() as conn:
            stamp = _now(now)
            existing = conn.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
            if existing:
                if existing["fingerprint"] != fingerprint:
                    raise ValueError("idempotency key already belongs to different inputs or code")
                return dict(existing)
            conn.execute("INSERT OR IGNORE INTO inputs VALUES(?,?)", (input_hash, body))
            cur = conn.execute("""INSERT INTO jobs
                (idempotency_key,fingerprint,task,input_hash,code_hash,run_tag,status,
                 created_at,available_at,max_attempts) VALUES(?,?,?,?,?,?,'queued',?,?,?)""",
                               (key, fingerprint, task, input_hash, code_hash, run_tag,
                                stamp, stamp, max_attempts))
            return dict(conn.execute("SELECT * FROM jobs WHERE id=?", (cur.lastrowid,)).fetchone())

    @staticmethod
    def _recover(conn, stamp: float) -> int:
        rows = conn.execute("SELECT * FROM jobs WHERE status='running' AND lease_until<=?",
                            (stamp,)).fetchall()
        for row in rows:
            retry = row["epoch"] < row["max_attempts"]
            conn.execute("""UPDATE jobs SET status=?,available_at=?,finished_at=?,lease_until=NULL,
                worker=NULL,error='worker lease expired' WHERE id=?""",
                         ("retry_wait" if retry else "failed", stamp + 2 ** (row["epoch"] - 1),
                          None if retry else stamp, row["id"]))
            conn.execute("""UPDATE attempts SET finished_at=?,outcome='lease_expired',
                error='worker lease expired' WHERE job_id=? AND epoch=?""",
                         (stamp, row["id"], row["epoch"]))
        return len(rows)

    def recover_expired(self, *, now: float | None = None) -> int:
        with self.transaction() as conn:
            return self._recover(conn, _now(now))

    def claim(self, worker: str, *, lease_seconds: float = 60,
              job_id: int | None = None, now: float | None = None) -> dict | None:
        stamp = _now(now)
        _duration(lease_seconds)
        if not isinstance(worker, str) or not worker:
            raise ValueError("worker identity must be nonempty")
        with self.transaction() as conn:
            stamp = _now(now)
            self._recover(conn, stamp)
            query = "SELECT * FROM jobs WHERE status IN ('queued','retry_wait') AND available_at<=?"
            params = [stamp]
            if job_id is not None:
                query += " AND id=?"
                params.append(job_id)
            row = conn.execute(query + " ORDER BY id LIMIT 1", params).fetchone()
            if row is None:
                return None
            epoch = row["epoch"] + 1
            conn.execute("""UPDATE jobs SET status='running',epoch=?,worker=?,lease_until=?,
                error=NULL WHERE id=?""", (epoch, worker, stamp + lease_seconds, row["id"]))
            conn.execute("INSERT INTO attempts(job_id,epoch,worker,started_at) VALUES(?,?,?,?)",
                         (row["id"], epoch, worker, stamp))
            result = dict(conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
            result["payload"] = json.loads(conn.execute("SELECT payload FROM inputs WHERE hash=?",
                                                        (row["input_hash"],)).fetchone()[0])
            return result

    @staticmethod
    def _lease(conn, job_id: int, epoch: int, stamp: float):
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if (row is None or row["status"] != "running" or row["epoch"] != epoch
                or row["lease_until"] <= stamp):
            raise LeaseLost(f"job {job_id} epoch {epoch} lease lost")
        return row

    def heartbeat(self, job_id: int, epoch: int, *, lease_seconds: float = 60,
                  now: float | None = None) -> None:
        stamp = _now(now)
        _duration(lease_seconds)
        with self.transaction() as conn:
            stamp = _now(now)
            self._lease(conn, job_id, epoch, stamp)
            conn.execute("UPDATE jobs SET lease_until=? WHERE id=?", (stamp + lease_seconds, job_id))

    def complete(self, job_id: int, epoch: int, result: dict, *, now: float | None = None) -> None:
        if not isinstance(result, dict):
            raise ValueError("task result must be an object")
        body = canonical(result)
        result_hash, stamp = digest(body), _now(now)
        with self.transaction() as conn:
            stamp = _now(now)
            row = self._lease(conn, job_id, epoch, stamp)
            conn.execute("INSERT OR IGNORE INTO results VALUES(?,?)", (result_hash, body))
            conn.execute("""UPDATE jobs SET status='succeeded',finished_at=?,lease_until=NULL,
                result_hash=?,error=NULL WHERE id=?""", (stamp, result_hash, job_id))
            conn.execute("""UPDATE attempts SET finished_at=?,outcome='succeeded'
                WHERE job_id=? AND epoch=?""", (stamp, job_id, epoch))
            conn.execute("""INSERT INTO section_heads VALUES(?,?)
                ON CONFLICT(task) DO UPDATE SET job_id=excluded.job_id
                WHERE excluded.job_id>section_heads.job_id""", (row["task"], job_id))
            if _now(now) >= row["lease_until"]:
                raise LeaseLost(f"job {job_id} lease expired before commit")

    def fail(self, job_id: int, epoch: int, error: str, *, retryable: bool = False,
             now: float | None = None) -> None:
        stamp = _now(now)
        error = str(error)[:2000]
        with self.transaction() as conn:
            stamp = _now(now)
            row = self._lease(conn, job_id, epoch, stamp)
            retry = retryable and epoch < row["max_attempts"]
            conn.execute("""UPDATE jobs SET status=?,available_at=?,finished_at=?,lease_until=NULL,
                error=? WHERE id=?""", ("retry_wait" if retry else "failed", stamp + 2 ** (epoch - 1),
                                       None if retry else stamp, error, job_id))
            conn.execute("""UPDATE attempts SET finished_at=?,outcome=?,error=?
                WHERE job_id=? AND epoch=?""",
                         (stamp, "retry_wait" if retry else "failed", error, job_id, epoch))

    def get(self, job_id: int) -> dict:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown job {job_id}")
            result = dict(row)
            result["attempts"] = [dict(r) for r in conn.execute(
                "SELECT * FROM attempts WHERE job_id=? ORDER BY epoch", (job_id,))]
            return result

    def list_jobs(self, limit: int = 100) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("limit must be 1..10000")
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]

    def read_result(self, job_id: int) -> dict:
        with self.connect() as conn:
            row = conn.execute("""SELECT r.body FROM results r JOIN jobs j
                ON j.result_hash=r.hash WHERE j.id=? AND j.status='succeeded'""", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"job {job_id} has no successful result")
            return json.loads(row[0])

    def head(self, task: str) -> int | None:
        with self.connect() as conn:
            row = conn.execute("SELECT job_id FROM section_heads WHERE task=?", (task,)).fetchone()
            return None if row is None else row[0]

    def latest(self, task: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE task=? ORDER BY id DESC LIMIT 1",
                               (task,)).fetchone()
            return None if row is None else dict(row)

    def health(self) -> dict:
        with self.connect() as conn:
            counts = dict(conn.execute("SELECT status,count(*) FROM jobs GROUP BY status"))
            return {"sqlite_version": sqlite3.sqlite_version, "integrity_check": conn.execute(
                "PRAGMA quick_check").fetchone()[0], "job_counts": counts,
                "result_count": conn.execute("SELECT count(*) FROM results").fetchone()[0],
                "expired_running": conn.execute(
                    "SELECT count(*) FROM jobs WHERE status='running' AND lease_until<=?",
                    (time.time(),)).fetchone()[0]}


def _now(value):
    value = time.time() if value is None else value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("clock must be finite")
    return float(value)


def _duration(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("duration must be positive and finite")


def execute_task(task: str, payload: dict) -> dict:
    """Explicit registry; no shell, eval, plugin loading or network fallback."""
    validate_payload(task, payload)
    if task.startswith("alm_"):
        from .alm_commands import execute

        return execute(task, payload)
    if task.startswith("credit_"):
        from .credit.commands import execute_credit

        return execute_credit(task, payload)
    if task == "auctions":
        from .auctions import analyze_auctions

        raw = Path(payload["data_path"]).read_bytes()
        if digest(raw) != payload["sha256"]:
            raise ValueError("auction source SHA256 changed since submission")
        return analyze_auctions(raw, source_path=payload["data_path"])
    if task == "lifecycle":
        from .lifecycle import analyze_lifecycle

        return analyze_lifecycle(payload["config"])
    if task == "alm":
        from .alm import analyze_alm

        if "market_input" in payload:
            from .alm_market import load_cny_market

            source = payload["market_input"]
            if source["data_path"].endswith(".sqlite") or not Path(source["data_path"]).exists():
                from .alm_inputs import read_bound_input

                raw = read_bound_input(source)
            else:
                raw = Path(source["data_path"]).read_bytes()
            if digest(raw) != source["sha256"]:
                raise ValueError("ALM market source SHA256 changed since submission")
            result = analyze_alm(payload["config"], market=load_cny_market(raw))
            result["provenance"]["raw_path"] = source["data_path"]
            return result
        return analyze_alm(payload["config"])
    if task == "dated_benchmark":
        from .dated_benchmark import run_dated_benchmark

        return run_dated_benchmark(payload["config"])
    from .dated_pipeline import analyze_dated

    return analyze_dated(payload["config"])


def _child(send, task, payload, expected_code, parent_pid):
    try:
        # Linux local runner: kill the entire calculation group if its parent
        # disappears. This also covers benchmark measurement grandchildren.
        import ctypes

        os.setsid()

        def terminate_group(signum, frame):
            os.killpg(os.getpgrp(), signal.SIGKILL)

        signal.signal(signal.SIGTERM, terminate_group)
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "cannot install parent-death protection")
        if os.getppid() != parent_pid:
            terminate_group(None, None)
        if code_identity() != expected_code:
            raise ValueError("source/dependency identity changed before child execution")
        send.send((True, execute_task(task, payload), False))
    except Exception as exc:
        send.send((False, f"{type(exc).__name__}: {exc}", isinstance(exc, OSError)))
    finally:
        send.close()


def run_one(store: JobStore, *, worker: str | None = None, lease_seconds: float = 60,
            timeout_seconds: float = 600, job_id: int | None = None) -> dict | None:
    """Run one claim in an isolated child, heartbeat in parent, terminate on timeout."""
    _duration(lease_seconds)
    _duration(timeout_seconds)
    claim = store.claim(worker or uuid.uuid4().hex, lease_seconds=lease_seconds, job_id=job_id)
    if claim is None:
        return None
    identity = (claim["id"], claim["epoch"])
    if claim["code_hash"] != code_identity():
        store.fail(*identity, "source/dependency identity changed since submission")
        return store.get(claim["id"])
    ctx = mp.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_child, args=(send, claim["task"], claim["payload"],
                                              claim["code_hash"], os.getpid()))
    started = time.monotonic()
    heartbeat_at = started + lease_seconds / 3
    try:
        process.start()
        send.close()
        while True:
            if receive.poll(min(0.1, lease_seconds / 6)):
                if time.monotonic() - started >= timeout_seconds:
                    store.fail(*identity, "worker timeout", retryable=True)
                    break
                try:
                    okay, result, retryable = receive.recv()
                except EOFError:
                    store.fail(*identity, "worker process exited without a result", retryable=True)
                else:
                    if okay:
                        if claim["code_hash"] != code_identity():
                            raise ValueError("source/dependency identity changed during execution")
                        store.complete(*identity, result)
                    else:
                        store.fail(*identity, result, retryable=retryable)
                break
            current = time.monotonic()
            if current - started >= timeout_seconds:
                store.fail(*identity, "worker timeout", retryable=True)
                break
            if current >= heartbeat_at:
                store.heartbeat(*identity, lease_seconds=lease_seconds)
                heartbeat_at = current + lease_seconds / 3
            if not process.is_alive():
                store.fail(*identity, "worker process crashed", retryable=True)
                break
    except LeaseLost:
        raise
    except Exception as exc:
        store.fail(*identity, f"{type(exc).__name__}: {exc}", retryable=isinstance(exc, OSError))
    finally:
        if process.pid is not None:
            try:
                # The group can outlive its leader after os._exit or a crash.
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        receive.close()
        send.close()
    return store.get(claim["id"])
