"""Explicit model activation and rollback within the canonical research database.

Successful training creates a candidate. Only an operator's recorded activation
changes the model selected for a study and purpose; reads never create tables.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .artifacts import load_bundle


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _scope(study_id, purpose):
    return _text(study_id, "study_id"), _text(purpose, "purpose")


@contextmanager
def _readonly(db_path):
    path = Path(db_path).resolve()
    if not path.exists():
        yield None
        return
    if not path.is_file():
        raise ValueError("model registry database must be a file")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _has_table(conn, name):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _create_tables(conn):
    # Individual statements preserve the caller's BEGIN IMMEDIATE transaction.
    conn.execute("""CREATE TABLE IF NOT EXISTS credit_active_models(
        study_id TEXT NOT NULL, purpose TEXT NOT NULL,
        model_job_id INTEGER NOT NULL REFERENCES jobs(id),
        result_hash TEXT NOT NULL REFERENCES results(hash),
        generation INTEGER NOT NULL CHECK(generation>0),
        activated_at REAL NOT NULL, PRIMARY KEY(study_id,purpose))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS credit_model_history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL, purpose TEXT NOT NULL,
        generation INTEGER NOT NULL CHECK(generation>0),
        previous_model_job_id INTEGER REFERENCES jobs(id),
        model_job_id INTEGER NOT NULL REFERENCES jobs(id),
        result_hash TEXT NOT NULL REFERENCES results(hash),
        action TEXT NOT NULL CHECK(action IN ('activate','rollback')),
        reason TEXT NOT NULL, changed_at REAL NOT NULL,
        UNIQUE(study_id,purpose,generation))""")


def _training(conn, model_job_id):
    row = conn.execute("""SELECT j.task,j.status,j.result_hash,r.body
        FROM jobs j LEFT JOIN results r ON r.hash=j.result_hash WHERE j.id=?""",
                       (model_job_id,)).fetchone()
    if row is None or row["task"] != "credit_train" or row["status"] != "succeeded":
        raise ValueError("model_job_id must identify successful credit training")
    if row["body"] is None:
        raise ValueError("successful credit training has no stored result")
    if hashlib.sha256(row["body"].encode()).hexdigest() != row["result_hash"]:
        raise ValueError("credit training result SHA256 mismatch")
    result = json.loads(row["body"])
    if not isinstance(result, dict) or result.get("kind") != "credit_train":
        raise ValueError("unsupported credit training result")
    return row["result_hash"], result


def active_model(db_path, study_id: str, purpose: str) -> dict | None:
    """Read the explicit activation; absent databases/scopes return None."""
    study_id, purpose = _scope(study_id, purpose)
    with _readonly(db_path) as conn:
        if conn is None or not _has_table(conn, "credit_active_models"):
            return None
        row = conn.execute("SELECT * FROM credit_active_models WHERE study_id=? AND purpose=?",
                           (study_id, purpose)).fetchone()
        return dict(row) if row is not None else None


def activate_model(store, study_id: str, purpose: str, model_job_id: int, reason: str,
                   *, expected_generation: int | None = None, action: str = "activate") -> dict:
    """Atomically activate a validated candidate or return to a previously used model.

Generation zero represents a scope with no active model. A supplied expected
generation is checked even for otherwise idempotent same-model requests.
"""
    study_id, purpose = _scope(study_id, purpose)
    _text(reason, "reason")
    if type(model_job_id) is not int or model_job_id <= 0:
        raise ValueError("model_job_id must be a positive integer")
    if action not in ("activate", "rollback"):
        raise ValueError("action must be activate or rollback")
    if expected_generation is not None and (
        type(expected_generation) is not int or expected_generation < 0
    ):
        raise ValueError("expected_generation must be a nonnegative integer")
    with store.connect() as conn:
        result_hash, trained = _training(conn, model_job_id)
    if trained.get("study_id") != study_id:
        raise ValueError("training study_id differs from activation scope")
    artifact = trained.get("artifact")
    if not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}:
        raise ValueError("training result has no valid model artifact reference")
    bundle = load_bundle(artifact["path"], artifact["sha256"])
    if bundle.get("study_id") != study_id:
        raise ValueError("model artifact study_id differs from training result")
    if (not trained.get("config_sha256")
            or bundle.get("config_sha256") != trained["config_sha256"]):
        raise ValueError("model artifact protocol differs from training result")
    if bundle.get("selected_family") != trained.get("selection", {}).get("family"):
        raise ValueError("model artifact family differs from training result")
    with store.transaction() as conn:
        current_hash, _ = _training(conn, model_job_id)
        if current_hash != result_hash:
            raise ValueError("training result changed during activation")
        _create_tables(conn)
        current = conn.execute(
            "SELECT * FROM credit_active_models WHERE study_id=? AND purpose=?",
            (study_id, purpose),
        ).fetchone()
        generation = current["generation"] if current is not None else 0
        if expected_generation is not None and expected_generation != generation:
            raise ValueError(f"active model generation changed: expected {expected_generation}, "
                             f"found {generation}")
        if action == "rollback":
            used = conn.execute("""SELECT 1 FROM credit_model_history
                WHERE study_id=? AND purpose=? AND model_job_id=? LIMIT 1""",
                                (study_id, purpose, model_job_id)).fetchone()
            if current is None or used is None:
                raise ValueError("rollback target was never active in this study/purpose")
        if current is not None and current["model_job_id"] == model_job_id:
            if current["result_hash"] != result_hash:
                raise ValueError("active model result identity changed")
            return {**dict(current), "changed": False}
        stamp = time.time()
        previous = current["model_job_id"] if current is not None else None
        new = {"study_id": study_id, "purpose": purpose, "model_job_id": model_job_id,
               "result_hash": result_hash, "generation": generation + 1, "activated_at": stamp}
        conn.execute("""INSERT INTO credit_active_models
            (study_id,purpose,model_job_id,result_hash,generation,activated_at)
            VALUES(:study_id,:purpose,:model_job_id,:result_hash,:generation,:activated_at)
            ON CONFLICT(study_id,purpose) DO UPDATE SET
            model_job_id=excluded.model_job_id,result_hash=excluded.result_hash,
            generation=excluded.generation,activated_at=excluded.activated_at""", new)
        conn.execute("""INSERT INTO credit_model_history
            (study_id,purpose,generation,previous_model_job_id,model_job_id,result_hash,
             action,reason,changed_at) VALUES(?,?,?,?,?,?,?,?,?)""",
                     (study_id, purpose, generation + 1, previous, model_job_id, result_hash,
                      action, reason, stamp))
    return {**new, "changed": True}


def list_models(db_path, study_id: str | None = None, purpose: str | None = None) -> dict:
    """List successful candidates and scoped activation evidence without loading models.

Candidate status is relative to the requested filters. A previously enabled
model is retired in that scope when no active row in that scope references it.
"""
    filters, parameters = [], []
    for name, value in (("study_id", study_id), ("purpose", purpose)):
        if value is not None:
            _text(value, name)
            filters.append(f"{name}=?")
            parameters.append(value)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    result = {"schema_version": 1, "active": [], "history": [], "candidates": []}
    with _readonly(db_path) as conn:
        if conn is None:
            return result
        if _has_table(conn, "credit_active_models"):
            result["active"] = [dict(row) for row in conn.execute(
                "SELECT * FROM credit_active_models" + where + " ORDER BY study_id,purpose",
                parameters)]
        if _has_table(conn, "credit_model_history"):
            result["history"] = [dict(row) for row in conn.execute(
                "SELECT * FROM credit_model_history" + where + " ORDER BY id DESC", parameters)]
        if not _has_table(conn, "jobs"):
            return result
        used = {row["model_job_id"] for row in result["history"]}
        for row in conn.execute("""SELECT j.id,j.result_hash,r.body FROM jobs j
            JOIN results r ON r.hash=j.result_hash
            WHERE j.task='credit_train' AND j.status='succeeded' ORDER BY j.id DESC"""):
            trained = json.loads(row["body"])
            if study_id is not None and trained.get("study_id") != study_id:
                continue
            purposes = [active["purpose"] for active in result["active"]
                        if active["model_job_id"] == row["id"]]
            result["candidates"].append({
                "model_job_id": row["id"], "study_id": trained.get("study_id"),
                "result_hash": row["result_hash"],
                "family": trained.get("selection", {}).get("family"),
                "evidence_kind": trained.get("evidence_kind"),
                "status": "active" if purposes else "retired" if row["id"] in used else "candidate",
                "active_purposes": purposes,
            })
    return result
