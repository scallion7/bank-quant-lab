"""Trusted local credit tasks: bind inputs, compute, then publish through JobStore."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from .config import validate_config
from .data import audit_data, parse_csv

CREDIT_ROOT = Path("../credit-risk")
DEFAULT_DB = Path("reports/results.sqlite")
DEFAULT_STUDY = "uci_credit_behavior_v1"
DEFAULT_PURPOSE = "behavior_pd"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _result(database, identifier, task, expected_hash=None):
    if type(identifier) is not int or identifier <= 0:
        raise ValueError(f"{task} requires a positive successful job ID")
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT j.task,j.status,j.result_hash,r.body FROM jobs j "
                           "LEFT JOIN results r ON r.hash=j.result_hash WHERE j.id=?",
                           (identifier,)).fetchone()
    if row is None or row[0] != task or row[1] != "succeeded":
        raise ValueError(f"job {identifier} must identify successful {task}")
    if expected_hash is not None and row[2] != expected_hash:
        raise ValueError("referenced job result identity changed")
    if hashlib.sha256(row[3].encode()).hexdigest() != row[2]:
        raise ValueError("referenced job result SHA256 mismatch")
    return json.loads(row[3]), row[2]


def prepare_payload(task, *, config_path=None, data_path=None, model_job_id=None,
                    scenario="base", db_path=None, study_id=None, purpose=DEFAULT_PURPOSE,
                    as_of=None, score_job_id=None, labels_path=None, label_kind="observed",
                    artifact_dir=None):
    if task != "credit_evaluate" and (
        score_job_id is not None or labels_path is not None or label_kind != "observed"
    ):
        raise ValueError("score-job, labels-path and label-kind apply only to credit-evaluate")
    if task != "credit_train" and artifact_dir is not None:
        raise ValueError("artifact-dir applies only to credit-train")
    if task not in {"credit_score", "credit_monitor", "credit_benchmark"} and (
        study_id is not None or purpose != DEFAULT_PURPOSE
    ):
        raise ValueError("study-id and purpose apply only to model-backed batch tasks")
    if task not in {"credit_score", "credit_evaluate"} and as_of is not None:
        raise ValueError("as-of applies only to credit-score and credit-evaluate")
    if task == "credit_evaluate":
        if (config_path is not None or data_path is not None or model_job_id is not None
                or scenario != "base" or labels_path is None or as_of is None):
            raise ValueError("credit-evaluate requires score-job, labels-path and as-of only")
        from .outcomes import horizon_end

        horizon_end(as_of)
        database = Path(db_path or DEFAULT_DB).resolve()
        scored, identity = _result(database, score_job_id, "credit_score")
        if scored.get("prediction_context") is None:
            raise ValueError("score job has no observation date; rescore with --as-of")
        source = Path(labels_path).resolve()
        return {"db_path": str(database), "score_job_id": score_job_id,
                "score_result_hash": identity, "labels_path": str(source),
                "labels_sha256": _sha(source), "as_of": as_of, "label_kind": label_kind}
    if task == "credit_temporal":
        if any(x is not None for x in (config_path, data_path, model_job_id)) or scenario != "base":
            raise ValueError("credit-temporal uses only built-in deterministic trajectories")
        return {"config": {}}
    source = Path(data_path or CREDIT_ROOT / "data/raw/uci_credit.csv").resolve()
    if task in {"credit_audit", "credit_train", "credit_stability"}:
        if model_job_id is not None or scenario != "base":
            raise ValueError("audit/training cannot take a scoring model or stress scenario")
        config = validate_config(json.loads(Path(config_path or CREDIT_ROOT / "configs/uci.json").read_text()))
        payload = {"config": config, "data_path": str(source), "sha256": _sha(source)}
        if task == "credit_train":
            payload["artifact_dir"] = str(Path(artifact_dir or CREDIT_ROOT / "artifacts").resolve())
        if task == "credit_stability":
            from .stability import STABILITY_PROTOCOL

            payload["development_protocol"] = copy.deepcopy(STABILITY_PROTOCOL)
        return payload
    if task not in {"credit_score", "credit_monitor", "credit_benchmark"}:
        raise ValueError("unregistered credit task")
    if config_path is not None:
        raise ValueError("scoring uses the frozen training protocol, not --config")
    database = Path(db_path or DEFAULT_DB)
    if not database.exists():
        raise ValueError("train a credit model before scoring")
    selection = {"mode": "explicit", "purpose": purpose}
    identifier = model_job_id
    if identifier is None:
        from .registry import active_model

        enabled = active_model(database, study_id or DEFAULT_STUDY, purpose)
        if enabled is None:
            raise ValueError("no successful enabled credit model; use credit-models activate "
                             "or an explicit --model-job")
        identifier = enabled["model_job_id"]
        selection.update(mode="active", generation=enabled["generation"])
    trained, identity = _result(database, identifier, "credit_train")
    if study_id is not None and trained["study_id"] != study_id:
        raise ValueError("model study differs from requested study-id")
    context = None
    if as_of is not None:
        from .outcomes import horizon_end

        horizon_end(as_of)
        context = {"as_of": as_of, "horizon_months": 1}
    return {"data_path": str(source), "sha256": _sha(source), "artifact": trained["artifact"],
            "model_job_id": identifier, "study_id": trained["study_id"],
            "scenario": scenario, "training_result_hash": identity,
            "prediction_context": context, "model_selection": selection}


def validate_payload(task, payload):
    if task == "credit_evaluate":
        expected = {"db_path", "score_job_id", "score_result_hash", "labels_path",
                    "labels_sha256", "as_of", "label_kind"}
        if set(payload) != expected:
            raise ValueError("credit_evaluate requires an exact score reference and labels")
        for key in ("db_path", "labels_path"):
            if not isinstance(payload[key], str) or not Path(payload[key]).is_absolute():
                raise ValueError("evaluation requires absolute input paths")
        for key in ("score_result_hash", "labels_sha256"):
            if not isinstance(payload[key], str) or not re.fullmatch("[0-9a-f]{64}", payload[key]):
                raise ValueError("evaluation requires SHA256 identities")
        if type(payload["score_job_id"]) is not int or payload["score_job_id"] <= 0:
            raise ValueError("evaluation requires a positive score job ID")
        if payload["label_kind"] not in {"observed", "synthetic"}:
            raise ValueError("label-kind must be observed or synthetic")
        from .outcomes import horizon_end

        horizon_end(payload["as_of"])
        return
    if task == "credit_temporal":
        if payload != {"config": {}}:
            raise ValueError("credit_temporal requires an empty config")
        return
    expected = {"config", "data_path", "sha256"}
    if task == "credit_train":
        expected.add("artifact_dir")
    elif task == "credit_stability":
        from .stability import STABILITY_PROTOCOL

        expected.add("development_protocol")
        if payload.get("development_protocol") != STABILITY_PROTOCOL:
            raise ValueError("development stability protocol differs from declared implementation")
    elif task in {"credit_score", "credit_monitor", "credit_benchmark"}:
        expected = {"data_path", "sha256", "artifact", "model_job_id", "study_id", "scenario",
                    "training_result_hash"}
    elif task != "credit_audit":
        raise ValueError("unregistered credit task")
    optional = {"prediction_context", "model_selection"} if "model_job_id" in expected else set()
    if set(payload) - optional != expected:
        raise ValueError(f"{task} requires exactly {sorted(expected)}")
    for field in ("data_path", *(["artifact_dir"] if task == "credit_train" else [])):
        if not isinstance(payload[field], str) or not Path(payload[field]).is_absolute():
            raise ValueError(f"{field} must be an absolute local path")
    if not isinstance(payload["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", payload["sha256"]):
        raise ValueError("credit input requires a lowercase SHA256")
    if "config" in payload:
        validate_config(payload["config"])
        if payload["sha256"] != payload["config"]["source"]["sha256"]:
            raise ValueError("credit source SHA256 differs from protocol")
    else:
        artifact = payload["artifact"]
        if (not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}
                or not isinstance(artifact["path"], str) or not Path(artifact["path"]).is_absolute()
                or not isinstance(artifact["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", artifact["sha256"])):
            raise ValueError("invalid model artifact reference")
        if (isinstance(payload["model_job_id"], bool) or not isinstance(payload["model_job_id"], int)
                or payload["model_job_id"] <= 0 or not isinstance(payload["study_id"], str)
                or not payload["study_id"]):
            raise ValueError("invalid model job identity")
        if payload["scenario"] not in {"base", "missing", "category", "shift"}:
            raise ValueError("unknown scoring scenario")
        if not isinstance(payload["training_result_hash"], str) or not re.fullmatch(
            "[0-9a-f]{64}", payload["training_result_hash"]
        ):
            raise ValueError("invalid training result reference")
        context = payload.get("prediction_context")
        if context is not None:
            from .outcomes import horizon_end

            if (not isinstance(context, dict) or set(context) != {"as_of", "horizon_months"}
                    or type(context["horizon_months"]) is not int):
                raise ValueError("invalid prediction context")
            horizon_end(context["as_of"], context["horizon_months"])
        selection = payload.get("model_selection")
        if selection is not None:
            if (not isinstance(selection, dict) or selection.get("mode") not in {"explicit", "active"}
                    or not isinstance(selection.get("purpose"), str) or not selection["purpose"].strip()
                    or set(selection) != ({"mode", "purpose", "generation"}
                                         if selection["mode"] == "active" else {"mode", "purpose"})):
                raise ValueError("invalid model selection")
            if selection["mode"] == "active" and (
                type(selection["generation"]) is not int or selection["generation"] < 1
            ):
                raise ValueError("invalid active model generation")


def execute_credit(task, payload):
    validate_payload(task, payload)
    if task == "credit_temporal":
        from .temporal import run_temporal_checks

        return run_temporal_checks()
    if task == "credit_evaluate":
        from .outcomes import evaluate_outcomes, parse_labels

        scored, _ = _result(payload["db_path"], payload["score_job_id"], "credit_score",
                            payload["score_result_hash"])
        raw = Path(payload["labels_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != payload["labels_sha256"]:
            raise ValueError("credit labels changed since submission")
        result = evaluate_outcomes(scored, parse_labels(raw), payload["as_of"])
        synthetic = (payload["label_kind"] == "synthetic"
                     or scored.get("evidence_kind") in {"synthetic_stress", "synthetic_fixture"}
                     or scored.get("model_evidence_kind") == "synthetic_fixture")
        return {**result, "score_job_id": payload["score_job_id"],
                "score_result_hash": payload["score_result_hash"],
                "model_job_id": scored["model_job_id"], "study_id": scored["study_id"],
                "label_kind": payload["label_kind"],
                "evidence_kind": "synthetic_delayed_labels" if synthetic else "delayed_labels",
                "source": {"path": payload["labels_path"], "sha256": payload["labels_sha256"]}}
    raw = Path(payload["data_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != payload["sha256"]:
        raise ValueError("credit input SHA256 changed since submission")
    if task == "credit_stability":
        from .stability import run_stability

        return run_stability(parse_csv(raw), payload["config"])
    if task in {"credit_audit", "credit_train"}:
        audit = audit_data(raw, payload["config"], source_path=payload["data_path"])
        if task == "credit_audit":
            return audit
        from .model import train_model

        result = train_model(parse_csv(raw), payload["config"], payload["artifact_dir"])
        result["source"] = audit["source"]
        return result
    from .artifacts import load_bundle
    from .model import score_batch
    from .monitoring import monitor_batch, simulate_batch

    bundle = load_bundle(payload["artifact"]["path"], payload["artifact"]["sha256"])
    if bundle["study_id"] != payload["study_id"]:
        raise ValueError("scoring artifact study identity differs from training result")
    frame = parse_csv(raw, scoring=True)
    if payload["scenario"] != "base":
        frame = simulate_batch(frame, payload["scenario"])
    if task == "credit_benchmark":
        return _benchmark(frame, bundle, payload)
    result = score_batch(frame, bundle)
    if task == "credit_monitor":
        probabilities = [row["probability"] for row in result["predictions"]]
        result = monitor_batch(frame, probabilities, bundle["reference_profile"])
    return {**result, "schema_version": 1, "kind": task, "study_id": payload["study_id"],
            "source": {"path": payload["data_path"], "sha256": payload["sha256"]},
            "artifact": payload["artifact"], "model_job_id": payload["model_job_id"],
            "training_result_hash": payload["training_result_hash"],
            "prediction_context": payload.get("prediction_context"),
            "model_selection": payload.get("model_selection"),
            "model_evidence_kind": ("real_static" if bundle["config"]["source"]["name"]
                                    == "uci_credit_card" else "synthetic_fixture"),
            "scenario": payload["scenario"],
            "evidence_kind": "synthetic_stress" if payload["scenario"] != "base" else "batch_scoring",
            "supports_oot": False}


def _benchmark(frame, bundle, payload):
    import platform
    import resource
    import time

    import numpy as np

    from .artifacts import runtime_environment
    from .model import score_batch

    durations, baseline = [], None
    for _ in range(3):
        start = time.perf_counter()
        scored = score_batch(frame, bundle)
        durations.append(time.perf_counter() - start)
        values = np.array([row["probability"] for row in scored["predictions"]])
        if baseline is not None and not np.array_equal(values, baseline):
            raise ValueError("repeated scoring changed predictions")
        baseline = values
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"schema_version": 1, "kind": "credit_benchmark", "study_id": bundle["study_id"],
            "model_job_id": payload["model_job_id"], "artifact": payload["artifact"],
            "training_result_hash": payload["training_result_hash"],
            "model_selection": payload.get("model_selection"), "scenario": payload["scenario"],
            "source": {"path": payload["data_path"], "sha256": payload["sha256"]},
            "evidence_kind": "local_runtime_measurement", "row_count": len(frame),
            "repeats": 3, "seconds": durations, "median_seconds": float(np.median(durations)),
            "rows_per_second": float(len(frame) / np.median(durations)),
            "process_peak_rss_bytes": int(peak if platform.system() == "Darwin" else peak * 1024),
            "predictions_identical": True, "environment": runtime_environment(),
            "platform": platform.platform(), "supports_oot": False,
            "limitations": ["Local process peak includes imports and input loading, not incremental memory.",
                            "Timed scope is scoring plus prediction construction; excludes CSV/DB I/O.",
                            "Three repeats on one input size do not establish a capacity guarantee."]}
