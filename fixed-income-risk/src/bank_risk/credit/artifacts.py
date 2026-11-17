"""Content-addressed local scoring bundles, referenced by successful jobs only.

Pickle bundles are executable Python objects: this loader is for this project's
own locally generated artifacts, never an untrusted downloaded model.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import platform
import re
import tempfile
from pathlib import Path

import numpy as np
import sklearn


def runtime_environment() -> dict:
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__}


def validate_environment(environment: dict) -> None:
    """Reject unsupported cross-environment scoring, including missing provenance."""
    current = runtime_environment()
    if not isinstance(environment, dict) or not all(
        isinstance(environment.get(key), str) for key in current
    ):
        raise ValueError("model environment metadata is missing; recreate in the locked environment")
    mismatched = [key for key in current if (
        environment[key].split(".")[:2] != current[key].split(".")[:2] if key == "python"
        else environment[key] != current[key])]
    if mismatched:
        raise ValueError(f"model environment mismatch: {', '.join(mismatched)}; "
                         "use the recorded locked environment or retrain")


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_bundle(bundle: dict, directory: str | Path) -> dict:
    """Fully publish immutable bytes before a job transaction references them."""
    raw = pickle.dumps(bundle, protocol=5)
    identity = hashlib.sha256(raw).hexdigest()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{identity}.pkl"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != identity:
            raise ValueError("existing model artifact does not match its content identity")
        # A previous attempt may have replaced the file successfully but failed
        # to sync its directory. Confirm persistence before returning a reference.
        _sync_directory(directory)
        return {"path": str(path), "sha256": identity}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".credit-", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "sha256": identity}


def load_bundle(path: str | Path, sha256: str) -> dict:
    """Verify the exact bytes to be unpickled, then check the scoring contract."""
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("model artifact requires a lowercase SHA-256")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("model artifact SHA-256 mismatch")
    bundle = pickle.loads(raw)
    required = {"schema_version", "study_id", "feature_names", "selected_family",
                "pipeline", "calibrator", "reference_profile", "config"}
    if (not isinstance(bundle, dict) or not required.issubset(bundle)
            or bundle["schema_version"] != 1):
        raise ValueError("unsupported credit model bundle schema")
    validate_environment(bundle.get("environment"))
    return bundle
