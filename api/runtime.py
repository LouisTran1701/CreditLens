"""Check the privately supplied artifact before any Joblib deserialization."""

import os
from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.config import DEFAULT_ARTIFACT_PATH


@contextmanager
def trusted_path(path: Path | None):
    secret = os.environ.get("MODEL_SECRET_FILE")
    if path is not None or secret is None:
        yield path if path is not None else DEFAULT_ARTIFACT_PATH
        return

    expected = os.environ.get("MODEL_SHA256", "").strip().lower()
    if not expected:
        raise ValueError("MODEL_SHA256 is required with MODEL_SECRET_FILE")
    payload = b64decode(b"".join(Path(secret).read_bytes().split()), validate=True)
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Model SHA-256 mismatch")
    with NamedTemporaryFile(suffix=".joblib") as artifact:
        artifact.write(payload)
        artifact.flush()
        yield Path(artifact.name)
