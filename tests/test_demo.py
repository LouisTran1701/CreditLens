import json
import os
import tempfile
import unittest
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import create_app, research
from api.runtime import trusted_path
from scripts.build_demo import OUTPUT, snapshots
from src.config import DEFAULT_ARTIFACT_PATH


class DemoTests(unittest.TestCase):
    def test_research_current(self):
        saved = json.loads((OUTPUT / "research.json").read_text())
        self.assertEqual(research().model_dump(mode="json", exclude_none=True), saved)

    @unittest.skipUnless(DEFAULT_ARTIFACT_PATH.exists(), "private model unavailable")
    def test_bundled_predictions(self):
        generated = snapshots()
        for name in ("demo", "portfolio"):
            saved = json.loads((OUTPUT / f"{name}.json").read_text())
            expected = generated[name]
            results = saved.pop("results")
            predictions = expected.pop("results")
            self.assertEqual(saved, expected)
            for row, prediction in zip(results, predictions, strict=True):
                self.assertAlmostEqual(
                    row.pop("score"), prediction.pop("score"), places=12
                )
                self.assertEqual(row, prediction)

    def test_private_secret(self):
        with tempfile.TemporaryDirectory() as folder:
            secret = Path(folder) / "model.b64"
            payload = b"test-only"
            secret.write_bytes(b64encode(payload) + b"\n")
            with patch.dict(os.environ, MODEL_SECRET_FILE=str(secret), MODEL_SHA256=""):
                with patch("api.main.load_artifact") as load:
                    for digest in ("", "0" * 64):
                        os.environ["MODEL_SHA256"] = digest
                        with self.assertRaises(ValueError), TestClient(create_app()):
                            pass
                    load.assert_not_called()
                os.environ["MODEL_SHA256"] = sha256(payload).hexdigest()
                with trusted_path(None) as path:
                    self.assertEqual(path.read_bytes(), payload)
                self.assertFalse(path.exists())
                secret.write_bytes(b"###")
                with self.assertRaises(ValueError), trusted_path(None):
                    pass

    def test_rate_limit(self):
        with (
            patch("api.main.load_model", return_value=(None, object())),
            TestClient(create_app(requests_per_minute=1)) as client,
        ):
            with patch("api.main.monotonic", return_value=10):
                self.assertEqual(client.post("/api/predict", json={}).status_code, 422)
                result = client.post("/api/predict/batch", json={})
                self.assertEqual(result.status_code, 429)
                self.assertIn("retry-after", result.headers)
                health = client.get("/api/health")
                self.assertTrue(health.json()["ready"])
                self.assertEqual(health.headers["cache-control"], "no-store")
            with patch("api.main.monotonic", return_value=71):
                self.assertEqual(client.post("/api/predict", json={}).status_code, 422)
