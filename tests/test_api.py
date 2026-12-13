import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import EXAMPLE, create_app
from src.config import BASE_DIR, DEFAULT_ARTIFACT_PATH, ORIGINAL_DATASET, RESULTS_DIR
from src.inference import load_artifact, predict_csv, score_loaded, verify_source
from src.training import train_mlp

SAMPLES = BASE_DIR / "examples/synthetic"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "fixture.joblib"
        train_mlp(
            data_path=SAMPLES / "train.csv",
            artifact_path=cls.path,
            save_outputs=False,
            n_splits=2,
        )

    def setUp(self):
        # Exercise the API offline with a test-only fingerprint. Never replace the serving file.
        meta = load_artifact(self.path)["metadata"]
        self.enterContext(
            patch(
                "src.inference.ORIGINAL_DATASET", (meta["dataset_sha256"], meta["rows"])
            )
        )

    def test_source_guard(self):
        with patch("src.inference.ORIGINAL_DATASET", ORIGINAL_DATASET):
            with (
                self.assertRaisesRegex(ValueError, "original"),
                TestClient(create_app(self.path)),
            ):
                pass
            with self.assertRaisesRegex(ValueError, "original"):
                verify_source({})
            with self.assertRaisesRegex(ValueError, "original"):
                train_mlp(data_path=SAMPLES / "train.csv")

    @unittest.skipUnless(DEFAULT_ARTIFACT_PATH.exists(), "private model unavailable")
    def test_original(self):
        with (
            patch("src.inference.ORIGINAL_DATASET", ORIGINAL_DATASET),
            TestClient(create_app()) as c,
        ):
            info = c.get("/api/model/info").json()
            self.assertEqual(info["rows"], 20000)
            self.assertEqual(info["source"], "Original labeled dataset")
            cli = score_loaded(pd.DataFrame([EXAMPLE]), load_artifact())
            single = c.post("/api/predict", json=EXAMPLE).json()
            self.assertAlmostEqual(single["score"], cli.default_probability.iat[0])
            self.assertEqual(single["threshold"], info["threshold"])
            self.assertEqual(single["version"], info["version"])
            self.check_parity(DEFAULT_ARTIFACT_PATH)

    def test_startup(self):
        bad = self.path.with_name("invalid")
        with self.assertRaises(FileNotFoundError), TestClient(create_app(bad)):
            pass
        for change in [
            {"threshold": 1.1},
            {"metadata": dict(load_artifact(self.path)["metadata"], features=[])},
        ]:
            joblib.dump({**load_artifact(self.path), **change}, bad)
            with self.assertRaises(ValueError), TestClient(create_app(bad)):
                pass

    def test_validation(self):
        with TestClient(create_app(self.path)) as c:
            for key, value in [
                ("income", False),
                ("credit_score", None),
                ("loan_amount", "1"),
                ("years_employed", float("inf")),
            ]:
                r = c.post(
                    "/api/predict/batch",
                    content=json.dumps({"loans": [EXAMPLE, {**EXAMPLE, key: value}]}),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(r.status_code, 422)
                self.assertEqual(
                    r.json()["detail"][0]["loc"], ["body", "loans", 1, key]
                )
            self.assertEqual(c.post("/api/predict", json={}).status_code, 422)
            r = c.post(
                "/api/predict",
                json=dict(EXAMPLE, income=0, years_employed=None, account_balance=None),
            ).json()
            self.assertCountEqual(r["missing"], ["years_employed", "account_balance"])
            self.assertIn("risk_loan_to_income_missing", r["indicators"])

    def test_parity(self):
        self.check_parity(self.path)

    def check_parity(self, artifact):
        source = SAMPLES / "predict.csv"
        rows = pd.read_csv(source).drop(columns="row ID")
        loans = json.loads(rows.to_json(orient="records"))
        cli = pd.read_csv(predict_csv(source, self.path.with_suffix(".csv"), artifact))
        with (
            patch("api.main.load_artifact", wraps=load_artifact) as load,
            TestClient(create_app(artifact)) as c,
        ):
            self.assertTrue(c.get("/api/health").json()["ready"])
            info = c.get("/api/model/info").json()
            for n in (0, 1, 2, 250, 5000, 5001):
                r = c.post(
                    "/api/predict/batch",
                    json={"loans": (loans * 21)[:n], "indicators": n == 2},
                )
                self.assertEqual(r.headers["cache-control"], "no-store")
                if n in (0, 5001):
                    self.assertEqual(r.status_code, 422)
                    continue
                data = r.json()
                self.assertEqual(data["version"], info["version"])
                results = data["results"]
                expected = cli.iloc[np.arange(n) % 250]
                np.testing.assert_allclose(
                    [x["score"] for x in results],
                    expected.default_probability,
                    rtol=0,
                    atol=1e-12,
                )
                self.assertEqual(
                    [x["label"] for x in results],
                    list(expected["Predicted-Loan-Default"]),
                )
                if n == 2:
                    for loan, item in zip(loans, results):
                        single = c.post("/api/predict", json=loan).json()
                        self.assertAlmostEqual(single["score"], item["score"])
                        self.assertEqual(single["label"], item["label"])
                        self.assertEqual(single["indicators"], item["indicators"])
            load.assert_called_once()
        bundle = load_artifact(artifact)
        score = score_loaded(rows, bundle).default_probability.iloc[0]
        self.assertEqual(
            score_loaded(rows, bundle, score)["Predicted-Loan-Default"].iloc[0], 1
        )

    def test_research(self):
        with TestClient(create_app(self.path)) as c:
            self.assertEqual(c.get("/docs").status_code, 200)
            self.assertEqual(c.get("/openapi.json").status_code, 200)
            data = c.get("/api/benchmark").json()
            self.assertEqual(len(data["models"]), 10)
            for file in (RESULTS_DIR / "metrics").glob("*.json"):
                saved = json.loads(file.read_text())
                model = next(
                    row for row in data["models"] if row["name"] == saved["model_label"]
                )
                for key in ("accuracy", "roc_auc", "pr_auc", "f1"):
                    self.assertEqual(model[key], saved["test_at_opt"][key])

    def test_diagnostics(self):
        with TestClient(create_app(self.path)) as c:
            result = c.get("/api/benchmark").json()
        train = result["exploration"]
        self.assertEqual(round(100 * train["defaults"] / train["count"], 2), 38.66)
        for key in ("credit_score", "debt_to_income_pct"):
            groups = train[key]["bins"]
            self.assertEqual(
                sum(b["count"] for b in groups) + train[key]["missing"], 16000
            )
            self.assertEqual(sum(b["defaults"] for b in groups), 6186)
            for b in groups:
                self.assertLess(b["wilson95"][0], b["defaults"] / b["count"])
                self.assertGreater(b["wilson95"][1], b["defaults"] / b["count"])
        self.assertEqual(train["account_balance"]["missing"]["count"], 1085)
        self.assertEqual(train["years_employed"]["missing"]["defaults"], 396)
        evaluation = result["evaluation"]
        self.assertEqual(sum(evaluation[k] for k in ("fp", "fn", "tp", "tn")), 4000)
        for key in ("count", "fp", "fn"):
            self.assertEqual(sum(b[key] for b in evaluation["bands"]), evaluation[key])
        for slug, series in evaluation["curves"].items():
            saved = json.loads((RESULTS_DIR / "metrics" / f"{slug}.json").read_text())
            for key in ("roc_auc", "pr_auc"):
                self.assertAlmostEqual(series[key], saved["test_at_opt"][key])
            for curve in ("roc", "pr"):
                self.assertTrue(all(len(p) == 2 for p in series[curve]))

        for key, missing in {
            "account_balance": 1085,
            "years_employed": 1288,
            "income": 996,
            "num_dependents": 848,
            "monthly_expenses": 1507,
            "education_level": 2625,
            "marital_status": 1977,
        }.items():
            pair = train[key]
            self.assertEqual(pair["missing"]["count"], missing)
            self.assertEqual(pair["observed"]["count"], 16000 - missing)
            self.assertEqual(
                pair["missing"]["defaults"] + pair["observed"]["defaults"], 6186
            )
        self.assertEqual(len(train["additional"]), 10)
        sizes = {
            "num_dependents": 7,
            "num_prev_loans": 10,
            "application_year": 15,
            "loan_duration_months": 6,
        }
        for key, series in train["additional"].items():
            self.assertEqual(
                series["grouping"], "values" if key in sizes else "deciles"
            )
            self.assertEqual(len(series["bins"]), sizes.get(key, 10))
            self.assertEqual(
                sum(b["count"] for b in series["bins"]) + series["missing"], 16000
            )
            self.assertEqual(
                sum(b["defaults"] for b in series["bins"]) + series["missing_defaults"],
                6186,
            )

        def check_keys(node):
            if isinstance(node, dict):
                if "loan_amount" in node:
                    self.assertIs(node, train["additional"])
                self.assertFalse(
                    {
                        "row ID",
                        "id",
                        "score",
                        "scores",
                        "loans",
                        "thresholds",
                        "default_probability",
                    }.intersection(node)
                )
                for value in node.values():
                    check_keys(value)
            elif isinstance(node, list):
                for value in node:
                    check_keys(value)

        check_keys(result)

    def test_optional_sections(self):
        from api.diagnostics import sections

        source = json.loads((RESULTS_DIR / "insights.json").read_text())
        path = self.path.with_name("diagnostics.json")
        with (
            patch(
                "api.main.sections",
                side_effect=lambda _, records: sections(path, records),
            ),
            TestClient(create_app(self.path)) as c,
        ):
            for data in (None, {}, dict(source, version=-1)):
                if data is not None:
                    path.write_text(json.dumps(data))
                self.assertEqual(
                    set(c.get("/api/benchmark").json()),
                    {"models", "comparison", "source"},
                )
            for bad, valid in [
                ("exploration", "evaluation"),
                ("evaluation", "exploration"),
            ]:
                changed = {**source, bad: {**source[bad], "scores": [0.1]}}
                path.write_text(json.dumps(changed))
                data = c.get("/api/benchmark").json()
                self.assertIn(valid, data)
                self.assertNotIn(bad, data)
