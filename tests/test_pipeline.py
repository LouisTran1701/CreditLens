import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier

from src.config import MLP_PARAM_GRID
from src.inference import load_artifact, predict_dataframe
from src.training import build_mlp_pipeline, evaluate_cv, train_mlp, tune_mlp
from src.schema import FEATURES, TARGET, validate_frame


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.frame = pd.DataFrame(rng.integers(1, 500, (1200, len(FEATURES))), columns=FEATURES)
        cls.frame[TARGET] = rng.integers(0, 2, len(cls.frame))

    def test_only_mlp_classifiers(self):
        for params in [None, *MLP_PARAM_GRID]:
            with self.subTest(params=params):
                self.assertIsInstance(build_mlp_pipeline(params).steps[-1][1], MLPClassifier)

    def test_tuning_and_default_cv_agree_for_same_configuration(self):
        expected, threshold = evaluate_cv(self.frame, n_splits=2)
        _, actual, tuned_threshold = tune_mlp(
            self.frame, param_grid=MLP_PARAM_GRID[:1], n_splits=2
        )
        np.testing.assert_allclose(actual, expected)
        self.assertEqual(tuned_threshold, threshold)

    def test_schema(self):
        raw = self.frame.assign(extra=1, income=np.nan)
        self.assertEqual(list(validate_frame(raw)), FEATURES)
        for invalid in [raw.drop(columns="income"), raw.assign(credit_score=np.nan),
                        raw.assign(loan_amount="oops"), raw.assign(account_balance=np.inf),
                        raw.assign(loan_default=2)]:
            with self.assertRaises(ValueError):
                validate_frame(invalid, labeled=True)

    def test_train_reload_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            csv = path / "train.csv"
            model = path / "model.joblib"
            self.frame.to_csv(csv, index=False)
            result = train_mlp(csv, n_splits=2, artifact_path=model, results_dir=path)
            bundle = load_artifact(model)
            self.assertEqual(bundle["metadata"]["folds"], 2)
            self.assertTrue((path / "metrics/neural_network.json").exists())
            self.assertIsNone(result["predictions_path"])
            raw = self.frame.iloc[:10].assign(**{"row ID": range(10)})
            scored = predict_dataframe(raw, model)
            self.assertEqual(scored["row ID"].tolist(), list(range(10)))
            expected = bundle["pipeline"].predict_proba(raw[FEATURES])[:, 1]
            np.testing.assert_allclose(scored["default_probability"], expected)
            np.testing.assert_array_equal(scored["Predicted-Loan-Default"],
                                          expected >= result["best_threshold"])
            with self.assertRaises(ValueError):
                predict_dataframe(raw, model, threshold=1.1)

    def test_invalid_fold_count_and_constant_features(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.csv"
            self.frame.assign(credit_score=500).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "fold"):
                train_mlp(path, n_splits=1, artifact_path=path.with_suffix(".joblib"))
            with self.assertRaisesRegex(ValueError, "credit_score"):
                train_mlp(path, n_splits=2, artifact_path=path.with_suffix(".joblib"))
