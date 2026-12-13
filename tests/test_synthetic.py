import unittest

import pandas as pd

from scripts.generate_sample_data import OUTPUT, generate
from src.schema import FEATURES, NULLABLE, TARGET, validate_frame


class SyntheticTests(unittest.TestCase):
    def test_demo_files_match_default_seed_and_schema(self):
        train, predict = generate()
        for name, frame in (("train", train), ("predict", predict)):
            saved = pd.read_csv(OUTPUT / f"{name}.csv")
            pd.testing.assert_frame_equal(saved, frame)
            validate_frame(saved, labeled=name == "train")
            self.assertEqual(set(saved.columns[saved.isna().any()]), NULLABLE)
        self.assertEqual(list(train), FEATURES + [TARGET])
        self.assertEqual(list(predict), ["row ID"] + FEATURES)
        self.assertTrue(predict["row ID"].is_unique)
