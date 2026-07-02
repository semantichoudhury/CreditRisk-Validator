import unittest

import numpy as np
import pandas as pd

from credit_risk.woe import WoEEncoder, iv_strength


class IVStrengthTests(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(iv_strength(0.01), "unpredictive")
        self.assertEqual(iv_strength(0.05), "weak")
        self.assertEqual(iv_strength(0.2), "medium")
        self.assertEqual(iv_strength(0.4), "strong")
        self.assertEqual(iv_strength(0.9), "suspicious")


class WoEEncoderTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 2000
        x = rng.normal(0, 1, n)
        # Strong predictor: higher x -> higher default probability.
        y = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
        self.X = pd.DataFrame({"x": x, "cat": rng.choice(["a", "b", "c"], n)})
        self.y = pd.Series(y)
        self.enc = WoEEncoder(["x"], ["cat"]).fit(self.X, self.y)

    def test_transform_shape_and_names(self):
        out = self.enc.transform(self.X)
        self.assertEqual(list(out.columns), ["x_woe", "cat_woe"])
        self.assertEqual(len(out), len(self.X))

    def test_predictive_feature_has_higher_iv(self):
        iv = self.enc.iv_summary().set_index("feature")["iv"]
        self.assertGreater(iv["x"], iv["cat"])
        self.assertGreater(iv["x"], 0.1)

    def test_unseen_category_maps_to_neutral_woe(self):
        new = pd.DataFrame({"x": [0.0], "cat": ["zzz"]})
        out = self.enc.transform(new)
        self.assertEqual(out["cat_woe"].iloc[0], 0.0)


if __name__ == "__main__":
    unittest.main()
