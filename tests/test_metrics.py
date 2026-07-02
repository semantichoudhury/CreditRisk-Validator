import unittest

import numpy as np

from credit_risk import metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = rng.integers(0, 2, 3000)
        self.score = rng.random(3000)

    def test_gini_matches_auroc_identity(self):
        g = metrics.gini(self.y, self.score)
        a = metrics.auroc(self.y, self.score)
        self.assertAlmostEqual(g, 2 * a - 1, places=10)

    def test_perfect_separation(self):
        y = np.array([0, 0, 1, 1])
        score = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(metrics.auroc(y, score), 1.0)
        self.assertAlmostEqual(metrics.ks_statistic(y, score), 1.0)

    def test_ks_within_unit_interval(self):
        ks = metrics.ks_statistic(self.y, self.score)
        self.assertGreaterEqual(ks, 0.0)
        self.assertLessEqual(ks, 1.0)

    def test_ks_degenerate_single_class(self):
        self.assertEqual(metrics.ks_statistic(np.zeros(10), np.random.random(10)), 0.0)

    def test_psi_zero_for_identical_samples(self):
        x = np.random.default_rng(2).normal(size=5000)
        self.assertLess(metrics.psi(x, x), 1e-6)

    def test_psi_positive_for_shifted_samples(self):
        rng = np.random.default_rng(3)
        self.assertGreater(metrics.psi(rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)), 0.25)


if __name__ == "__main__":
    unittest.main()
