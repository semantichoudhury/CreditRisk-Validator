import unittest

import numpy as np

from credit_risk.data import generate_portfolio
from credit_risk.config import SYNTHETIC_SPEC
from credit_risk.scorecard import Scorecard
from credit_risk.woe import WoEEncoder


class ScorecardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = generate_portfolio(n=3000, random_state=0)
        spec = SYNTHETIC_SPEC
        cls.X = df[spec.model_features]
        cls.y = df[spec.target]
        cls.enc = WoEEncoder(spec.numeric, spec.categorical).fit(cls.X, cls.y)
        cls.woe = cls.enc.transform(cls.X)
        cls.card = Scorecard(cls.enc).fit(cls.woe, cls.y)

    def test_pd_in_unit_interval(self):
        pd_hat = self.card.predict_pd(self.woe)
        self.assertTrue(((pd_hat >= 0) & (pd_hat <= 1)).all())

    def test_higher_score_means_lower_pd(self):
        from scipy.stats import spearmanr

        score = self.card.score(self.woe)
        pd_hat = self.card.predict_pd(self.woe)
        # Score is a strictly decreasing transform of the model's log-odds, so
        # it must be perfectly *monotonically* anti-correlated with PD.
        rho, _ = spearmanr(score, pd_hat)
        self.assertLess(rho, -0.999)

    def test_scorecard_table_columns(self):
        table = self.card.scorecard_table()
        self.assertEqual(
            set(table.columns),
            {"feature", "bin", "count", "event_rate", "woe", "coef", "points"},
        )
        self.assertGreater(len(table), 0)

    def test_rating_grades_are_ordered(self):
        grades = self.card.rating(np.array([750, 610, 500]))
        self.assertEqual(grades[0], "AAA")
        self.assertEqual(grades[-1], "C")


if __name__ == "__main__":
    unittest.main()
