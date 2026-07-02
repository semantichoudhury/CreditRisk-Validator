import unittest

import numpy as np
import pandas as pd

from credit_risk import ecl
from credit_risk.config import DEFAULT_ECL


class StagingTests(unittest.TestCase):
    def test_dpd_90_forces_stage_3(self):
        stage = ecl.assign_stage(
            pd_12m=np.array([0.01]), origination_pd=np.array([0.01]),
            days_past_due=np.array([120]),
        )
        self.assertEqual(stage[0], 3)

    def test_pd_doubling_triggers_stage_2(self):
        stage = ecl.assign_stage(
            pd_12m=np.array([0.18]), origination_pd=np.array([0.07]),
            days_past_due=np.array([0]),
        )
        self.assertEqual(stage[0], 2)

    def test_low_risk_stays_stage_1(self):
        stage = ecl.assign_stage(
            pd_12m=np.array([0.01]), origination_pd=np.array([0.004]),
            days_past_due=np.array([0]),
        )
        self.assertEqual(stage[0], 1)

    def test_absolute_pd_threshold_triggers_stage_2(self):
        stage = ecl.assign_stage(
            pd_12m=np.array([0.30]), origination_pd=np.array([0.28]),
            days_past_due=np.array([0]),
        )
        self.assertEqual(stage[0], 2)


def _tiny_book() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "home_ownership": ["MORTGAGE", "RENT", "OWN"],
            "purpose": ["credit_card", "small_business", "car"],
            "ead": [10_000.0, 5_000.0, 8_000.0],
            "interest_rate": [10.0, 15.0, 8.0],
            "loan_term": [36, 60, 36],
            "origination_pd": [0.05, 0.10, 0.03],
            "days_past_due": [0, 45, 120],
        }
    )


class ComputeECLTests(unittest.TestCase):
    def setUp(self):
        self.df = _tiny_book()
        self.pd_12m = np.array([0.04, 0.15, 0.02])
        self.out = ecl.compute_ecl(self.df, self.pd_12m)

    def test_ecl_is_non_negative_and_bounded_by_exposure(self):
        self.assertTrue((self.out["ecl"] >= 0).all())
        self.assertTrue((self.out["ecl"] <= self.out["ead"]).all())

    def test_stage3_loss_equals_lgd_times_ead(self):
        row = self.out.iloc[2]  # 120 dpd -> Stage 3
        self.assertEqual(int(row["stage"]), 3)
        self.assertAlmostEqual(row["ecl"], row["lgd"] * row["ead"], places=6)

    def test_lifetime_pd_at_least_12m_pd(self):
        self.assertTrue((self.out["lifetime_pd"] >= self.out["pd_12m"] - 1e-9).all())

    def test_macro_multiplier_increases_ecl(self):
        from credit_risk.config import ECLParams

        stressed = ecl.compute_ecl(self.df, self.pd_12m, ECLParams(macro_pd_multiplier=2.0))
        self.assertGreater(stressed["ecl"].sum(), self.out["ecl"].sum())

    def test_portfolio_summary_totals_reconcile(self):
        summary = ecl.portfolio_summary(self.out)
        self.assertAlmostEqual(summary.loc["Total", "total_ecl"], self.out["ecl"].sum(), places=4)
        self.assertEqual(summary.loc["Total", "n_loans"], len(self.out))


if __name__ == "__main__":
    unittest.main()
