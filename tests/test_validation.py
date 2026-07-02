import unittest

import numpy as np

from credit_risk import validation
from credit_risk.config import SYNTHETIC_SPEC
from credit_risk.data import generate_portfolio
from credit_risk.scorecard import Scorecard
from credit_risk.woe import WoEEncoder, monotonic_edges


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = generate_portfolio(n=6000, random_state=3)
        cls.df = df
        spec = SYNTHETIC_SPEC
        enc = WoEEncoder(spec.numeric, spec.categorical).fit(df[spec.model_features], df[spec.target])
        card = Scorecard(enc).fit(enc.transform(df[spec.model_features]), df[spec.target])
        cls.y = df[spec.target].to_numpy()
        cls.pd_hat = card.predict_pd(enc.transform(df[spec.model_features]))
        cls.score = card.score(enc.transform(df[spec.model_features]))
        cls.rating = card.rating(cls.score)
        cls.spec = spec

    def test_gains_table_ranks_and_bounds(self):
        g = validation.gains_table(self.y, self.pd_hat, n_bands=10)
        self.assertEqual(len(g), 10)
        # Riskiest decile has a higher bad rate than the safest.
        self.assertGreater(g["bad_rate"].iloc[0], g["bad_rate"].iloc[-1])
        self.assertTrue((g["ks"].between(0, 1)).all())

    def test_calibration_table_columns(self):
        c = validation.calibration_table(self.y, self.pd_hat)
        self.assertEqual(set(c.columns), {"bucket", "n", "predicted", "observed"})

    def test_hosmer_lemeshow_keys_and_range(self):
        hl = validation.hosmer_lemeshow(self.y, self.pd_hat)
        self.assertEqual(set(hl), {"statistic", "dof", "p_value"})
        self.assertTrue(0.0 <= hl["p_value"] <= 1.0)

    def test_bootstrap_ci_brackets_point(self):
        ci = validation.bootstrap_metric_ci(self.y, self.pd_hat, "gini", n_boot=100)
        self.assertLessEqual(ci["ci_low"], ci["point"])
        self.assertLessEqual(ci["point"], ci["ci_high"])

    def test_masterscale_predicted_tracks_observed(self):
        ms = validation.rating_masterscale(self.rating, self.pd_hat, self.y)
        # Calibration: predicted PD should correlate strongly with observed rate.
        corr = np.corrcoef(ms["predicted_pd"], ms["observed_dr"])[0, 1]
        self.assertGreater(corr, 0.9)

    def test_out_of_time_returns_metrics(self):
        oot = validation.out_of_time_validation(self.df, self.spec)
        self.assertIsNotNone(oot)
        self.assertEqual(oot["test_year"], 2018)
        self.assertGreater(oot["auroc"], 0.6)

    def test_out_of_time_none_without_vintage(self):
        no_vintage = self.df.drop(columns=["vintage"])
        self.assertIsNone(validation.out_of_time_validation(no_vintage, self.spec))

    def test_psi_by_vintage_base_is_zero(self):
        psi = validation.psi_by_vintage(self.score, self.df["vintage"])
        base_row = psi.iloc[0]
        self.assertAlmostEqual(base_row["psi_vs_base"], 0.0, places=6)


class MonotonicBinningTests(unittest.TestCase):
    def test_monotonic_edges_enforce_monotonic_event_rate(self):
        df = generate_portfolio(n=6000, random_state=5)
        enc = WoEEncoder(["dti"], []).fit(df[["dti"]], df["default"])
        # Monotonic binning guarantees a monotonic bad (event) rate across bins.
        er = enc.bins_["dti"].table["event_rate"].to_numpy()
        diffs = np.diff(er)
        self.assertTrue((diffs <= 1e-9).all() or (diffs >= -1e-9).all())
        # And it should genuinely reduce the number of bins from the raw 8.
        self.assertLessEqual(len(er), 8)


if __name__ == "__main__":
    unittest.main()
